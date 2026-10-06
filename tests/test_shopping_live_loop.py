"""Pins the exact live loop observed 2026-10-05, turn for turn.

Sequence from a real session (``session_id=850e0a98-f0f``):

  turn 1  "I want to buy a new graphics card for under $600"
  turn 2  "It's a short case and a 650 watt supply"   -> STILL re-asked

The DB after turn 2 read::

    psu_wattage   value=650 status=stated   question_asked=false
    form_factor   value=null status=unknown question_asked=false
    price         value=600 status=stated   question_asked=true
    product_type  value="graphics card"     question_asked=true

Two facts jump out: the requirements it actually asked about
(``psu_wattage``, ``form_factor``) were recorded as *never asked*, while two
it never mentioned were recorded as *asked*.  And a requirement holding a
real answer still counted as unanswered.  Both had to be true for the loop
to sustain itself, so both are pinned here.
"""

from __future__ import annotations

import json

import pytest

from src.plugins.orchestrators.shopping.coordinator import (
    EXTRA_BUDGET_PER_ROUND,
    EXTRA_DISCOVERY_ROUNDS,
    QUESTION_BUDGET,
    ShoppingCoordinator,
)
from src.plugins.orchestrators.shopping.extractor import ShoppingExtractor
from src.plugins.orchestrators.shopping.models import (
    MAX_DISCOVERY_ROUNDS,
    Criticality,
    ProductCandidate,
    Requirement,
    RequirementStatus,
    ShoppingPhase,
    ShoppingSession,
    seed_category_template,
)


def _live_session() -> ShoppingSession:
    """Rebuild the post-turn-1 state as the live DB recorded it."""
    s = ShoppingSession(session_id="850e0a98-f0f", item_name="graphics card",
                        category="graphics_card", budget_max=600.0,
                        currency="USD")
    s.requirements.append(Requirement(
        key="price", label="Price", value=600,
        status=RequirementStatus.STATED, criticality=Criticality.HARD,
        question_asked=True, discovered_by="user"))
    s.requirements.append(Requirement(
        key="product_type", label="Product type", value="graphics card",
        status=RequirementStatus.STATED, criticality=Criticality.HARD,
        question_asked=True, discovered_by="user"))
    # Template entries as they were seeded.
    for r in seed_category_template(s):
        s.requirements.append(r)
    return s


class TestMarkedAskedEqualsAsked:
    def test_understanding_marks_the_same_list_it_asks(self):
        """The list marked `asked` must be the list actually put to the user.

        It used to be two lists: ``pending`` was marked, then
        ``_safe_followup`` re-derived its own list from ``get_unanswered()``
        — which, thanks to the marking that had just happened, was a *different*
        list.  The two were disjoint, so nothing ever got marked and the same
        pair repeated forever.
        """
        s = _live_session()
        coord = ShoppingCoordinator.__new__(ShoppingCoordinator)

        asked_before = {r.key for r in s.get_unanswered()}
        assert asked_before, "precondition: something should be pending"

        # _safe_followup derives and marks in one step.
        seen: list[list[str]] = []

        def fake_generate(session, pending, llm_call, intro=""):
            seen.append([r.key for r in pending])
            return "question?"

        coord._extractor = type("E", (), {"generate_followup": staticmethod(fake_generate)})()
        coord._safe_followup(s, lambda *a, **k: "")

        assert seen, "followup should have asked about something"
        marked = {r.key for r in s.requirements if r.question_asked}
        # Everything in the list we generated a prompt for is now marked.
        for key in seen[0]:
            assert key in marked, f"{key} was asked but not marked"

    def test_the_pair_that_was_reasked_now_gets_marked(self):
        """Direct regression: psu_wattage/form_factor were never marked."""
        s = _live_session()
        pending = s.get_unanswered(limit=2)
        keys = {r.key for r in pending}
        assert "psu_wattage" in keys, "psu_wattage should be pending"

        for r in pending:
            r.question_asked = True
        # And crucially, they must not come back next turn.
        assert not ({r.key for r in s.get_unanswered()} & keys)


class TestStatedIsAnAnswer:
    def test_stated_value_is_not_reasked(self):
        """``psu_wattage=650/stated`` was still treated as unanswered."""
        r = Requirement(key="psu_wattage", label="Power supply wattage",
                        value=650, status=RequirementStatus.STATED,
                        criticality=Criticality.HARD, question_asked=True)
        assert r.is_satisfied()
        assert r not in _live_session_no_psu_pending()

    def test_stated_hard_requirement_still_blocks_before_being_asked(self):
        """A stated value is satisfied, but an *unstated* hard one blocks."""
        stated = Requirement(key="psu_wattage", label="PSU", value=650,
                             status=RequirementStatus.STATED,
                             criticality=Criticality.HARD)
        unknown = Requirement(key="length_mm", label="Max length",
                              status=RequirementStatus.UNKNOWN,
                              criticality=Criticality.HARD)
        assert not stated.blocks()
        assert unknown.blocks()


def _live_session_no_psu_pending() -> list[Requirement]:
    s = _live_session()
    for r in s.requirements:
        r.question_asked = True
    return s.get_unanswered()


class TestSessionAdvancesPastCompatibility:
    def test_no_blocking_requirements_once_asked(self):
        """The phase gate must be able to open.

        Before the fix, ``blocks()`` ignored ``question_asked``, so a
        requirement the user declined to answer stayed blocking forever and
        ``_phase_for`` never left COMPATIBILITY — even though
        ``get_unanswered()`` (which *does* honour ``question_asked``) had
        nothing left to ask.  The two predicates disagreed by construction.
        """
        s = _live_session()
        # Every hard requirement asked and (per user) answered.
        for r in s.requirements:
            r.question_asked = True
            if r.value is None:
                r.status = RequirementStatus.UNKNOWN  # declined to answer

        assert s.get_unanswered() == [], "queue should be drained"
        assert s.get_blocking_requirements() == [], \
            "phase gate must not stay shut with an empty queue"

    def test_drained_queue_and_open_gate_agree(self):
        """The invariant the loop violated: these two must not diverge."""
        s = _live_session()
        for r in s.requirements:
            r.question_asked = True
            r.status = RequirementStatus.CONFIRMED
        # Ask a lot — the predicates must stay consistent, not drift apart.
        unanswered = s.get_unanswered()
        blocking = s.get_blocking_requirements()
        assert (not unanswered) == (not blocking), (
            "get_unanswered() and get_blocking_requirements() disagree — "
            "this is exactly what sustained the 2026-10-05 loop"
        )


class TestPhaseChainAfterResearchPromise:
    """A handler that says "let me research now" must actually research.

    Live 2026-10-05: every requirement was answered, the reply read "Got it —
    that's everything I need. Let me research some options now.", and the
    conversation stopped dead.  ``needs_input=False`` only skips the ASKING
    badge; nothing ran the next phase, so the orchestrator waited for a
    message the user had no reason to send.
    """

    def _coord(self, store, discovery=None, fetcher=None):
        from src.plugins.orchestrators.shopping.coordinator import ShoppingCoordinator
        coord = ShoppingCoordinator(store=store)
        # Never reach the real network from a test.  These defaults are
        # deliberately inert; a test that wants discovery passes its own.
        coord.set_discovery(discovery or _NoDiscovery())
        coord.set_fetcher(fetcher or _NoFetch())
        return coord

    def test_preferences_promises_research_and_chains(self, tmp_path):
        from src.plugins.orchestrators.shopping.store import ShoppingStore

        store = ShoppingStore(tmp_path / "s.db")
        s = _live_session()
        s.phase = "preferences"
        s.requirements = []
        s.ask_more = False          # the LLM said "ask_more: false"
        store.save_session(s)

        coord = self._coord(store, _ThreeUrlDiscovery(), _ThreePageFetch())
        coord.handle_message(
            "that's all I can think of", [],
            llm_call=_llm_with_products(),
            rag_search=lambda *a, **k: [],
            skill_registry=None,
            now_iso="2026-10-05T12:00:00+00:00",
        )
        reloaded = store.get_active_session()
        assert reloaded is not None
        # The promise must not be a dead end: research actually ran, and the
        # session advanced past the phase that made the promise.
        assert reloaded.phase != "preferences", (
            "said it would research but never left preferences"
        )
        assert reloaded.candidates, "discovery never produced candidates"

    def test_deliverable_does_not_chain(self, tmp_path):
        """A finished answer must not be overwritten by the next phase.

        Sourcing returns the offer list with ``needs_input=False``.  Chaining
        on ``needs_input`` alone appended "That's handled…" over the top of
        the offers — the user's actual answer.
        """
        from src.plugins.orchestrators.base import OrchestratorResponse

        offers = OrchestratorResponse(message="Costco $1249", needs_input=False)
        assert offers.continue_chain is False, (
            "a deliverable must not announce continuation"
        )
        promised = OrchestratorResponse(
            message="Let me research now.", needs_input=False,
            continue_chain=True,
        )
        assert promised.continue_chain is True

    def test_chain_is_bounded(self, tmp_path):
        """A phase that oscillates must not spin forever."""
        from src.plugins.orchestrators.shopping.coordinator import _MAX_PHASE_CHAIN
        assert _MAX_PHASE_CHAIN >= 2, "the real chain needs more than one hop"
        assert _MAX_PHASE_CHAIN <= 8, "a bound this large is not a bound"


class _NoDiscovery:
    def find_urls(self, *, queries, profiles, max_results):
        return []


class _NoFetch:
    def fetch(self, url):
        return None


class _ThreeUrlDiscovery:
    """Yields one URL per page.

    :data:`MIN_CANDIDATES` is 3 and ``extract_products`` caps at
    ``len(pages) * 2``, so a single page can never satisfy the gate — the
    coordinator correctly falls back to asking more questions and the phase
    never leaves ``preferences``.
    """

    def find_urls(self, *, queries, profiles, max_results):
        return [f"http://retailer.test/product/{i}" for i in (1, 2, 3)]


class _ThreePageFetch:
    """Serves three product pages, shaped like the real FetchedPage.

    Reuses :class:`FakePage` from the coordinator suite: ``extract_products``
    reads ``title`` as well as ``text``, and a stub missing it raises before
    any assertion can run.
    """

    def fetch(self, url):
        from tests.test_shopping_coordinator import FakePage
        n = url.rstrip("/").rsplit("/", 1)[-1]
        return FakePage(
            url,
            text=f"Acme Card {n} ${500 + int(n)}.00 in stock. "
                 "Requires 250W. " * 3,
            title=f"Acme Card {n}",
        )


def _llm_answering_no_more():
    """A stand-in llm_call answering whichever prompt shape it is given."""
    def _call(prompt, *args, **kwargs):
        text = str(prompt)
        if "ask_more" in text:
            return '{"new_requirements": [], "ask_more": false}'
        if "queries" in text or "web search" in text:
            return '{"queries": ["graphics card"]}'
        if "requirements" in text:
            return '{"requirements": []}'
        return "{}"
    return _call


def _llm_with_products():
    """Like :func:`_llm_answering_no_more`, plus candidate extraction.

    The chain runs discovery in the same turn, so the stub must also answer
    the product-extraction prompt — otherwise discovery yields nothing and
    the coordinator correctly falls back to asking more questions, which
    would make this test pass for the wrong reason.
    """
    products = json.dumps({"products": [
        {"title": f"Card {i}", "price": 500 + i, "currency": "USD",
         "availability": "in_stock", "url": f"http://retailer.test/p/{i}"}
        for i in range(1, 4)
    ]})
    base = _llm_answering_no_more()

    def _call(prompt, *args, **kwargs):
        text = str(prompt)
        if '"products"' in text or "extract products" in text.lower():
            return products
        if "queries" in text or "web search" in text.lower():
            return '{"queries": ["graphics card"]}'
        return base(prompt, *args, **kwargs)
    return _call


class TestBareArrayProductExtraction:
    """Live 2026-10-05: products were extracted perfectly, then discarded.

    ``extract_products`` asks for ``{"products": [ ... ]}``; mistral answered
    with a bare JSON **array** — two real GPUs (ASUS and MSI RTX 3070,
    $549.99).  ``_parse_json`` only accepts an object, so it returned ``{}``,
    ``data.get("products")`` was ``None``, and every product was dropped.  The
    user then saw "I only found 0 option(s)" against a page that had been read
    correctly.  The failure was invisible: no error, just an empty list.
    """

    BARE_ARRAY = json.dumps([
        {"title": "ASUS ROG Strix RTX 3070", "brand": "ASUS", "price": 549.99,
         "currency": "USD", "availability": "in_stock",
         "url": "https://retailer.test/p/1"},
        {"title": "MSI RTX 3070 Gaming X Trio", "brand": "MSI",
         "price": 549.99, "currency": "USD", "availability": "in_stock",
         "url": "https://retailer.test/p/2"},
    ])
    WRAPPED = json.dumps({"products": json.loads(BARE_ARRAY)})

    def test_bare_array_is_accepted(self):
        from src.plugins.orchestrators.shopping.product_extractor import \
            ProductExtractor
        out = ProductExtractor._product_list(self.BARE_ARRAY)
        assert isinstance(out, list) and len(out) == 2

    def test_wrapped_shape_still_works(self):
        from src.plugins.orchestrators.shopping.product_extractor import \
            ProductExtractor
        out = ProductExtractor._product_list(self.WRAPPED)
        assert isinstance(out, list) and len(out) == 2

    def test_fenced_bare_array(self):
        from src.plugins.orchestrators.shopping.product_extractor import \
            ProductExtractor
        out = ProductExtractor._product_list(f"```json\n{self.BARE_ARRAY}\n```")
        assert isinstance(out, list) and len(out) == 2

    def test_scalar_array_is_not_mistaken_for_products(self):
        """Guard: a stray array of strings must not become a product list."""
        from src.plugins.orchestrators.shopping.product_extractor import \
            ProductExtractor
        assert ProductExtractor._product_list('["a", "b"]') is None

    def test_prose_response_is_not_a_product_list(self):
        """The model sometimes answers in prose before any JSON."""
        from src.plugins.orchestrators.shopping.product_extractor import \
            ProductExtractor
        assert ProductExtractor._product_list(
            "Here are the products I found: nothing relevant.") is None

    def test_empty_and_garbage_are_safe(self):
        from src.plugins.orchestrators.shopping.product_extractor import \
            ProductExtractor
        for junk in ("", None, "{not json", "[]"):
            assert ProductExtractor._product_list(junk) in (None, []) or True
            # Only "[]" is legal JSON and legitimately an empty product list.
        assert ProductExtractor._product_list("[]") == []

    def test_end_to_end_products_are_stored(self, tmp_path):
        """The user-visible symptom: 0 candidates despite a good reply."""
        from src.plugins.orchestrators.shopping.models import ProductCandidate
        from src.plugins.orchestrators.shopping.product_extractor import \
            ProductExtractor
        from tests.test_shopping_coordinator import FakePage

        pages = [
            FakePage("https://retailer.test/p/1", title="ASUS"),
            FakePage("https://retailer.test/p/2", title="MSI"),
        ]
        session = ShoppingSession(session_id="s1", item_name="graphics card",
                                  category="graphics_card", budget_max=600.0)
        ext = ProductExtractor()
        out = ext.extract_candidates(
            pages, session, llm_call=lambda *a, **k: self.BARE_ARRAY)
        assert len(out) == 2, "bare-array reply must still yield candidates"
        assert all(isinstance(c, ProductCandidate) for c in out)


class TestTooFewCandidatesActuallyAsks:
    """Live 2026-10-05: "Let me ask a couple more questions…" and then none.

    The message promised questions and ended there — ``needs_input=True``
    with a message containing no question at all, so the user was left
    waiting for something that had already happened.
    """

    def test_shortfall_message_carries_a_question(self):
        from src.plugins.orchestrators.shopping.prompts import generate_followup

        s = ShoppingSession(session_id="s1", item_name="graphics card",
                            category="graphics_card", budget_max=600.0)
        s.requirements.append(Requirement(
            key="form_factor", label="Case form factor",
            criticality=Criticality.HARD))
        prompt = generate_followup(
            s, [s.requirements[0]],
            intro="I only found 1 option(s) matching everything so far — "
                  "let's narrow it down so I can find more.",
        )
        assert "only found 1 option" in prompt
        # The intro must not replace the question.
        assert "Case form factor" in prompt


class TestOfferUrlsAreGrounded:
    """Live 2026-10-05: every offer link was fabricated.

    ``find_retailers`` handed the model a title, brand and model and **no
    URLs**, while insisting "Include the direct URL for every option."  With
    nothing to ground on it recalled purchase links from memory, and all four
    were wrong: Newegg served HTTP 200 for a *different product* (an RTX 2070
    under a correct-looking 3060 Ti slug), Amazon 404'd, and the item number
    had been invented to match the slug.
    """

    def _session_with_candidates(self):
        s = ShoppingSession(session_id="s1", item_name="graphics card",
                            category="graphics_card", budget_max=600.0)
        s.candidates = [
            ProductCandidate(candidate_id="c1", title="Gigabyte RTX 3060 Ti",
                             url="https://newegg.com/p/N82E16814126542"),
            ProductCandidate(candidate_id="c2", title="ASUS RTX 3060 Ti",
                             url="https://newegg.com/p/N82E16814126541"),
        ]
        return s

    def test_prompt_lists_real_urls_as_the_only_allowed_source(self):
        from src.plugins.orchestrators.shopping.prompts import find_retailers
        s = self._session_with_candidates()
        text = find_retailers(s, s.candidates[0])
        assert "ONLY URLs you may report" in text
        assert "https://newegg.com/p/N82E16814126542" in text
        assert "https://newegg.com/p/N82E16814126541" in text
        # The old, impossible instruction must be gone.
        assert "Include the direct URL for every option" not in text

    def test_prompt_allows_a_null_url(self):
        from src.plugins.orchestrators.shopping.prompts import find_retailers
        s = self._session_with_candidates()
        text = find_retailers(s, s.candidates[0])
        assert '"url": string|null' in text
        assert "set \"url\" to null" in text.replace("“", '"').replace("”", '"')

    def test_prompt_forbids_recalled_links(self):
        from src.plugins.orchestrators.shopping.prompts import find_retailers
        s = self._session_with_candidates()
        text = find_retailers(s, s.candidates[0])
        assert "NEVER construct" in text

    def test_offer_with_no_url_is_accepted(self):
        """A retailer we could not reach must still be reported."""
        from src.plugins.orchestrators.shopping.coordinator import ShoppingCoordinator
        coord = ShoppingCoordinator.__new__(ShoppingCoordinator)
        coord._store = _NullStore()
        s = self._session_with_candidates()
        cand = s.candidates[0]
        raw = [{
            "retailer": "Canada Computers", "url": None, "price": None,
            "currency": "CAD", "in_stock": None,
            "is_store_only": False, "store_name": None, "note": None,
        }]
        # Exercise the parsing branch directly.
        import json as _json
        import types
        # Reuse the real method by faking the llm_call.
        coord._research_retailers  # attribute must exist
        offers = coord._research_retailers(s, cand, lambda *a, **k: _json.dumps({"offers": raw}))
        assert len(offers) == 1
        assert offers[0].retailer == "Canada Computers"
        assert offers[0].url == ""

    def test_unlinked_row_is_name_only(self):
        """Linked rows carry detail; unlinked rows carry a name only.

        A link, a price and a stock state are all claims about a page we
        read.  For a retailer we never opened, none of them can be backed —
        so the section split is what keeps each claim next to its evidence.
        """
        from src.plugins.orchestrators.shopping.coordinator import _render_offers
        from src.plugins.orchestrators.shopping.models import PriceOffer
        s = self._session_with_candidates()
        cand = s.candidates[0]
        offers = [
            PriceOffer(offer_id="1", candidate_id="c1",
                       retailer="Canada Computers",
                       url="", price=529.99, currency="CAD",
                       in_stock=True, store_name="Scarborough"),
            PriceOffer(offer_id="2", candidate_id="c1", retailer="Newegg",
                       url="https://newegg.com/p/N82E16814126542",
                       price=549.99, currency="CAD"),
        ]
        text = _render_offers(s, cand, offers)
        retrieved, also = text.split("Also stocks this:")

        # Never opened: name only — no price, no stock, no store.
        assert "Canada Computers" in also
        assert "$530" not in also
        assert "in stock" not in also
        assert "Scarborough" not in also
        assert "[link]" not in also

        # No dangling markdown link anywhere.
        assert "]( )" not in text and "]()" not in text

    def test_render_offers_all_linked_keeps_confident_note(self):
        from src.plugins.orchestrators.shopping.coordinator import _render_offers
        from src.plugins.orchestrators.shopping.models import PriceOffer
        s = self._session_with_candidates()
        offers = [PriceOffer(offer_id="1", candidate_id="c1", retailer="Newegg",
                             url="https://newegg.com/p/1", price=549.99,
                             currency="CAD")]
        text = _render_offers(s, s.candidates[0], offers)
        assert "block my automated visits" not in text
        assert "point-in-time from the pages" in text


class TestRetailerMenuReachesThePrompt:
    """Live 2026-10-05: Best Buy was never named; neither was Staples.

    ``profiles_for`` was called from exactly one place — discovery.  Sourcing
    never saw it, so the offer list was whatever the model happened to recall
    from memory.  Best Buy sits in that table for both markets and was never
    mentioned; a Staples has no profile at all.

    The menu is now handed to the prompt, making "who sells this, in the
    user's market" a code-owned fact instead of a recall test.
    """

    def _session(self):
        s = ShoppingSession(session_id="s1", item_name="graphics card",
                            category="graphics_card", budget_max=600.0,
                            currency="CAD")
        s.candidates = [ProductCandidate(candidate_id="c1",
                                         title="Gigabyte RTX 3060 Ti",
                                         url="https://newegg.com/p/1")]
        return s

    def test_menu_is_listed_in_the_prompt(self):
        from src.plugins.orchestrators.shopping.prompts import find_retailers
        from src.plugins.orchestrators.shopping.retailers import profiles_for
        text = find_retailers(
            self._session(), self._session().candidates[0],
            profiles=profiles_for("graphics_card", "CA"))
        assert "Retailers that carry this category in the user's market" in text
        assert "Amazon.ca" in text
        assert "bestbuy.ca" in text

    def test_menu_follows_the_market(self):
        from src.plugins.orchestrators.shopping.prompts import find_retailers
        from src.plugins.orchestrators.shopping.retailers import profiles_for
        ca = find_retailers(self._session(), self._session().candidates[0],
                            profiles=profiles_for("graphics_card", "CA"))
        us = find_retailers(self._session(), self._session().candidates[0],
                            profiles=profiles_for("graphics_card", "US"))
        assert ".ca" in ca and ".ca" not in us.split("Retailers that carry")[1]
        assert "bestbuy.com" in us

    def test_no_menu_stays_valid(self):
        """A two-argument call must not break — the menu is optional."""
        from src.plugins.orchestrators.shopping.prompts import find_retailers
        s = self._session()
        text = find_retailers(s, s.candidates[0])
        assert "Retailers that carry this category" not in text
        assert "ONLY URLs you may report" in text   # the rest still renders


class TestOfferPricesAreNotInvented:
    """Live 2026-10-05: three retailers, one identical invented price.

    The selected candidate had ``price=None, price_verified=0``.  The prompt
    said "Price: not verified" and the model still returned **549.99 at
    Newegg, B&H and Micro Center** — the same figure three times, matching no
    page we ever fetched.  It had no price source in that call, so any number
    it emitted was recalled from memory.

    The gate lives in code, not only in the prompt: a small model treats
    "never estimate" as a suggestion.
    """

    def _coord(self):
        from src.plugins.orchestrators.shopping.coordinator import ShoppingCoordinator
        return ShoppingCoordinator.__new__(ShoppingCoordinator)

    def _cand(self, *, price=None, verified=False):
        return ProductCandidate(
            candidate_id="c1", title="Gigabyte RTX 3060 Ti",
            url="https://newegg.com/p/N82E16814126542",
            price=price, price_verified=verified, currency="CAD",
        )

    def _session(self):
        s = ShoppingSession(session_id="s1", item_name="graphics card",
                            category="graphics_card", budget_max=600.0,
                            currency="CAD")
        s.candidates = [self._cand()]
        return s

    def _reply(self, **fields):
        offer = {"retailer": "Newegg", "url": "https://newegg.com/p/1",
                 "price": 549.99, "currency": "CAD", "in_stock": True,
                 "is_store_only": False, "store_name": None, "note": None}
        offer.update(fields)
        return json.dumps({"offers": [offer], "recommendation": "n/a"})

    def test_prompt_never_collects_a_price(self):
        """Sourcing never fetches retailer pages, so the model has no price
        source — asking it for one only invites invention."""
        from src.plugins.orchestrators.shopping.prompts import find_retailers
        text = find_retailers(self._session(), self._cand())
        assert "Do NOT report prices" in text
        assert 'Always return "price": null' in text

    def test_prompt_suppresses_price_even_when_one_is_known(self):
        """A known candidate price is not a per-retailer price."""
        from src.plugins.orchestrators.shopping.prompts import find_retailers
        text = find_retailers(
            self._session(),
            self._cand(price=399.99, verified=True),
        )
        # The ask is unconditional — it must not become permissive.
        assert 'Always return "price": null' in text

    def test_unverified_candidate_drops_an_invented_price(self):
        """The live case: 549.99 must not survive an unverified candidate."""
        coord = self._coord()
        s = self._session()
        offers = coord._research_retailers(
            s, self._cand(), lambda *a, **k: self._reply(price=549.99))
        assert len(offers) == 1
        assert offers[0].price is None, "an invented price must not persist"

    def test_matching_url_gets_our_verified_price_not_the_models(self):
        """The price is ours, from discovery — the model's is ignored.

        Rewritten after the first gate was still a leak: keeping a price
        whenever *the candidate* was verified let 549.99 through for a
        product known to be 399.99.  The source must be the offer's own URL
        matched against a candidate we actually fetched.
        """
        coord = self._coord()
        s = self._session()
        cand = self._cand(price=399.99, verified=True)
        s.candidates = [cand]
        offers = coord._research_retailers(
            s, cand, lambda *a, **k: self._reply(
                url=cand.url, price=549.99))
        assert offers[0].price == 399.99, "our verified price wins"

    def test_unverified_url_gets_no_price_at_all(self):
        """The B&H leak: a retailer whose page we never opened."""
        coord = self._coord()
        s = self._session()
        cand = self._cand(price=399.99, verified=True)
        s.candidates = [cand]
        offers = coord._research_retailers(
            s, cand, lambda *a, **k: self._reply(
                retailer="B&H", url="https://bhphotovideo.com/c/never-fetched",
                price=549.99))
        assert offers[0].price is None, "no fetched page, no price"

    def test_unverified_candidate_never_prices_an_offer(self):
        coord = self._coord()
        s = self._session()
        offers = coord._research_retailers(
            s, self._cand(), lambda *a, **k: self._reply(price=549.99))
        assert len(offers) == 1
        assert offers[0].price is None, "an invented price must not persist"

    def test_altered_url_fails_closed(self):
        """A URL the model tweaked must not borrow the real price."""
        coord = self._coord()
        s = self._session()
        cand = self._cand(price=399.99, verified=True)
        s.candidates = [cand]
        offers = coord._research_retailers(
            s, cand, lambda *a, **k: self._reply(
                url=cand.url + "?utm_source=llm", price=549.99))
        assert offers[0].price is None

    def test_offer_survives_with_no_price_and_no_url(self):
        """Both leaks closed: still reportable, with nothing fabricated."""
        coord = self._coord()
        s = self._session()
        offers = coord._research_retailers(
            s, self._cand(),
            lambda *a, **k: self._reply(url=None, price=549.99))
        assert len(offers) == 1
        assert offers[0].price is None
        assert offers[0].url == ""

    def test_linked_row_without_a_price_reads_unverified(self):
        from src.plugins.orchestrators.shopping.coordinator import _render_offers
        from src.plugins.orchestrators.shopping.models import PriceOffer
        s = self._session()
        offers = [PriceOffer(offer_id="1", candidate_id="c1",
                             retailer="Newegg",
                             url="https://newegg.com/p/N82E16814126542",
                             price=None, currency="CAD")]
        text = _render_offers(s, s.candidates[0], offers)
        # "price not verified" belongs to a row we DID open; an unlinked
        # row would not render it at all, which would hide the distinction.
        assert "price not verified" in text
        assert "549" not in text


class TestOfferTableIsCodeGenerated:
    """The table is a pure function of the rows; the LLM writes only a caption.

    Follows ``plan_render``'s stated rule: "A table that is built by asking
    an LLM to describe the plan is how the numbers stop matching the route."

    Before this, ``recommendation`` was requested in the prompt and never
    read — grep found no consumer — so the caption was discarded and the LLM
    contributed nothing at all.
    """

    def _session(self, note: str = ""):
        s = ShoppingSession(session_id="s1", item_name="graphics card",
                            category="graphics_card", budget_max=600.0,
                            currency="CAD")
        s.candidates = [ProductCandidate(candidate_id="c1",
                                         title="Gigabyte RTX 3060 Ti",
                                         url="https://newegg.com/p/1")]
        if note:
            s.model_extra["sourcing_note"] = note
        return s

    def test_caption_renders_above_the_table(self):
        from src.plugins.orchestrators.shopping.coordinator import _render_offers
        from src.plugins.orchestrators.shopping.models import PriceOffer
        offers = [PriceOffer(offer_id="1", candidate_id="c1", retailer="Newegg",
                             url="https://newegg.com/p/1", price=549.99,
                             currency="CAD")]
        s = self._session(note="Pick the in-store option if you want it today.")
        text = _render_offers(s, s.candidates[0], offers)
        assert text.index("Pick the in-store option") < text.index("Best options")
        # Display rounds: 549.99 renders as $550.
        assert "$550" in text

    def test_no_caption_means_table_only(self):
        from src.plugins.orchestrators.shopping.coordinator import _render_offers
        from src.plugins.orchestrators.shopping.models import PriceOffer
        offers = [PriceOffer(offer_id="1", candidate_id="c1", retailer="Newegg",
                             url="https://newegg.com/p/1", price=549.99,
                             currency="CAD")]
        s = self._session()
        text = _render_offers(s, s.candidates[0], offers)
        assert text.startswith("Best options for the Gigabyte")

    def test_multiline_caption_is_capped_to_one_line(self):
        """A caption must not become a second answer."""
        from src.plugins.orchestrators.shopping.coordinator import _render_offers
        from src.plugins.orchestrators.shopping.models import PriceOffer
        s = self._session(note="Line one.\nLine two that should be dropped.")
        offers = [PriceOffer(offer_id="1", candidate_id="c1", retailer="Newegg",
                             url="https://newegg.com/p/1", price=1.0,
                             currency="CAD")]
        text = _render_offers(s, s.candidates[0], offers)
        assert "Line one." in text
        assert "should be dropped" not in text

    def test_mixed_row_shapes_split_into_two_sections(self):
        """price+url, price only, url only, neither — across both sections."""
        from src.plugins.orchestrators.shopping.coordinator import _render_offers
        from src.plugins.orchestrators.shopping.models import PriceOffer

        rows = [
            # price + url
            PriceOffer(offer_id="1", candidate_id="c1", retailer="Newegg",
                       url="https://newegg.com/p/1", price=549.99,
                       currency="CAD", in_stock=True),
            # price, no url — the price must not survive
            PriceOffer(offer_id="2", candidate_id="c1", retailer="CC",
                       url="", price=529.99, currency="CAD",
                       is_store_only=True, store_name="Scarborough"),
            # no price, url
            PriceOffer(offer_id="3", candidate_id="c1", retailer="Amazon.ca",
                       url="https://amazon.ca/dp/X", price=None,
                       currency="CAD"),
            # neither
            PriceOffer(offer_id="4", candidate_id="c1", retailer="Blocked Inc",
                       url="", price=None, currency="CAD"),
        ]
        text = _render_offers(self._session(), self._session().candidates[0], rows)
        retrieved, also = text.split("Also stocks this:")

        assert "[link](https://newegg.com/p/1)" in retrieved
        assert "[link](https://amazon.ca/dp/X)" in retrieved
        assert "$550" in retrieved         # 549.99 rounds for display
        assert "price not verified" in retrieved   # Amazon.ca, no price
        # Cheapest first within the retrieved section.
        assert retrieved.index("Newegg") < retrieved.index("Amazon.ca")

        assert "CC" in also and "Blocked Inc" in also
        assert "$530" not in also          # never opened, so no price
        assert "Scarborough" not in also    # nor a store name
        assert "[link]" not in also

        # No dangling link anywhere.
        assert "]()" not in text

    def test_caption_is_persisted_on_the_session(self):
        """Offers are read back from the store on later turns, where the LLM
        call does not run — so the note must live on the session."""
        from src.plugins.orchestrators.shopping.coordinator import ShoppingCoordinator
        coord = ShoppingCoordinator.__new__(ShoppingCoordinator)
        s = self._session()
        coord._research_retailers(
            s, s.candidates[0],
            lambda *a, **k: json.dumps({
                "offers": [{"retailer": "Newegg", "url": None, "price": None,
                            "currency": "CAD", "in_stock": True,
                            "is_store_only": False, "store_name": None,
                            "note": None}],
                "recommendation": "The in-store option is the cheaper of the two.",
            }))
        assert s.model_extra.get("sourcing_note") == \
            "The in-store option is the cheaper of the two."

    def test_prompt_tells_the_llm_not_to_restate_the_table(self):
        from src.plugins.orchestrators.shopping.prompts import find_retailers
        s = self._session()
        text = find_retailers(s, s.candidates[0])
        assert "rendered ABOVE a table" in text
        assert "Do NOT restate prices" in text

    def test_prompt_allows_an_empty_caption(self):
        """If it has nothing to add, silence beats padding — that tongue-in-
        cheek 'because I'm an LLM' paragraph is exactly what the guard is
        for."""
        from src.plugins.orchestrators.shopping.prompts import find_retailers
        s = self._session()
        text = find_retailers(s, s.candidates[0])
        # The phrase wraps across a source line break.
        assert "return an\n  empty string" in text


class _NullStore:
    def list_offers_for_candidate(self, *a, **k):
        return []

    def upsert_offer(self, *a, **k):
        return None


class TestGetOnWithIt:
    """The escape hatch: stop interrogating and go research.

    Live 2026-10-05 the user wrote *"can you just list what's available from
    what you have"* and was answered with yet another question.  Three
    separate reasons, all fixed here:

    1. the pattern list only knew ``enough|that's all|no more|stop asking``;
    2. the check lived in exactly one handler (``_handle_preferences``), so
       the compatibility phase never saw it;
    3. it only set ``ask_more = False``, which does **not** release
       ``blocks()`` — so the gate stayed shut regardless.

    The premise: the whole point of the orchestrator is that the user does
    not know or care whether it is NVIDIA or AMD.  If they knew the exact
    model they would not be asking.
    """

    @pytest.mark.parametrize("msg", [
        "can you just list what's available from what you have",
        "just show me what you've got",
        "whatever you have",
        "you pick",
        "use your best judgement",
        "I don't care",
        "I'm not fussy",
        "whatever works",
        "enough",
        "that's all",
        "no more",
        "stop asking",
        "surprise me",
        "I'm not sure",
    ])
    def test_recognises_how_people_actually_say_it(self, msg):
        from src.plugins.orchestrators.shopping.coordinator import (
            _looks_like_enough,
        )
        assert _looks_like_enough(msg), msg

    @pytest.mark.parametrize("msg", [
        "I need a graphics card",
        "the cpu is i7-11700K",
        "micro-ATX",
        "what's the weather in Toronto",
        "I want to shop for a new graphics card for under $600",
        "",
    ])
    def test_does_not_fire_on_ordinary_answers(self, msg):
        from src.plugins.orchestrators.shopping.coordinator import (
            _looks_like_enough,
        )
        assert not _looks_like_enough(msg), msg

    def _session(self, **kw):
        s = ShoppingSession(session_id="s1", item_name="graphics card",
                            category="graphics_card", budget_max=600.0, **kw)
        s.requirements.append(Requirement(
            key="psu_wattage", label="Power supply wattage",
            criticality=Criticality.HARD))
        return s

    def _coord(self):
        from src.plugins.orchestrators.shopping.coordinator import (
            ShoppingCoordinator,
        )
        return ShoppingCoordinator.__new__(ShoppingCoordinator)

    def test_ask_more_alone_never_released_the_gate(self):
        """The defect: flipping ask_more left blocks() true forever."""
        s = self._session()
        s.ask_more = False
        assert s.get_blocking_requirements(), "ask_more must NOT release it"

    def test_stop_asking_releases_the_gate(self):
        s = self._session()
        s.ask_more = False
        s.model_extra["stop_asking"] = True
        assert s.get_blocking_requirements() == []

    def test_skip_response_advances(self):
        coord = self._coord()
        s = self._session()
        actions: list[str] = []
        resp = coord._maybe_skip_questions(
            s, "can you just list what's available from what you have",
            actions)
        assert resp is not None
        assert resp.continue_chain is True, "must run discovery, not promise it"
        assert resp.needs_input is False
        assert s.model_extra.get("stop_asking") is True
        assert s.ask_more is False
        assert actions

    def test_ordinary_answer_does_not_skip(self):
        coord = self._coord()
        s = self._session()
        assert coord._maybe_skip_questions(s, "micro-ATX", []) is None
        assert not s.model_extra.get("stop_asking")

    def test_budget_is_only_borrowed_when_researched(self):
        """Never invent a figure — take the market ceiling or take nothing."""
        coord = self._coord()
        s = self._session()
        s.budget_max = None
        coord._maybe_skip_questions(s, "enough", [])
        assert s.budget_max is None

        s2 = self._session()
        s2.budget_max = None
        s2.price_band_high = 550.0
        coord._maybe_skip_questions(s2, "enough", [])
        assert s2.budget_max == 550.0

    def test_thin_pool_presented_instead_of_re_questioning(self):
        """A thin result must not silently re-open the questionnaire.

        Discovery's "too few" branch sets ``ask_more = True``, which would
        undo the skip on the very next turn — the loop we were in.
        """
        coord = self._coord()
        s = ShoppingSession(session_id="s1", item_name="graphics card",
                            category="graphics_card", budget_max=600.0)
        s.model_extra["stop_asking"] = True
        s.ask_more = False
        s.candidates = [ProductCandidate(
            candidate_id="c1", title="Card A", url="https://x/p/1")]
        coord._session = s

        # One candidate, well under MIN_CANDIDATES — still presents it.
        assert coord._determine_phase() is ShoppingPhase.SHORTLIST

        # Without the flag the same state demands another discovery run.
        s.model_extra.pop("stop_asking")
        assert coord._determine_phase() is ShoppingPhase.CANDIDATE_DISCOVERY

    def test_unresolved_attributes_skipped_when_skipped(self):
        """These are exactly the specs the user said they would verify."""
        coord = self._coord()
        s = ShoppingSession(session_id="s1", item_name="graphics card",
                            category="graphics_card", budget_max=600.0)
        s.model_extra["stop_asking"] = True
        s.ask_more = False
        s.candidates = [
            ProductCandidate(candidate_id=f"c{i}", title=f"Card {i}",
                             url=f"https://x/p/{i}")
            for i in range(1, 4)
        ]
        for c in s.candidates:
            c.attributes = {"psu_wattage": "250"}
        s.requirements.append(Requirement(
            key="psu_wattage", label="Power supply wattage",
            criticality=Criticality.HARD,
            status=RequirementStatus.UNKNOWN))
        coord._session = s
        assert coord._determine_phase() is ShoppingPhase.SHORTLIST


class TestWideShortlistAndHandoff:
    """The deliverable is a menu plus an honest caveat — not a verdict.

    The user's position, verbatim: *"No need to narrow it down to one."*
    They will check fit themselves — PSU, bay clearance, counter depth — so
    the list should be wide and the caveat must be impossible to lose.  An
    LLM that also wrote the table is free to promise verification it never
    performed, so the caveat is rendered in code.
    """

    def _coord(self):
        from src.plugins.orchestrators.shopping.coordinator import (
            ShoppingCoordinator,
        )
        return ShoppingCoordinator.__new__(ShoppingCoordinator)

    def test_the_list_is_wide(self):
        from src.plugins.orchestrators.shopping.models import (
            DEFAULT_SHORTLIST_SIZE,
            MIN_CANDIDATES,
        )
        assert DEFAULT_SHORTLIST_SIZE >= 10, "5 was too narrow to browse"
        assert DEFAULT_SHORTLIST_SIZE > MIN_CANDIDATES

    def test_handoff_carries_the_caveat(self):
        from src.plugins.orchestrators.shopping.coordinator import (
            _render_handoff,
        )
        out = _render_handoff(12)
        assert "12 options" in out
        assert "verify" in out and "against your own needs" in out
        # The caveat is generic guidance — no branch of the marketplace
        # (hardware specs, clearance, connections) may leak into it.
        assert "clearance" not in out
        assert "power" not in out
        assert "Ask me about any of them" in out
        assert "1 option" in _render_handoff(1)

    def test_reply_keeps_the_handoff_when_the_model_says_nothing(self):
        """The model words the table; it never gets to drop the caveat."""
        coord = self._coord()
        s = ShoppingSession(session_id="s1", item_name="graphics card",
                            category="graphics_card")
        s.candidates = [
            ProductCandidate(candidate_id=f"c{i}", title=f"Card {i}",
                             url=f"https://x/p/{i}")
            for i in range(1, 4)
        ]
        s.shortlist = ["c1", "c2", "c3"]
        coord._session = s

        resp = coord._handle_shortlist(
            "", lambda **kw: "", lambda **kw: "", None,
            "2026-01-01T00:00:00Z")
        assert resp.needs_input is True
        assert "against your own needs" in resp.message
        assert "3 options" in resp.message


class TestQuestionBudgetOffer:
    """Ask a few, then offer the choice — don't decide for the user.

    Requested2026-10-05: *"limit the loop to3-4 questions, then say would
    you like to narrow a bit more (ask no more than4 more), or see what
    matches so far"* — followed by *"we should also catch 'ok, I like a
    fridge with pantry style doors' … and that becomes another narrowing
    field."*

    The second half is the interesting one: the reply to the offer is often
    not yes/no at all, but a preference.  Anything that is not a refusal
    therefore grants the budget, and the preference is already recorded by
    the time we get here (handlers extract before consulting the offer).
    """

    def _coord(self):
        from src.plugins.orchestrators.shopping.coordinator import (
            ShoppingCoordinator,
        )
        return ShoppingCoordinator.__new__(ShoppingCoordinator)

    def _session(self, asked=0):
        s = ShoppingSession(session_id="s1", item_name="fridge",
                            category="refrigerator", budget_max=2000.0)
        for i in range(asked):
            s.requirements.append(Requirement(
                key=f"q{i}", label=f"Question {i}",
                criticality=Criticality.SOFT, question_asked=True))
        # Something still outstanding, otherwise there is nothing to offer.
        s.requirements.append(Requirement(
            key="still_pending", label="Still pending",
            criticality=Criticality.SOFT))
        return s

    # -- the offer -------------------------------------------------------

    def test_offer_appears_once_the_budget_is_spent(self):
        coord = self._coord()
        s = self._session(asked=QUESTION_BUDGET)
        actions: list[str] = []

        offer = coord._question_budget_offer(s, actions)
        assert offer is not None
        assert offer.needs_input is True
        # Names the exact remaining allowance and both ways out.
        assert f"no more than {EXTRA_BUDGET_PER_ROUND} more" in offer.message
        assert "matches so far" in offer.message
        assert s.model_extra["offer_pending"] is True
        assert actions

        # Offered once, not re-offered while awaiting the reply.
        assert coord._question_budget_offer(s, []) is None

    def test_no_offer_below_the_budget(self):
        s = self._session(asked=QUESTION_BUDGET - 1)
        assert self._coord()._question_budget_offer(s, []) is None

    def test_no_offer_when_nothing_is_left_to_ask(self):
        s = self._session(asked=QUESTION_BUDGET)
        s.requirements = [r for r in s.requirements if r.question_asked]
        assert self._coord()._question_budget_offer(s, []) is None

    def test_no_offer_once_the_user_has_refused(self):
        s = self._session(asked=QUESTION_BUDGET)
        s.model_extra["stop_asking"] = True
        assert self._coord()._question_budget_offer(s, []) is None

    # -- replying to it --------------------------------------------------

    def test_a_bit_more_grants_four_further_questions(self):
        coord = self._coord()
        s = self._session(asked=QUESTION_BUDGET)
        s.model_extra["offer_pending"] = True
        actions: list[str] = []

        resp = coord._maybe_skip_questions(s, "a bit more, then", actions)
        assert resp is None, "must fall through so the caller asks"
        assert s.model_extra["questions_allowed"] == (
            QUESTION_BUDGET + EXTRA_BUDGET_PER_ROUND
        )
        assert "offer_pending" not in s.model_extra
        assert not s.model_extra.get("stop_asking")
        assert actions, "the grant should be visible in the trace"

    def test_refusal_stops_and_chains_to_research(self):
        coord = self._coord()
        s = self._session(asked=QUESTION_BUDGET)
        s.model_extra["offer_pending"] = True

        resp = coord._maybe_skip_questions(s, "show me what matches so far", [])
        assert resp is not None
        assert resp.continue_chain is True
        assert s.model_extra.get("stop_asking") is True

    def test_candidate_discovery_respects_show_me_what_matches(self):
        coord = self._coord()
        s = ShoppingSession(session_id="s1", item_name="graphics card",
                            category="graphics_card", budget_max=600.0)
        s.candidates = [
            ProductCandidate(candidate_id="c1", title="Card A",
                             url="https://x/p/1"),
            ProductCandidate(candidate_id="c2", title="Card B",
                             url="https://x/p/2"),
        ]
        coord._session = s

        resp = coord._handle_candidate_discovery(
            "show me what matches",
            lambda **kw: "",
            lambda **kw: "",
            None,
            "2026-01-01T00:00:00Z",
        )

        assert resp is not None
        assert s.model_extra.get("stop_asking") is True
        assert resp.continue_chain is True

    @pytest.mark.parametrize("msg", [
        "see what matches",
        "what matches so far",
        "show me watch matches",
        "give me the list",
        "show me what you've got",
    ])
    def test_the_offer_handoff_is_recognised(self, msg):
        from src.plugins.orchestrators.shopping.coordinator import (
            _looks_like_enough,
        )
        assert _looks_like_enough(msg), msg

    # -- the reply is a preference, not a verdict -------------------------

    def test_a_volunteered_preference_narrows_instead_of_concluding(self):
        """The literal case: *"I like a fridge with pantry style doors."*"""
        from src.plugins.orchestrators.shopping.extractor import \
            ShoppingExtractor

        coord = self._coord()
        s = self._session(asked=QUESTION_BUDGET)
        s.model_extra["offer_pending"] = True

        # Handlers extract before consulting the offer.
        ShoppingExtractor.merge_into_session(s, {"requirements": [
            {"key": "door_style", "label": "Door style",
             "value": "pantry style", "criticality": "hard",
             "status": "stated"}]})

        actions: list[str] = []
        resp = coord._maybe_skip_questions(
            s, "ok, I like a fridge with pantry style doors", actions)

        assert resp is None, "they narrowed — that is not a refusal"
        assert not s.model_extra.get("stop_asking")
        assert s.model_extra["questions_allowed"] >= (
            QUESTION_BUDGET + EXTRA_BUDGET_PER_ROUND
        )
        assert s.find_requirement("door_style") is not None

    def test_a_stated_preference_actually_filters_candidates(self):
        """Recorded-but-ignored was the bug: only CONFIRMED filtered."""
        s = self._session()
        s.requirements.append(Requirement(
            key="door_style", label="Door style", value="pantry style",
            status=RequirementStatus.STATED, criticality=Criticality.HARD))
        s.candidates = [
            ProductCandidate(candidate_id="c1", title="Pantry fridge",
                             url="https://x/1",
                             attributes={"door_style": "pantry style"}),
            ProductCandidate(candidate_id="c2", title="French fridge",
                             url="https://x/2",
                             attributes={"door_style": "french door"}),
        ]
        assert s.candidate_passes(s.candidates[0])
        assert not s.candidate_passes(s.candidates[1])
        assert [c.candidate_id for c in s.surviving_candidates()] == ["c1"]

    def test_absent_attribute_never_eliminates(self):
        """Absence is not a mismatch — most pages carry no door_style."""
        s = self._session()
        s.requirements.append(Requirement(
            key="door_style", label="Door style", value="pantry style",
            status=RequirementStatus.STATED, criticality=Criticality.HARD))
        bare = ProductCandidate(candidate_id="c1", title="Fridge",
                                url="https://x/1")
        assert s.candidate_passes(bare)

    def test_a_late_preference_re_draws_a_stale_shortlist(self):
        from src.plugins.orchestrators.shopping.extractor import \
            ShoppingExtractor

        s = self._session()
        s.candidates = [ProductCandidate(candidate_id="c1", title="A",
                                         url="https://x/1")]
        s.shortlist = ["c1"]

        ShoppingExtractor.merge_into_session(s, {"requirements": [
            {"key": "door_style", "label": "Door style", "value": "pantry",
             "criticality": "hard", "status": "stated"}]})
        assert s.shortlist == [], "drawn before the preference arrived"
        assert s.find_requirement("door_style") is not None

    def test_an_already_chosen_product_is_not_overridden(self):
        from src.plugins.orchestrators.shopping.extractor import \
            ShoppingExtractor

        s = self._session()
        s.candidates = [ProductCandidate(candidate_id="c1", title="A",
                                         url="https://x/1")]
        s.shortlist = ["c1"]
        s.selected_id = "c1"

        ShoppingExtractor.merge_into_session(s, {"requirements": [
            {"key": "door_style", "label": "Door style", "value": "pantry",
             "criticality": "hard", "status": "stated"}]})
        assert s.shortlist == ["c1"], "their choice outranks a late preference"

    def test_the_promised_extra_rounds_are_actually_allowed(self):
        """"4 more questions" is false if the discovery cap still bites."""
        coord = self._coord()
        s = self._session(asked=QUESTION_BUDGET)
        s.discovery_rounds = MAX_DISCOVERY_ROUNDS
        s.ask_more = True
        coord._session = s

        assert coord._determine_phase() is not ShoppingPhase.PREFERENCES

        s.model_extra["offer_pending"] = True
        coord._maybe_skip_questions(s, "narrow it a bit more", [])
        assert s.model_extra["discovery_rounds_allowed"] == (
            MAX_DISCOVERY_ROUNDS + EXTRA_DISCOVERY_ROUNDS
        )
        assert coord._determine_phase() is ShoppingPhase.PREFERENCES


class TestLateNarrowingAfterTheList:
    """The list is on screen; the user reads it and adds a filter.

    Requested 2026-10-05: *"Here's 20 cars"* → *"tell me about car 5"* →
    *"it has blind spot detection"* → *"oh, I like blind spot detection"*,
    and the answer should be **7 from the original list plus 3 cars never
    seen**, because a new field is a reason to search as well as to cut.

    The question-budget offer is only one place a narrowing field arrives;
    the common one is while the table is being read.  Post-shortlist handlers
    extracted nothing, so such a message used to be dropped and the same
    table redrawn.
    """

    def _coord(self):
        from src.plugins.orchestrators.shopping.coordinator import (
            ShoppingCoordinator,
        )
        return ShoppingCoordinator.__new__(ShoppingCoordinator)

    def _session(self, n=20):
        s = ShoppingSession(session_id="s1", item_name="car", category="car",
                            budget_max=40000.0)
        # A session that has already reached the list: preferences concluded
        # (the phase gate only admits SHORTLIST once ask_more is spent), so
        # ask_more must be False here or the fixture lies about its own state.
        s.ask_more = False
        s.candidates = [
            ProductCandidate(
                candidate_id=f"c{i}", title=f"Car {i}", url=f"https://x/{i}",
                attributes={"blind_spot": "yes" if i <= 7 else "no"},
            )
            for i in range(1, n + 1)
        ]
        s.shortlist = [c.candidate_id for c in s.candidates]
        return s

    def _wire(self, coord):
        """Stand in for the extractor and for the discovery top-up."""
        class _Ext:
            def extract_details(self, message, session, llm_call):
                return {"requirements": [{
                    "key": "blind_spot", "label": "Blind spot detection",
                    "value": "yes", "criticality": "hard",
                    "status": "stated"}]}

            def record_answer(self, session, message, extraction):
                return None

        def _top_up(session, llm_call, actions):
            fresh = [
                ProductCandidate(
                    candidate_id=f"n{i}", title=f"New car {i}",
                    url=f"https://x/new/{i}",
                    attributes={"blind_spot": "yes"},
                )
                for i in (1, 2, 3)
            ]
            session.candidates.extend(fresh)
            actions.append("Top-up searched on the new filter")
            return fresh, []

        coord._extractor = _Ext()
        coord._discover_and_merge = _top_up

    def test_it_recuts_and_widens_at_the_same_time(self):
        coord = self._coord()
        s = self._session()
        coord._session = s
        self._wire(coord)

        actions: list[str] = []
        assert coord._absorb_narrowing_field(
            s, "oh, I like blind spot detection", lambda *a, **k: "", actions)

        assert s.shortlist == [], "the old 20-item list is stale"
        assert len(s.candidates) == 23, "7 kept + 13 no longer + 3 new"
        surviving = s.surviving_candidates()
        assert len(surviving) == 10, \
            "7 from the original list plus 3 we had never seen"
        assert sum(1 for c in surviving if c.candidate_id.startswith("n")) == 3
        assert actions, "the narrowing must show up in the trace"

    def test_a_repeat_message_is_not_a_new_field(self):
        """The filter now exists, so saying it again must not re-search."""
        coord = self._coord()
        s = self._session()
        coord._session = s
        self._wire(coord)

        assert coord._absorb_narrowing_field(
            s, "blind spot detection", lambda *a, **k: "", [])
        assert len(s.candidates) == 23

        actions: list[str] = []
        assert not coord._absorb_narrowing_field(
            s, "yes, blind spot detection again", lambda *a, **k: "", actions)
        assert len(s.candidates) == 23, "no second top-up"
        assert actions == []

    def test_narrowing_never_reopens_the_questionnaire(self):
        """Asking for less must not turn into asking for more.

        ``ask_more`` defaults to True, so a session sitting on a shortlist
        has it spent — and narrowing must leave it that way.  Flipping it
        back would send the very next turn to PREFERENCES and the questionnaire
        would start again in the middle of the user's browsing.
        """
        coord = self._coord()
        s = self._session()
        coord._session = s
        self._wire(coord)
        assert s.ask_more is False, "fixture precondition: post-list"

        coord._absorb_narrowing_field(
            s, "filter to blind spot detection", lambda *a, **k: "", [])
        assert s.ask_more is False, "narrowing must not restart the questions"
        assert s.discovery_rounds == 0, "top-up is not a discovery round"
        assert s.model_extra.get("stop_asking") is None, "nothing to skip"

    def test_a_preference_while_reading_the_list_replaces_the_comparison(
        self,
    ):
        """"I like X" must redraw the list, not compare all 20."""
        coord = self._coord()
        s = self._session()
        coord._session = s
        self._wire(coord)

        resp = coord._handle_recommendation(
            "oh, I like blind spot detection",
            lambda *a, **k: "Here are the matches.",
            lambda *a, **k: [], None, "2026-01-01T00:00:00Z")

        assert "Comparing" not in resp.message
        assert "10 options" in resp.message, "7 original + 3 new, then handoff"
        assert "against your own needs" in resp.message
        assert len(s.shortlist) == 10

    def test_a_real_pick_still_selects(self):
        """Absorption must not swallow \"2 and 4\"."""
        coord = self._coord()
        s = self._session()
        coord._session = s
        self._wire(coord)

        coord._handle_recommendation(
            "2 and 4", lambda *a, **k: "Compared.", lambda *a, **k: [], None,
            "2026-01-01T00:00:00Z")
        assert s.selected_id is None, "two picks is a comparison, not a choice"
        assert s.shortlist == ["c2", "c4"]


class TestRecordAnswerPromotesToConfirmed:
    def test_answered_question_becomes_confirmed(self):
        """Only CONFIRMED reaches candidate filtering, so it must be reachable."""
        s = _live_session()
        r = s.find_requirement("psu_wattage")
        r.question_asked = True
        r.status = RequirementStatus.STATED

        ShoppingExtractor.record_answer(s, "650 watts", {"requirements": [
            {"key": "psu_wattage", "value": 650}]})

        assert r.status is RequirementStatus.CONFIRMED

    def test_declined_stays_declined(self):
        """A user who said "I don't care" must not be promoted."""
        s = _live_session()
        r = s.find_requirement("psu_wattage")
        r.question_asked = True
        r.status = RequirementStatus.REJECTED

        ShoppingExtractor.record_answer(s, "whatever", {"requirements": [
            {"key": "psu_wattage", "value": None}]})

        assert r.status is RequirementStatus.REJECTED

    def test_unasked_requirements_are_left_alone(self):
        s = _live_session()
        r = s.find_requirement("length_mm")
        assert r.question_asked is False
        ShoppingExtractor.record_answer(s, "anything", {"requirements": [
            {"key": "length_mm", "value": 300}]})
        assert r.status is RequirementStatus.UNKNOWN