"""
Prompt templates for the Shopping Coordinator orchestrator.

Centralised here so they can be tuned without touching orchestration logic.

Conventions (mirrored from ``vacation/prompts.py``):

1. Module-level functions only — no class.
2. Every prompt opens with ``session.to_context_block()``.
3. JSON braces are escaped (``{{`` / ``}}``) inside f-strings.
4. Structured-extraction prompts end with ``Return JSON only.``
5. Closed status vocabularies the code later branches on.
6. Nullable state renders as ``{value or 'unknown'}``; lists get a fallback.
"""

from __future__ import annotations

from src.plugins.orchestrators.shopping.models import (
    ProductCandidate,
    Requirement,
    ShoppingPhase,
    ShoppingSession,
)


# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

REQUIRED_BY_PHASE: dict[ShoppingPhase, list[str]] = {
    ShoppingPhase.UNDERSTANDING: ["item_name", "category"],
    # Driven by the category template, not by a fixed field list.
    ShoppingPhase.COMPATIBILITY: [],
    ShoppingPhase.BUDGET: ["budget_max"],
    ShoppingPhase.PREFERENCES: [],
    ShoppingPhase.CANDIDATE_DISCOVERY: [],
    ShoppingPhase.ATTRIBUTE_RESOLUTION: [],
    ShoppingPhase.SHORTLIST: [],
    ShoppingPhase.RECOMMENDATION: [],
    ShoppingPhase.SOURCING: [],
    ShoppingPhase.COMPLETED: [],
}

CRITICALITY_VALUES = ["hard", "soft"]
STATUS_VALUES = ["stated", "inferred", "confirmed", "rejected", "unknown"]


def get_missing_fields(session: ShoppingSession) -> list[str]:
    """Required session fields still missing for the current phase.

    An empty string counts as missing, not just ``None`` — the extraction step
    can produce ``item_name=""`` before it knows the item.
    """
    try:
        phase = ShoppingPhase(session.phase)
    except ValueError:
        phase = ShoppingPhase.UNDERSTANDING
    required = REQUIRED_BY_PHASE.get(phase, [])
    return [f for f in required if not getattr(session, f, None)]


def _confirmed_labels(session: ShoppingSession) -> str:
    """Comma-separated labels of CONFIRMED requirements."""
    return (
        ", ".join(r.label for r in session.requirements if r.status.value == "confirmed")
        or "(none yet)"
    )


# ---------------------------------------------------------------------------
# Phase 1: Understanding prompts
# ---------------------------------------------------------------------------


def extract_requirements(message: str, current_state: str) -> str:
    """Prompt for extracting structured shopping details from natural language.

    Called on essentially every turn, so it must be tolerant: the user may be
    answering a question, volunteering new information, or changing their mind.
    """
    return f"""
Extract shopping details from the user's message.

{current_state}

User message: "{message}"

Identify:
- item_name: what they want to buy
- category: a short lowercase category slug, e.g. "graphics_card", "refrigerator"
- use_case: what it is for, if stated
- budget_min / budget_max: numbers, not strings. "under $1500" → budget_max 1500.
                         "a few hundred" → budget_max 300.
- requirements: every constraint, preference, or must-have they mentioned.

For each requirement return:
  key           snake_case identifier, e.g. "psu_wattage", "ice_type"
  label         human phrasing for a question, e.g. "Power supply wattage"
  value         what they said, normalised ("16GB", 450, "yes", "cubed")
  criticality   "hard" if a candidate violating it would be disqualified,
                "soft" if it is only a preference
  status        "stated" for anything they said explicitly.
                Use "inferred" only for a soft requirement you deduced.
  discovered_by "user"

Rules:
- Only extract what is stated or strongly implied. Do not invent constraints.
- "I don't care about X" → requirement with value null, status "rejected".
- "Windows 11, i7, 450 watt" → three separate requirements, not one string.
- An answer to a question you asked earlier is a requirement with that key.
- Do not re-extract something already confirmed in the state above.

Respond with JSON:
{{
  "item_name": string|null,
  "category": string|null,
  "use_case": string|null,
  "budget_min": number|null,
  "budget_max": number|null,
  "requirements": [
    {{"key": string, "label": string, "value": any,
      "criticality": "hard"|"soft", "status": "stated", "discovered_by": "user"}}
  ],
  "clarification": string|null
}}

Return JSON only.
"""


def next_question(
    session: ShoppingSession,
    pending: list[Requirement],
) -> str:
    """Prompt for asking the user about outstanding considerations."""
    ask = "\n".join(f"- {r.label} ({r.criticality.value})" for r in pending)
    return f"""
{session.to_context_block()}

Ask the user about these outstanding considerations:
{ask}

Rules:
- Ask about at most {len(pending)} of them in a single message.
- Group them naturally into one short message; do not number a questionnaire.
- Explain briefly WHY you are asking when it is not obvious.
- If one answer would likely imply others, ask only for the root one.
- Do not repeat anything already asked and answered.
- Do not mention these are "requirements" or talk about the data model.

Example tone: "A couple of quick questions first: what CPU are you running,
and what's your power supply wattage?"

Keep it to 1-3 sentences. Be warm and conversational.
Return the question text only.
"""


def generate_followup(
    session: ShoppingSession,
    pending: list[Requirement],
    intro: str = "",
) -> str:
    """Prompt for a natural follow-up given what is still outstanding.

    ⚠️ **Both halves of the requirement state must be shown.**  Live on
    2026-10-05: with only ``pending`` rendered, the model saw

        Outstanding considerations:
        - CPU model (soft)

    and re-asked for the CPU three times in a row, even though the stored
    requirement already held ``value="i7-11700K"``.  The prompt said "never
    repeats a question the user has already answered" while never telling the
    model *which* questions those were — the answered values were in the
    session row and never reached the prompt.

    So the prompt now carries:
      * what is still outstanding, and
      * what is already known, with values.

    The model can then honour the instruction it was always given.  A
    requirement with a value is stated, not outstanding.
    """
    ask = "\n".join(f"- {r.label} ({r.criticality.value})" for r in pending) or "(none)"

    # ⚠️ Split by STATE, never by "not in this turn's pending list".
    #
    # ``pending`` is capped at MAX_QUESTIONS_PER_TURN.  Computing "known" as
    # its complement silently filed every requirement beyond the cap under
    # "do NOT ask about these again — the user has already had their chance",
    # when they had never been asked at all.  Live on 2026-10-05 that silenced
    # three hard requirements (case form factor, card length, CPU model).
    pending_keys = {p.key for p in pending}
    established = [
        r for r in session.requirements
        if r.key not in pending_keys and (r.is_satisfied() or r.question_asked)
    ]
    # Open, never asked, but beyond this turn's cap — they come next.
    queued = [
        r for r in session.requirements
        if r.key not in pending_keys
        and not r.is_satisfied()
        and not r.question_asked
    ]

    def _lines(reqs: list[Requirement]) -> str:
        if not reqs:
            return "(none)"
        return "\n".join(
            f"- {r.label}: "
            + (f"{r.value}" if r.value not in (None, "") else "(not specified)")
            + f" [{r.status.value}]"
            for r in reqs
        )

    ask = "\n".join(f"- {r.label} ({r.criticality.value})" for r in pending) or "(none)"

    budget = (
        f"up to {session.budget_max:g} {session.currency}"
        if session.budget_max is not None
        else "unknown"
    )
    queue_block = (
        f"\nStill to ask (NOT this turn, do not raise them now):\n"
        f"{_lines(queued)}\n"
        if queued
        else ""
    )
    intro_block = f"""
Context to open with (include it, in your own words):
{intro}

""" if intro else ""
    return f"""
{session.to_context_block()}

You are mid-conversation with someone shopping for {session.item_name or 'something'}.
Their budget is {budget}.
{intro_block}
Already established — do NOT ask about these again:
{_lines(established)}
{queue_block}
Ask about ONLY these this turn:
{ask}

Generate a short, conversational reply that:
- Asks ONLY about the items listed under "Ask about ONLY these this turn".
- NEVER asks about anything under "Already established" — including price
  whenever a budget is stated above. A stated budget IS the price range.
- Does NOT raise the "Still to ask" items; they come in a later turn.
- Briefly reflects what you now know.

Example tone: "Thanks — 320W at the top end, so your 650W supply has plenty
of headroom. What form factor is the case: ATX, micro-ATX or mini-ITX?"

Keep it to 1-3 sentences. Be warm and natural. No bullet lists, no headings.
Return the message text only.
"""


def discover_attributes(session: ShoppingSession) -> str:
    """Prompt for the open-ended attribute-discovery loop.

    This is the engine that distinguishes this orchestrator: it may surface a
    new attribute nobody mentioned, and it signals convergence with
    ``ask_more``.
    """
    known = (
        "\n".join(
            f"- {r.key}: {r.label} ({r.status.value})" for r in session.requirements
        )
        or "(none yet)"
    )
    return f"""
{session.to_context_block()}

Attributes already known about this purchase:
{known}

Based on the item ("{session.item_name}") and its category
("{session.category}"), what OTHER attributes materially affect whether a given
product is a good choice?

Consider:
- Compatibility and fit constraints for this specific category
- Attributes the user can answer from their OWN situation — space, budget,
  intended use, what they already own — without looking anything up
- Distinctions that matter *within* this category, not generic ones

Do NOT propose:
- Engineering specifications: clock speed, memory type, core counts, thermal
  or power design, connector revisions, model numbers.  The user cannot
  answer these from memory, would have to go and check, and has said they
  are not interested — they will verify such figures against their own
  hardware themselves.
- Anything already listed above
- Anything the user has already rejected
- Marketing fluff with no bearing on fit or suitability

Example for a refrigerator: if ice is wanted, whether it is internal tap or
external, and whether cubed or crushed, both materially change what to buy —
and the user has those answers.  A condenser rating is not such a question.

Respond with JSON:
{{
  "new_requirements": [
    {{"key": string, "label": string, "criticality": "hard"|"soft"}}
  ],
  "ask_more": boolean
}}

Reserve "hard" for genuine fit or compatibility constraints the user can
state from their own situation.  Use "soft" for preferences.  A hard
requirement blocks the shortlist, so a hard requirement the user cannot
answer without research blocks it forever.

Set ask_more to false once further questions would not meaningfully narrow the
field of candidates, or would only yield specifications the user would have
to look up.  Bias toward false: skipping one question is cheap, and the user
has told us they would rather see the list.

Return JSON only.
"""


# ---------------------------------------------------------------------------
# Phase 2: Research prompts
# ---------------------------------------------------------------------------


def research_price_band(session: ShoppingSession) -> str:
    """Prompt for researching the realistic market price range.

    Powers the "I'm seeing roughly $400 to $1400 for this class of card" line.
    """
    reqs = (
        "\n".join(f"- {r.label}" for r in session.get_hard_requirements()) or "(none)"
    )
    return f"""
{session.to_context_block()}

The user is shopping for: {session.item_name} (category: {session.category})
Hard constraints they care about:
{reqs}

What is the realistic current market price range for this kind of product?

Respond with JSON:
{{
  "low": number,
  "high": number,
  "currency": string,
  "confidence": "high"|"medium"|"low",
  "note": string
}}

Use realistic street prices, not list prices. If the category spans a very wide
range, give the range that most buyers in this class actually pay.

Return JSON only.
"""


def author_search_queries(session: ShoppingSession) -> str:
    """Prompt for authoring web search queries that surface real products."""
    reqs = (
        ", ".join(
            r.label for r in session.requirements if r.status.value == "confirmed"
        )
        or "(none)"
    )
    return f"""
{session.to_context_block()}

Write web search queries that will surface real, purchasable products for:
  Item:     {session.item_name}
  Category: {session.category}
  Must have: {reqs}
  Budget:   up to {session.budget_max or "unspecified"}

Rules:
- 3 to 5 queries.
- Each should be a real search a person would type.
- Include at least one that names the category and price class, and at least
  one that targets a specific technical attribute or compatibility term.
- No site: operators, no quotes around everything, no marketing adjectives.

Example for a crossfire-compatible graphics card under $1500:
  "crossfire compatible graphics card"
  "best gpu under 1500 crossfire support"
  "dual gpu graphics card crossfire ready"

Respond with JSON: {{"queries": [string, string, ...]}}
Return JSON only.
"""


def extract_products(
    session: ShoppingSession,
    pages: list,
    max_items: int = 8,
) -> str:
    """Prompt for extracting purchasable products from several pages at once.

    Batching matters for latency — one LLM call per turn rather than one per
    page.  ``pages`` is a list of :class:`FetchedPage`.
    """
    blocks = []
    for i, page in enumerate(pages, 1):
        blocks.append(
            f"--- PAGE {i} ---\n"
            f"URL: {page.url}\n"
            f"TITLE: {page.title}\n"
            f"CONTENT:\n{page.text[:6000]}"
        )
    body = "\n\n".join(blocks)
    reqs = ", ".join(r.key for r in session.get_hard_requirements()) or "(none)"
    return f"""
{session.to_context_block()}

Extract purchasable products from the following pages. The user cares about
these attributes: {reqs}.

{body}

For each distinct real product return:
  title, brand, model, price (number, or null), currency,
  availability ("in_stock" | "out_of_stock" | "unknown"),
  attributes: an object keyed by the attribute keys above, filled ONLY with
              values actually stated on the page
  url

CRITICAL RULES:
- Only extract a price that literally appears in the page content. If no price
  is present, set price to null. NEVER estimate or recall a price from memory.
- Only fill an attribute when the page states it. Use null otherwise.
  Do not infer specs from the product name.
- Skip pages that are search results, category listings, or reviews with no
  purchasable product.
- Return at most {max_items} products, best match first.

Respond with JSON: {{"products": [ ... ]}}
Return JSON only.
"""


def enrich_product(
    session: ShoppingSession,
    candidate: ProductCandidate,
    page_text: str,
) -> str:
    """Prompt for pulling review sentiment into pros/cons."""
    return f"""
{session.to_context_block()}

Product: {candidate.title}
Brand: {candidate.brand or 'unknown'}
Price: {candidate.price if candidate.price_verified else 'not verified'}

Source content:
{page_text[:5000]}

Summarise the real-world strengths and weaknesses for THIS user's stated needs:
{_confirmed_labels(session)}

Respond with JSON:
{{
  "pros": [string, ...],
  "cons": [string, ...],
  "rating": number|null,
  "review_count": number|null
}}

Base every point on the content above. Do not invent drawbacks. If the content
is thin, return empty arrays rather than generic filler.

Return JSON only.
"""


# ---------------------------------------------------------------------------
# Phase 3: Presentation prompts
# ---------------------------------------------------------------------------


def rank_candidates(
    session: ShoppingSession,
    candidates: list[ProductCandidate],
) -> str:
    """Prompt for ordering candidates by fit to the user's stated needs."""
    detail = "\n\n".join(
        f"[{i}] {c.title}\n"
        f"    Price: {f'{c.price:g} {c.currency}' if c.price_verified else 'not verified'}\n"
        f"    Rating: {c.rating if c.rating is not None else 'unknown'}\n"
        f"    Attributes: "
        f"{', '.join(f'{k}: {v}' for k, v in list(c.attributes.items())[:5]) or 'not listed'}\n"
        f"    URL: {c.url}"
        for i, c in enumerate(candidates, 1)
    )
    return f"""
{session.to_context_block()}

Rank these candidate products by how well they fit what the user told you.

{detail}

Rules:
- Return every candidate exactly once, best fit first.
- Never drop or add candidates.
- Judge only against the user's stated needs, not general prestige.
- A lower price that meets every requirement beats a pricier one that does not.

Respond with JSON: {{"order": [integer positions in best-first order]}}
Return JSON only.
"""


def build_shortlist(
    session: ShoppingSession,
    candidates: list[ProductCandidate],
) -> str:
    """Prompt for the numbered shortlist — the most user-visible prompt.

    The numbering must be deterministic and must survive the user's "1 and 3".
    """
    rows = []
    for i, c in enumerate(candidates, 1):
        attrs = ", ".join(f"{k}: {v}" for k, v in list(c.attributes.items())[:4])
        price = f"{c.price:g} {c.currency}" if c.price_verified else "not verified"
        reviews = f" ({c.review_count} reviews)" if c.review_count else ""
        rows.append(
            f"[{i}] {c.title}\n"
            f"    Brand: {c.brand or 'unknown'}\n"
            f"    Price: {price}\n"
            f"    Rating: {c.rating if c.rating is not None else 'unknown'}"
            f"{reviews}\n"
            f"    Key specs: {attrs or 'not listed'}\n"
            f"    URL: {c.url}"
        )
    body = "\n\n".join(rows)
    return f"""
{session.to_context_block()}

Present these candidate products to the user as a numbered shortlist.

{body}

Rules:
- Keep the numbering exactly as given, in the same order. The user will refer
  to items by number, so item [1] must stay item [1].
- Use a markdown table with columns: #, Product, Key specs, Price, Rating.
- Put the product name in the # column's row as a markdown link to its URL.
- Write "not verified" when the price is unconfirmed. Never invent a price.
- Below the table, add one line noting anything that stood out — a standout
  value, a shared limitation, or a genuine trade-off between the options.
- End by inviting them to pick, and tell them they can reply with numbers
  like "1 and 3".

Keep it tight. No preamble, no restating their requirements.
"""


def recommend_single(
    session: ShoppingSession,
    chosen: list[ProductCandidate],
) -> str:
    """Prompt for recommending one winner among the chosen candidates."""
    detail = "\n\n".join(
        f"{c.title}\n"
        f"  Price: {f'{c.price:g} {c.currency}' if c.price_verified else 'not verified'}\n"
        f"  Pros: {'; '.join(c.pros) or 'not assessed'}\n"
        f"  Cons: {'; '.join(c.cons) or 'not assessed'}\n"
        f"  URL: {c.url}"
        for c in chosen
    )
    return f"""
{session.to_context_block()}

The user picked from the shortlist. Here are the ones they chose:

{detail}

Recommend ONE and say why, in terms of what THEY told you they need:
{_confirmed_labels(session)}

Rules:
- Name the winner explicitly and first.
- Give the reason by referencing their actual constraints, not generic merit.
- Briefly note what the alternative gives up, so the trade-off is visible.
- If the choice is genuinely close, say so rather than manufacturing a verdict.
- Offer to find out where to buy it.
- Never state a price that was not verified on the page.

Keep it to 1-2 short paragraphs. Be direct.
"""


def find_retailers(
    session: ShoppingSession,
    candidate: ProductCandidate,
    profiles: list | None = None,
) -> str:
    """Prompt for finding where to buy the selected candidate.

    ⚠️ **The model is handed every URL we actually fetched, and may use only
    those.**  Before 2026-10-05 this prompt carried a title, brand and model
    and *no URLs at all*, while insisting "Include the direct URL for every
    option."  With nothing to ground on, the model recalled purchase links
    from memory — which is why every offer came back dead: Newegg returned a
    200 serving a different product (RTX 2070 for an RTX 3060 Ti), Amazon
    404'd outright, and the item number had been invented to match a correct-
    looking slug.

    A missing URL is now an acceptable answer: the model is told to name the
    retailer and set ``url`` to null rather than fabricate a link.

    ``profiles`` is the country-aware menu from
    :func:`~src.plugins.orchestrators.shopping.retailers.profiles_for`.  It
    was absent until 2026-10-05, so the offer list was whatever the model
    happened to recall: Best Buy sits in that menu and was never named, and
    Staples was never considered at all.  Passing it makes "who sells this,
    in the user's market" a code-owned fact rather than a memory lookup.
    """
    price = (
        f"{candidate.price:g} {candidate.currency}"
        if candidate.price_verified
        else "not verified"
    )

    # Only URLs the app really retrieved.  Dedupe, candidate first so the
    # selected product leads.
    known: list[tuple[str, str]] = []
    seen: set[str] = set()
    for c in (candidate, *session.candidates):
        url = (getattr(c, "url", "") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        known.append((url, getattr(c, "title", "") or ""))
    known_block = (
        "\n".join(f"- {url}\n      {title}" for url, title in known)
        or "(none — no product pages were fetched this session)"
    )

    # Retailers that carry this category in the user's market, straight from
    # the profile table.  Omitted when the caller supplies none, so a
    # two-argument call stays valid.
    menu_block = ""
    if profiles:
        lines = "\n".join(f"- {p.name} ({p.domain})" for p in profiles)
        menu_block = f"""
Retailers that carry this category in the user's market, from our own table
(prefer these — the list already accounts for their country):
{lines}
"""

    # ⚠️ Prices are deliberately NOT collected from this call.  Sourcing never
    # fetches the retailer pages, so the model has no price source: live on
    # 2026-10-05 it returned 549.99 for three different retailers — identical,
    # and matching no page we had read.  The app takes price from its own
    # records instead (see ``_research_retailers``).

    return f"""
{session.to_context_block()}

Find where the user can buy this product:

  Product: {candidate.title}
  Brand:   {candidate.brand or 'unknown'}
  Model:   {candidate.model or 'unknown'}
  Price:   {price}
{menu_block}
Product pages we actually fetched — the ONLY URLs you may report:
{known_block}

Rules:
- Report a URL only if it appears in the list above. NEVER construct,
  guess, or recall a purchase link from memory. A URL we did not fetch is
  almost certainly wrong — dead, or a different product entirely.
- Any URL outside that list is removed automatically before the user sees
  it, so including one only wastes the turn.
- It is fine to name a retailer with no link: set "url" to null. A store we
  could not reach is still useful to a person who can visit it themselves.
- Do NOT report prices. Sourcing never fetches retailer pages, so you have no
  price source; the app reads price from its own records and builds the table
  from them. Always return "price": null.
- Distinguish online stock from in-store stock. In-store options must say so.
- If nothing is genuinely known, return an empty offers list rather than
  filling the gap.

Respond with JSON:
{{
  "offers": [
    {{"retailer": string, "url": string|null, "price": null,
      "currency": string, "in_stock": boolean|null,
      "is_store_only": boolean, "store_name": string|null,
      "note": string|null}}
  ],
  "recommendation": string
}}

The recommendation should say which option is best and why, in one sentence.
It is rendered ABOVE a table the app builds from the rows you return, so:
- Do NOT restate prices, retailers, links, or stock — the table already
  shows them, and repeating them is where the two would disagree.
- Say what the table cannot: which to pick and why, or why the list is
  short (e.g. several retailers block automated visits).
- If you have nothing worth adding beyond restating the rows, return an
  empty string.

Return JSON only.
"""


def confirm_selection(
    session: ShoppingSession,
    candidate: ProductCandidate,
) -> str:
    """Prompt for confirming the final selection."""
    price = (
        f"{candidate.price:g} {candidate.currency}"
        if candidate.price_verified
        else "price not verified"
    )
    return f"""
{session.to_context_block()}

The user has settled on:
  {candidate.title}
  {price}
  {candidate.url}

Confirm the choice in one or two sentences, restating the key specs that match
what they asked for. Do not invent a price, availability, or retailer.

ALWAYS end with a question — the caller sets needs_input, so the badge tells
the user a reply is awaited. A confirmation with no question mark leaves them
with nothing to answer. Ask the natural next step: whether you should find
where to buy it and roughly what it costs.

Return the confirmation text only.
"""


# ---------------------------------------------------------------------------
# Phase 4: Degradation prompts
# ---------------------------------------------------------------------------


def handle_research_failure(session: ShoppingSession) -> str:
    """Fallback message when product research yields nothing usable."""
    return f"""
{session.to_context_block()}

We could not retrieve any product pages this time. Tell the user honestly that
the search came back empty, and ask whether they would like to try again with a
different search, or whether they would rather tell you more about what they
need so the next attempt is better targeted.

Do not blame the user. Do not invent products or prices. Keep it to 2
sentences.

Return the message text only.
"""