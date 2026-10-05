"""
LLM-driven product extraction from fetched pages.

Two responsibilities:

* :meth:`ProductExtractor.extract_candidates` — read several pages in **one**
  LLM call.  Batching matters: the coordinator has no streaming channel, so a
  per-page call loop would make a turn feel broken.
* :meth:`ProductExtractor.enrich_candidate` — pull review sentiment into
  ``pros`` / ``cons`` once a candidate survives filtering.

Validation after extraction is mandatory.  A candidate with no title, or with a
price that did not appear on the page, is the last line of defence against a
hallucinated shortlist.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.parse import urlparse

from src.plugins.orchestrators.shopping.extractor import ShoppingExtractor
from src.plugins.orchestrators.shopping.fetch import FetchedPage
from src.plugins.orchestrators.shopping.models import (
    ProductCandidate,
    ShoppingSession,
)
from src.plugins.orchestrators.shopping.prompts import enrich_product, extract_products

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def candidate_id_for(url: str, title: str) -> str:
    """Stable id derived from URL + title so re-discovery upserts, not duplicates."""
    digest = hashlib.sha1(f"{url}|{title}".encode("utf-8", "replace")).hexdigest()
    return f"c_{digest[:10]}"


def offer_id_for(candidate_id: str, retailer: str, url: str) -> str:
    digest = hashlib.sha1(f"{candidate_id}|{retailer}|{url}".encode()).hexdigest()
    return f"o_{digest[:10]}"


def _coerce_price(value: Any) -> float | None:
    """Coerce an extracted price to a float, or ``None``."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "")
    # Strip a trailing currency code, e.g. "1299.00 USD"
    parts = [p for p in text.split() if p]
    for part in parts:
        try:
            return float(part)
        except ValueError:
            continue
    return None


class ProductExtractor:
    """Turns fetched pages into validated :class:`ProductCandidate` objects."""

    def __init__(self) -> None:
        self._parse_json = ShoppingExtractor._parse_json

    # -- batch extraction --------------------------------------------------

    def extract_candidates(
        self,
        pages: list[FetchedPage],
        session: ShoppingSession,
        llm_call: Callable[..., str],
    ) -> list[ProductCandidate]:
        """Extract every purchasable product across *pages* in one LLM call."""
        if not pages:
            return []

        prompt = extract_products(session, pages, max_items=len(pages) * 2)
        try:
            response = llm_call(
                prompt,
                system=(
                    "Extract purchasable products from the supplied pages. "
                    "Respond with JSON only."
                ),
            )
        except Exception as exc:
            logger.debug("Product extraction LLM call failed: %s", exc)
            return []

        raw_products = self._product_list(response)
        if not isinstance(raw_products, list):
            return []

        by_url = {p.url: p for p in pages}
        by_domain_path = {dedupe(p.url): p for p in pages}

        candidates: list[ProductCandidate] = []
        seen: set[str] = set()
        for raw in raw_products:
            if not isinstance(raw, dict):
                continue
            page = self._match_page(raw, by_url, by_domain_path)
            candidate = self._validate(raw, page, session)
            if candidate is None:
                continue
            if candidate.candidate_id in seen:
                continue
            seen.add(candidate.candidate_id)
            candidates.append(candidate)

        logger.info(
            "Extracted %d candidate(s) from %d page(s)", len(candidates), len(pages)
        )
        return candidates

    @staticmethod
    def _product_list(response: str) -> list[Any] | None:
        """Get the product array out of the model's reply, either shape.

        ⚠️ The prompt asks for ``{"products": [ ... ]}`` but models do not
        reliably honour it: live on 2026-10-05 mistral answered with a bare
        JSON **array** of two real products (ASUS and MSI RTX 3070, $549.99).
        The old code read only ``data.get("products")``, so a correct reply
        yielded ``None`` and every product was dropped — the user then saw
        "I only found 0 option(s)" against a page that had been read
        perfectly.  The failure was silent: no error, just an empty list.

        ⚠️ Do NOT route this through ``_parse_json`` first.  That helper
        collapses any non-dict to ``{}``, which would make the dict branch
        below win every time and the array branch unreachable.  Parse the raw
        text and branch on the actual type.

        A bare array is only treated as a product list when every element is
        an object, so a stray JSON array of strings cannot be mistaken for
        one.
        """
        text = (response or "").strip()
        if text.startswith("```"):
            lines = [l for l in text.split("\n")[1:]
                     if not l.strip().startswith("```")]
            text = "\n".join(lines)
        if not text:
            return None

        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            # Not a single clean value — fall back to the object-scavenging
            # behaviour, which handles prose wrapped around ``{...}``.
            parsed = ShoppingExtractor._parse_json(response)

        if isinstance(parsed, dict):
            products = parsed.get("products")
            return products if isinstance(products, list) else None

        if isinstance(parsed, list) and all(
            isinstance(item, dict) for item in parsed
        ):
            # ``[]`` legitimately means "no products"; a non-empty array of
            # non-dicts (e.g. ``["a", "b"]``) falls through to None.
            if parsed:
                logger.debug(
                    "Product extraction returned a bare array; treating it as "
                    "the product list (%d item(s))", len(parsed),
                )
            return parsed
        return None

    def _match_page(
        self,
        raw: dict[str, Any],
        by_url: dict[str, FetchedPage],
        by_domain_path: dict[str, FetchedPage],
    ) -> FetchedPage | None:
        """Find the page a raw product came from, for price verification."""
        url = str(raw.get("url", "") or "").strip()
        if not url:
            return None
        if url in by_url:
            return by_url[url]
        key = dedupe(url)
        if key in by_domain_path:
            return by_domain_path[key]
        # Fall back to a domain match.
        domain = urlparse(url).netloc.lower()
        for page in by_domain_path.values():
            if urlparse(page.url).netloc.lower() == domain:
                return page
        return None

    # -- validation --------------------------------------------------------

    def _validate(
        self,
        raw: dict[str, Any],
        page: FetchedPage | None,
        session: ShoppingSession,
    ) -> ProductCandidate | None:
        """Build a candidate, or drop it when it cannot be trusted."""
        title = str(raw.get("title", "") or "").strip()
        if not title:
            return None  # no title = unusable

        url = str(raw.get("url", "") or (page.url if page else "")).strip()
        if not url:
            return None

        price = _coerce_price(raw.get("price"))
        price_verified = price is not None and self._price_on_page(price, page)

        attributes = raw.get("attributes")
        attributes = (
            {str(k): v for k, v in attributes.items() if v is not None}
            if isinstance(attributes, dict)
            else {}
        )

        excerpt = page.text[:1500] if page and page.text else ""

        candidate = ProductCandidate(
            candidate_id=raw.get("candidate_id")
            or candidate_id_for(url, title),
            title=title,
            url=url,
            brand=str(raw.get("brand", "") or ""),
            model=str(raw.get("model", "") or ""),
            source_domain=urlparse(url).netloc.lower(),
            price=price if price_verified else None,
            currency=str(raw.get("currency", "") or session.currency or "USD"),
            availability=str(raw.get("availability", "") or "unknown"),
            rating=raw.get("rating") if isinstance(raw.get("rating"), (int, float))
            else None,
            review_count=(
                raw.get("review_count")
                if isinstance(raw.get("review_count"), int)
                else None
            ),
            attributes=attributes,
            excerpt=excerpt,
            scanned_at=_now_iso(),
            price_verified=price_verified,
        )
        return candidate

    @staticmethod
    def _price_on_page(price: float, page: FetchedPage | None) -> bool:
        """Did this exact price actually appear in the page text?

        Guards against the LLM recalling a plausible price from memory.
        """
        if page is None or not page.text:
            return False
        text = page.text
        # Accept the integer and one-decimal renderings a page would show.
        for formatted in {
            f"{price:.0f}",
            f"{price:.2f}",
            f"{price:g}",
            f"{abs(price):.0f}",
        }:
            if formatted in text:
                return True
        return False

    # -- enrichment --------------------------------------------------------

    def enrich_candidate(
        self,
        page: FetchedPage,
        candidate: ProductCandidate,
        session: ShoppingSession,
        llm_call: Callable[..., str],
    ) -> ProductCandidate:
        """Fill ``pros`` / ``cons`` / rating from the page's review content."""
        if candidate.pros and candidate.cons:
            return candidate  # already assessed
        if not page.text:
            return candidate

        prompt = enrich_product(session, candidate, page.text)
        try:
            response = llm_call(
                prompt,
                system=(
                    "Summarise real product strengths and weaknesses. "
                    "Respond with JSON only."
                ),
            )
        except Exception as exc:
            logger.debug("Enrichment LLM call failed: %s", exc)
            return candidate

        data = self._parse_json(response)
        pros = data.get("pros")
        cons = data.get("cons")
        if isinstance(pros, list):
            candidate.pros = [str(p) for p in pros if str(p).strip()][:5]
        if isinstance(cons, list):
            candidate.cons = [str(c) for c in cons if str(c).strip()][:5]
        if candidate.rating is None and isinstance(data.get("rating"), (int, float)):
            candidate.rating = float(data["rating"])
        if candidate.review_count is None and isinstance(
            data.get("review_count"), int
        ):
            candidate.review_count = int(data["review_count"])
        return candidate


def dedupe(url: str) -> str:
    """Lowercased ``netloc + path`` — the store's dedupe key."""
    from src.plugins.orchestrators.shopping.fetch import domain_of

    try:
        parsed = urlparse(url)
    except ValueError:
        return url.lower()
    return (domain_of(url) + parsed.path).lower()


def new_offer_id() -> str:
    """Fallback offer id when none is derivable."""
    return f"o_{uuid.uuid4().hex[:10]}"