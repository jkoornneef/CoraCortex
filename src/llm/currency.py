"""Currency exchange rates with caching and provider failover.

Backs the ``convert_currency`` agent tool and doubles as the public API for
plugins, orchestrators, and the web API — the same split as
:mod:`src.llm.units` (tool-facing) and :mod:`src.llm.safe_eval` (logic).

Why this exists
---------------
"What is $100 CAD in USD?" is a question the model cannot answer from
memory, and it will confidently invent a number if asked directly.  A
shopping page in USD, or a trip planner costing a hotel in local currency,
needs the real figure.  Rates are **published reference rates**, not
real-time: ECB/market rates publish at most daily, so they are cached on an
**hours** TTL and the result always reports its age.

Why a rate *table*, not one pair per call
-----------------------------------------
The interesting shape is a table: one request returns every currency, so a
``USD`` base covers the whole world.  A per-pair provider (``USDCAD=X`` and
friends) would cost one request per target currency — roughly 160× the load
for the same answer.  See ``docs/CURRENCY-WEATHER-SKILLS.md`` §13.2 for why
yfinance is therefore a *market data* source rather than a currency one.

Why the cache is a plain JSON file
----------------------------------
``data/fx_rates.json`` alongside the other app state (``search_quota.json``,
``model_profiles.json``).  It is written with :func:`atomic_write_text`, the
same helper ``MemoryStore`` uses, so a crash mid-write cannot leave a
truncated file that poisons every later run.

Failure policy
--------------
A stale rate with an honest ``age_hours`` beats an error — a trip planner
must not lose a conversion to a network blip — but fabricating a number is
never acceptable.  So a failed refresh **serves stale and says so**; it only
raises when there is no cache to fall back on.

Security
--------
Currency codes arrive from an LLM and are therefore untrusted.  They are
validated against a strict ``^[A-Z]{3}$`` shape *and* looked up in the
returned table, so a caller-supplied code can never reach the filesystem, the
URL, or an exception message that echoes arbitrary text.  The provider base
URL comes from configuration, never from a request.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

logger = logging.getLogger(__name__)


class RateError(ValueError):
    """Raised when a rate cannot be obtained or converted.

    Subclasses ``ValueError`` so callers already handling ``ConversionError``
    from :mod:`src.llm.units` keep working unchanged.
    """


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

# An ISO 4217 alphabetic code.  Strict on purpose: this string is used to
# build a cache key and appears in error messages, so it must not be able to
# carry path separators, whitespace, or newlines.
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")

# Cache file schema version.  Bump when the on-disk shape changes; entries
# carrying an unknown version are ignored and refetched rather than migrated,
# because a refetch is cheap and a migration is a second thing to get wrong.
_CACHE_VERSION = 1

# Guard against a degenerate provider response producing a nonsense result.
# Wide enough for every real rate (IDR is ~18000 per USD); narrow enough that
# a malformed table cannot masquerade as a plausible number.
MAX_MAGNITUDE = 1e9

# Longest offending value echoed back in an error message.  These messages go
# straight into the model's context, so an LLM-authored 4 KB string must not
# be reflected in full — it is both a context-bloat and a mild
# prompt-injection vector.
MAX_ECHO = 16


def _echo(value: str) -> str:
    """Return a bounded, safe rendering of *value* for error messages."""
    text = str(value)
    if len(text) <= MAX_ECHO:
        return text
    return f"{text[:MAX_ECHO]}... ({len(text)} chars)"


def _clean_currency(raw: Any, field_name: str = "currency") -> str:
    """Validate and normalise a currency code from the model.

    Raises ``RateError`` rather than returning a sentinel, so a bad code
    surfaces at the boundary instead of deep inside a division.
    """
    if raw is None:
        raise RateError(f"{field_name} is required")
    code = str(raw).strip().upper()
    if not code:
        raise RateError(
            f"{field_name} is empty — give an ISO 4217 code such as 'USD'"
        )
    if not _CURRENCY_RE.match(code):
        raise RateError(
            f"{field_name} {_echo(code)!r} is not an ISO 4217 code "
            f"(expected three letters, e.g. 'USD', 'GBP', 'CAD')"
        )
    return code


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RateTable:
    """One base currency's worth of rates.

    ``rates`` maps a target currency to *how many units of it one unit of
    ``base`` buys* — the same convention every provider uses, and the same
    one ``rate * amount`` expects.  Keeping that definition in one place is
    what stops a cross-rate being inverted somewhere.
    """

    base: str
    rates: dict[str, float]
    as_of: str
    fetched_at: str
    provider: str

    # -- lookups ---------------------------------------------------------

    def has(self, currency: str) -> bool:
        """True when *currency* can be converted from this table's base.

        The base itself always converts, at 1.0.
        """
        code = str(currency).strip().upper()
        return code == self.base or code in self.rates

    def convert(self, amount: float, to_currency: str) -> float:
        """Convert *amount* from ``base`` to *to_currency*."""
        return amount * self.rate_to(to_currency)

    def rate_to(self, to_currency: str) -> float:
        """Return the multiplier to convert one ``base`` unit into *to_currency*."""
        code = _clean_currency(to_currency, "to_currency")
        if code == self.base:
            return 1.0
        try:
            return self.rates[code]
        except KeyError:
            raise RateError(
                f"no rate for {code} from base {self.base} "
                f"(provider {self.provider} carries {len(self.rates)} currencies; "
                f"known: {', '.join(self.supported())})"
            ) from None

    def rate_between(self, src: str, dst: str) -> float:
        """Cross-rate from *src* to *dst*, pivoting through ``base``.

        ``rate_to(dst) / rate_to(src)`` — the denominator is why the
        multiplication convention has to be nailed down in one place.
        """
        source = _clean_currency(src, "from_currency")
        target = _clean_currency(dst, "to_currency")
        if source == target:
            return 1.0
        return self.rate_to(target) / self.rate_to(source)

    def supported(self) -> list[str]:
        """Return the currencies this table can convert to, sorted."""
        return sorted(set(self.rates) | {self.base})

    # -- provenance ------------------------------------------------------

    def age_hours(self) -> float:
        """Hours since we fetched this table.  0.0 if the stamp is unparseable."""
        return _age_hours(self.fetched_at)

    def is_stale(self, ttl_hours: float) -> bool:
        """True when this table is older than *ttl_hours*.

        A missing or non-positive TTL disables staleness, so a deployment can
        opt into "always refetch" by setting ``cache_ttl_hours: 0``.
        """
        if ttl_hours <= 0:
            return True
        return self.age_hours() > ttl_hours

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the cache file."""
        return {
            "base": self.base,
            "rates": self.rates,
            "as_of": self.as_of,
            "fetched_at": self.fetched_at,
            "provider": self.provider,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "RateTable":
        """Rebuild a table from a cache entry.

        Raises ``ValueError`` on anything malformed so the caller can treat
        a corrupt entry as a cache miss rather than propagating.
        """
        if not isinstance(data, dict):
            raise ValueError("rate entry is not an object")
        base = _clean_currency(data.get("base"), "base")
        raw_rates = data.get("rates")
        if not isinstance(raw_rates, dict) or not raw_rates:
            raise ValueError("rate entry has no rates")

        rates: dict[str, float] = {}
        for code, value in raw_rates.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if numeric != numeric or abs(numeric) > MAX_MAGNITUDE or numeric <= 0:
                continue
            if _CURRENCY_RE.match(str(code).strip().upper()):
                rates[str(code).strip().upper()] = numeric

        if not rates:
            raise ValueError("rate entry has no usable rates")

        return cls(
            base=base,
            # The base always converts to itself; storing it keeps callers
            # from having to special-case it on every lookup.
            rates={**rates, base: 1.0},
            as_of=str(data.get("as_of", "")),
            fetched_at=str(data.get("fetched_at", "")),
            provider=str(data.get("provider", "unknown")),
        )


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _age_hours(stamp: str) -> float:
    """Hours between *stamp* and now.

    Returns ``inf`` for an unparseable stamp, so a corrupt timestamp is
    treated as maximally stale and therefore refetched — the safe direction
    to fail in.
    """
    if not stamp:
        return float("inf")
    try:
        parsed = datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return float("inf")
    if parsed.tzinfo is None:
        # A naive stamp is ambiguous; treat it as UTC rather than guessing
        # a local zone, which would shift the age by hours.
        parsed = parsed.replace(tzinfo=timezone.utc)
    delta = datetime.now(timezone.utc) - parsed
    return max(0.0, delta.total_seconds() / 3600.0)


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------


class _RateCache:
    """JSON-file cache of rate tables, one entry per base currency.

    Reads never raise: a missing, corrupt, or unreadable file degrades to an
    empty cache, because a cache problem must not prevent a live fetch.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning("FX cache %s unreadable (%s); starting fresh",
                           self._path, exc)
            return {}
        if not isinstance(data, dict) or data.get("version") != _CACHE_VERSION:
            # Unknown/older schema: refetch rather than migrate. A refetch is
            # one HTTPS call, and a wrong-shape migration is a silent bug.
            return {}
        entries = data.get("entries")
        return entries if isinstance(entries, dict) else {}

    def get(self, base: str) -> RateTable | None:
        """Return the cached table for *base*, or ``None`` on any problem."""
        with self._lock:
            entry = self._load().get(base)
        if entry is None:
            return None
        try:
            return RateTable.from_dict(entry)
        except (ValueError, RateError) as exc:
            logger.warning("FX cache entry for %s is malformed (%s); refetching",
                           base, exc)
            return None

    def put(self, table: RateTable) -> bool:
        """Store *table*, merging into any existing entries.

        Returns ``False`` on an I/O failure; the caller carries on with the
        in-memory table regardless.
        """
        from src.helper.atomic_write import atomic_write_text

        with self._lock:
            entries = self._load()
            entries[table.base] = table.to_dict()
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(
                    self._path,
                    json.dumps(
                        {"version": _CACHE_VERSION, "entries": entries},
                        indent=2,
                    ),
                )
                return True
            except OSError as exc:
                logger.warning("Could not write FX cache %s: %s", self._path, exc)
                return False


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------


class RateProvider:
    """Base class for a currency-rate provider.

    A provider's job is narrow: fetch and return a ``RateTable``.  All the
    cache, failover, and home-currency policy lives in :class:`CurrencyService`
    so that adding a provider is a single small class.
    """

    name: str = "base"

    def fetch(self, base: str, *, timeout: int) -> RateTable:
        """Return a fresh rate table for *base*.

        Must raise on any failure — an empty or partial table is a failure,
        because a partial table would be indistinguishable from a legitimate
        narrow-coverage provider.
        """
        raise NotImplementedError


class FrankfurterProvider(RateProvider):
    """Frankfurter — ECB reference rates, ~30 currencies, no API key.

    Authoritative and weekday-updated, which suits a 12-hour TTL.  Coverage
    is the limitation: no ``AED``/``SAR``/``EGP``/``NGN``, so a request for
    one of those must fall through to the next provider.
    """

    name = "frankfurter"

    def __init__(self, base_url: str = "https://api.frankfurter.dev/v1") -> None:
        self._base_url = base_url.rstrip("/")

    def fetch(self, base: str, *, timeout: int) -> RateTable:
        import httpx

        url = f"{self._base_url}/latest"
        try:
            response = httpx.get(
                url,
                params={"base": base},
                timeout=timeout,
                headers={"User-Agent": "CoraCortex/1.0"},
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            raise RateError(f"{self.name}: request failed: {exc}") from exc
        except ValueError as exc:  # includes JSONDecodeError
            raise RateError(f"{self.name}: malformed response: {exc}") from exc

        if not isinstance(payload, dict):
            raise RateError(f"{self.name}: response was not an object")

        rates = payload.get("rates")
        if not isinstance(rates, dict) or not rates:
            raise RateError(f"{self.name}: response carried no rates")

        return RateTable(
            base=base,
            rates={str(k).upper(): float(v) for k, v in rates.items()},
            as_of=str(payload.get("date", "")),
            fetched_at=_now_iso(),
            provider=self.name,
        )


class ErApiProvider(RateProvider):
    """er-api — ~160 currencies, daily, no API key.

    The coverage fallback.  Carries the minor and frontier currencies that
    Frankfurter omits, which is what makes travel planning work.
    """

    name = "er_api"

    def __init__(self, base_url: str = "https://open.er-api.com/v6") -> None:
        self._base_url = base_url.rstrip("/")

    def fetch(self, base: str, *, timeout: int) -> RateTable:
        import httpx

        # This provider hard-codes USD as its base and returns a table of
        # everything else, so the requested base is pivoted below rather than
        # assumed.  A 400 for an unsupported base is still a clean failure.
        url = f"{self._base_url}/latest/USD"
        try:
            response = httpx.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "CoraCortex/1.0"},
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            raise RateError(f"{self.name}: request failed: {exc}") from exc
        except ValueError as exc:
            raise RateError(f"{self.name}: malformed response: {exc}") from exc

        if not isinstance(payload, dict):
            raise RateError(f"{self.name}: response was not an object")
        if payload.get("result") not in (None, "success"):
            raise RateError(
                f"{self.name}: provider returned "
                f"result={payload.get('result')!r}"
            )

        rates = payload.get("rates")
        if not isinstance(rates, dict) or not rates:
            raise RateError(f"{self.name}: response carried no rates")

        try:
            usd_rates = {str(k).upper(): float(v) for k, v in rates.items()}
        except (TypeError, ValueError) as exc:
            raise RateError(f"{self.name}: non-numeric rate: {exc}") from exc

        if base == "USD":
            return RateTable(
                base="USD",
                rates=usd_rates,
                as_of=str(payload.get("time_last_update_utc", "")),
                fetched_at=_now_iso(),
                provider=self.name,
            )

        # Re-base: 1 unit of `base` buys (1/usd_rates[base]) units of USD,
        # which in turn buys usd_rates[target] / usd_rates[base].
        if base not in usd_rates:
            raise RateError(
                f"{self.name}: does not support base {base}"
            )
        rebased = {
            code: value / usd_rates[base]
            for code, value in usd_rates.items()
        }
        return RateTable(
            base=base,
            rates=rebased,
            as_of=str(payload.get("time_last_update_utc", "")),
            fetched_at=_now_iso(),
            provider=self.name,
        )


_PROVIDER_TYPES: dict[str, type[RateProvider]] = {
    "frankfurter": FrankfurterProvider,
    "er_api": ErApiProvider,
}


def create_provider(name: str, cfg: dict) -> RateProvider:
    """Instantiate a provider by name from its config block.

    Raises ``ValueError`` for an unknown name, so a typo in ``app.yaml``
    surfaces at startup rather than silently disabling a provider.
    """
    cls = _PROVIDER_TYPES.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown currency provider: {name!r}. "
            f"Available: {', '.join(sorted(_PROVIDER_TYPES))}"
        )
    if name == "frankfurter":
        return cls(base_url=cfg.get("base_url")
                   or "https://api.frankfurter.dev/v1")
    return cls(base_url=cfg.get("base_url") or "https://open.er-api.com/v6")


# ---------------------------------------------------------------------------
# Service — the public API
# ---------------------------------------------------------------------------


class CurrencyService:
    """Cached, failover-capable currency rate access.

    This is the public surface.  A plugin or orchestrator constructs one (or
    uses the module-level helpers) and calls :meth:`convert` or
    :meth:`get_table` directly — no LLM, no tool round-trip.

    Parameters
    ----------
    config:
        A ``CurrencyConfig`` (or any object with the same attributes).
    memory:
        Optional callable returning a home currency, used when neither the
        caller nor the config names one.  Wired to ``MemoryStore.get("currency")``.
    """

    def __init__(
        self,
        config: Any,
        *,
        memory: Callable[[], str | None] | None = None,
    ) -> None:
        self._config = config
        self._cache = _RateCache(config.data_file)
        self._memory = memory
        self._providers: dict[str, RateProvider] = {}
        self._disabled: set[str] = set()
        self._lock = threading.Lock()
        self._build_providers()

    # -- construction ---------------------------------------------------

    def _build_providers(self) -> None:
        """Instantiate the configured providers in failover order.

        A provider with ``enabled: false`` is skipped, as is one that cannot
        be constructed.  Skipping rather than raising means a typo in
        ``app.yaml`` costs you that provider, not the whole skill.
        """
        providers_cfg: dict = getattr(self._config, "providers", None) or {}
        for name in getattr(self._config, "failover_order", None) or []:
            cfg = providers_cfg.get(name) or {}
            if not cfg.get("enabled", True):
                logger.info("Currency provider %s: disabled in config", name)
                self._disabled.add(name)
                continue
            try:
                self._providers[name] = create_provider(name, cfg)
                logger.info("Currency provider %s: ready", name)
            except (ValueError, KeyError) as exc:
                logger.warning("Currency provider %s: %s", name, exc)
                self._disabled.add(name)

    # -- home currency ---------------------------------------------------

    def home_currency(self) -> str:
        """Resolve the home currency: config → memory → locale.

        Raises ``RateError`` when none is available, because silently
        defaulting to USD would produce confidently wrong answers for a user
        whose home currency happens to be something else.
        """
        configured = str(getattr(self._config, "home_currency", "") or "").strip()
        if configured:
            return _clean_currency(configured, "home_currency")

        if self._memory is not None:
            try:
                from_memory = self._memory()
            except Exception as exc:  # a memory read must not break a rate
                logger.warning("Home currency lookup failed: %s", exc)
                from_memory = None
            if from_memory and str(from_memory).strip():
                return _clean_currency(str(from_memory), "home currency")

        raise RateError(
            "no home currency configured — set "
            "capabilities_plugins.currency.home_currency in "
            "config/capabilities_plugins.yaml, or memory.json['currency']"
        )

    # -- fetching --------------------------------------------------------

    def _fetch_with_failover(
        self, base: str, needed: Iterable[str]
    ) -> tuple[RateTable, list[str]]:
        """Fetch a table for *base* that can convert every currency in *needed*.

        Returns ``(table, notes)``.  ``notes`` records the providers that were
        tried, so the caller can log a coverage miss without the user
        seeing a confusing chain.

        A provider that responds successfully but **omits a requested
        currency** is treated as a failure and the next provider is tried.
        That distinction matters: Frankfurter answers ``200 OK`` with 30
        rates, and a naive success check would hand back a table that cannot
        answer a question about ``AED``.
        """
        required = {base, *(_clean_currency(c) for c in needed)}
        errors: list[str] = []
        unavailable: list[str] = []

        for name in getattr(self._config, "failover_order", None) or []:
            if name in self._disabled:
                continue
            provider = self._providers.get(name)
            if provider is None:
                continue

            try:
                table = provider.fetch(
                    base, timeout=int(getattr(self._config, "timeout", 10))
                )
            except RateError as exc:
                # A hard error disables the provider for this process: there
                # is no point retrying a dead endpoint on every call.
                self._disabled.add(name)
                errors.append(f"{name}: {exc}")
                logger.warning("Currency provider %s failed: %s", name, exc)
                continue

            missing = sorted(c for c in required if not table.has(c))
            if missing:
                # Coverage miss, not an outage — the provider is still healthy,
                # so it stays enabled for the next, narrower request.
                msg = f"{name}: no rate for {', '.join(missing)}"
                errors.append(msg)
                unavailable.append(name)
                logger.info("Currency provider %s lacks %s; trying next",
                            name, ", ".join(missing))
                continue

            return table, errors

        detail = "; ".join(errors) if errors else "no providers available"
        raise RateError(
            f"could not get a rate for {', '.join(sorted(required))} — {detail}"
        )

    # -- public API ------------------------------------------------------

    def get_table(
        self,
        base: str | None = None,
        *,
        force_refresh: bool = False,
        needed: Iterable[str] = (),
    ) -> RateTable:
        """Return a rate table for *base*, from cache when it is fresh.

        ``needed`` names currencies the caller requires.  A cached table that
        predates a provider gaining coverage is not re-fetched to satisfy
        them — the caller gets a clear error from :meth:`RateTable.rate_to`
        naming the missing code, which is more useful than silently
        refreshing a whole table for one code.
        """
        resolved = _clean_currency(base, "base") if base else self.home_currency()
        ttl = float(getattr(self._config, "cache_ttl_hours", 12))

        if not force_refresh:
            cached = self._cache.get(resolved)
            if cached is not None and not cached.is_stale(ttl):
                return cached

        table, notes = self._fetch_with_failover(resolved, needed)

        with self._lock:
            if notes:
                logger.info("FX refresh for %s after: %s", resolved, "; ".join(notes))
            self._cache.put(table)
        return table

    def convert(
        self,
        amount: float,
        to_currency: str,
        from_currency: str | None = None,
    ) -> dict[str, Any]:
        """Convert *amount* between currencies.

        Parameters
        ----------
        amount:
            Magnitude to convert.
        to_currency:
            Target ISO 4217 code.
        from_currency:
            Source ISO 4217 code.  ``None`` resolves the home currency.

        Returns a dict in the shape of ``units.convert()``'s result plus
        provenance — ``amount``, ``from``, ``to``, ``rate``, ``result``,
        ``as_of``, ``fetched_at``, ``age_hours``, ``provider``, ``cached``,
        ``stale``.

        Raises ``RateError`` for an unknown code, an unresolvable home
        currency, or a non-finite amount.
        """
        source = _clean_currency(from_currency, "from_currency") if from_currency \
            else self.home_currency()
        target = _clean_currency(to_currency, "to_currency")

        try:
            magnitude = float(amount)
        except (TypeError, ValueError):
            raise RateError(
                f"amount must be a number, got {_echo(amount)!r}"
            ) from None
        if magnitude != magnitude or magnitude in (float("inf"), float("-inf")):
            raise RateError(f"amount must be finite, got {_echo(amount)!r}")
        if abs(magnitude) > MAX_MAGNITUDE:
            raise RateError(f"amount {magnitude!r} is out of range")

        # Identical currencies need no network call and no cache read.  Worth
        # short-circuiting: the model produces these on every single-currency
        # question ("how much is 50 CAD in CAD").
        if source == target:
            return {
                "amount": magnitude,
                "from": source,
                "to": target,
                "rate": 1.0,
                "result": magnitude,
                "as_of": "",
                "fetched_at": "",
                "age_hours": 0.0,
                "provider": "(none)",
                "cached": True,
                "stale": False,
            }

        ttl = float(getattr(self._config, "cache_ttl_hours", 12))
        table = None
        cached = True

        from_cache = self._cache.get(source)
        # A cache entry is usable when it is fresh *and* can answer the
        # question.  The second half matters: a fresh but narrow table (say
        # Frankfurter's 30 currencies, cached before a request for AED) must
        # not short-circuit failover to a broader provider.
        if from_cache is not None and not from_cache.is_stale(ttl) \
                and from_cache.has(target):
            table = from_cache
        else:
            # A refresh failure is survivable when we have something to show.
            try:
                table = self.get_table(
                    source, force_refresh=True, needed=(target,)
                )
                cached = False
            except RateError:
                if from_cache is None:
                    raise
                table = from_cache
                logger.warning(
                    "FX refresh failed; serving stale rates for %s "
                    "(age %.1fh)", source, from_cache.age_hours(),
                )

        rate = table.rate_between(source, target)
        result = magnitude * rate
        if result != result or abs(result) > MAX_MAGNITUDE:
            raise RateError("conversion produced an unusable result")

        return {
            "amount": magnitude,
            "from": source,
            "to": target,
            "rate": round(rate, 6),
            "result": round(result, 2),
            "exact": result,
            "as_of": table.as_of,
            "fetched_at": table.fetched_at,
            "age_hours": round(table.age_hours(), 2),
            "provider": table.provider,
            "cached": cached,
            # A table past its TTL that we could not refresh is stale, and the
            # caller — ultimately the user — deserves to know that.
            "stale": cached and table.is_stale(ttl),
        }

    # -- introspection ---------------------------------------------------

    def available_providers(self) -> list[str]:
        """Names of providers that are currently usable."""
        return [
            n for n in (getattr(self._config, "failover_order", None) or [])
            if n in self._providers and n not in self._disabled
        ]

    def cache_path(self) -> Path:
        """Location of the on-disk rate cache."""
        return self._cache.path


# ---------------------------------------------------------------------------
# Module-level convenience API
# ---------------------------------------------------------------------------

# A lazily-built default service, so a caller that just wants a number does
# not have to wire a config object.  Built on first use so importing this
# module stays cheap and does no I/O.
_SERVICE: CurrencyService | None = None
_SERVICE_LOCK = threading.Lock()


def _default_home_currency() -> str | None:
    """Read the home currency from ``data/memory.json``, if it is set.

    Used by the module-level convenience API so ``convert_currency(100, 'GBP')``
    works out of the box, resolving to the user's home currency rather than
    demanding an explicit source.  The user (or the LLM's memory review)
    owns this key; this only ever reads it.

    Returns ``None`` when the file is missing, unreadable, or the key is
    unset — each of which lets the caller fall through to the next step.
    """
    from src.config import AppConfig

    try:
        config = AppConfig.from_file()
        path = Path(config.data_root) / "memory.json"
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # a missing memory file is normal, not an error
        logger.debug("Home currency lookup skipped: %s", exc)
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("currency")
    return str(value).strip() if value else None


def get_service(config: Any = None, **kwargs: Any) -> CurrencyService:
    """Return the shared service, building it from *config* if given."""
    global _SERVICE
    if config is None:
        with _SERVICE_LOCK:
            if _SERVICE is None:
                from src.config import AppConfig

                _SERVICE = CurrencyService(
                    AppConfig.from_file().currency,
                    # Wired by default so an omitted source currency resolves
                    # to the user's home currency from memory.json.
                    memory=kwargs.get("memory", _default_home_currency),
                )
            return _SERVICE

    with _SERVICE_LOCK:
        _SERVICE = CurrencyService(config, **kwargs)
    return _SERVICE


def convert_currency(
    amount: float,
    to_currency: str,
    from_currency: str | None = None,
    *,
    config: Any = None,
) -> dict[str, Any]:
    """Convert *amount* to *to_currency*, optionally from *from_currency*.

    The one-liner entry point for plugins and orchestrators::

        from src.llm.currency import convert_currency
        cost = convert_currency(hotel_price, "EUR", from_currency="USD")

    ``from_currency=None`` uses the home currency (see
    :meth:`CurrencyService.home_currency`).
    """
    return get_service(config).convert(amount, to_currency, from_currency)


def get_rate_table(base: str | None = None, **kwargs: Any) -> RateTable:
    """Return a cached :class:`RateTable`, for callers needing many rates."""
    return get_service(kwargs.pop("config", None)).get_table(base, **kwargs)
