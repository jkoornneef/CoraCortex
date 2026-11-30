# src/config.py (updated)

import logging
from dataclasses import dataclass, field
from enum import Enum
import os
from pathlib import Path
from typing import Any, Dict, Literal
import yaml
from src.llm.modality import ModelRoute, ProcessingTier, routing_meta

logger = logging.getLogger(__name__)


class TaskCategory(str, Enum):
    INTENT_DETECTION = "intent_detection"
    ENTITY_EXTRACTION = "entity_extraction"
    SUMMARIZATION = "summarization"
    OCR = "ocr"


@dataclass
class LLMProviderConfig:
    """Configuration for a single LLM provider.

    Each provider has a name, optional base URL, API key, default model,
    and an optional environment variable name whose value overrides the
    configured ``api_key`` at runtime.

    Built-in providers (Ollama, OpenAI, Google) ship with sensible defaults
    that only need an API key (or nothing at all for local Ollama).  Custom
    providers (OpenRouter, Xiaomi Mimo, etc.) can be added freely via
    ``app.yaml``.
    """
    base_url: str = ""
    api_key: str = ""
    default_model: str = ""
    api_key_env: str = ""  # env var name that overrides api_key at runtime

    def resolve_api_key(self) -> str:
        """Return the API key, preferring the environment variable if set."""
        if self.api_key_env:
            env_val = os.getenv(self.api_key_env)
            if env_val:
                return env_val
        return self.api_key

    def to_dict(self) -> dict[str, str]:
        """Serialise for health reporting (redacts API key)."""
        return {
            "base_url": self.base_url or "(default)",
            "default_model": self.default_model,
            "api_key_env": self.api_key_env or "(none)",
        }


@dataclass
class WikiAutoPromoteConfig:
    """Configuration for automatic wiki promotion.

    When enabled, high-confidence conclusions from grounded answers are
    automatically promoted to the wiki without requiring the user to
    click "Save Last Answer to Wiki".

    Parameters
    ----------
    enabled:
        Master switch.  When False, auto-promotion is completely off.
    min_confidence:
        Minimum confidence a proposal must have to be auto-promoted.
        Valid range: 0.0–1.0.  Higher values = more selective.
    page_types:
        If non-empty, only promote proposals whose ``page_type`` is in
        this list.  Empty list = allow all page types.
    tags:
        If non-empty, only promote proposals whose tags overlap with
        this list.  Empty list = allow all tags.
    """
    enabled: bool = False
    min_confidence: float = 0.7
    page_types: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass
class MemoryConfig:
    """Configuration for the shared structured/freeform memory store.

    ``memory.json``/``memory.md`` are a shared, code-defined store — code
    reads/writes keys directly at any time; the LLM merges in new/updated
    keys during the periodic staleness review.

    Parameters
    ----------
    enabled:
        Master switch. When False, no memory context is injected and no
        sync task runs.
    sync_interval_minutes:
        How long a conversation must be idle before it's eligible for an
        LLM memory review. Also drives the scheduled task's cron cadence.
    sync_on_shutdown:
        Run one best-effort synchronous memory review at shutdown.
        Disable to trade a small chance of losing the last few minutes of
        memory updates for a faster shutdown.
    """
    enabled: bool = True
    sync_interval_minutes: int = 5
    sync_on_shutdown: bool = True


@dataclass
class ResourceLockConfig:
    """Configuration for a resource lock (LLM, OCR, TTS, etc.).

    The resource lock serialises access to scarce single-instance
    resources.  When the user is chatting, background tasks (ingestion,
    image description, OCR) pause and resume after an idle timeout.

    This protects the LLM, OCR engines, TTS, and speech recognition
    engines from concurrent access.  The same pattern can be used for
    any resource that cannot serve two requests simultaneously.

    Parameters
    ----------
    enabled:
        Master switch.  When False, no locking occurs.
    idle_timeout:
        Seconds of user inactivity before background tasks resume.
        Default 120 (2 minutes).
    resource_name:
        Label for logging (e.g. "llm", "ocr", "tts").
    """
    enabled: bool = True
    idle_timeout: float = 120.0
    resource_name: str = "llm"


@dataclass
class PricingConfig:
    """Per-provider token prices, used to turn usage into a cost.

    Tokens are the fact; money is an opinion about them, and opinions
    change — so prices live in configuration rather than in code.  Nothing
    else about the accounting depends on this: usage is recorded either
    way, and a provider with no entry here is reported as *unpriced*
    rather than as free (see ``src.llm.usage.estimate_cost``).

    Parameters
    ----------
    currency:
        ISO code the prices are quoted in.  Informational — the store does
        not convert, so a price quoted in a different currency than the one
        reported would be misleading.
    providers:
        ``{provider: {"input_per_1m": float, "output_per_1m": float}}``.
        Prices are USD per *million* tokens, which is how providers quote
        them and keeps the numbers small and readable.
    default_unknown_is_free:
        When True, a provider with no entry is costed at 0.0 instead of
        reported as unknown.  Off by default: a $0.00 in a budget report
        reads as "this was free" and gets trusted, which is worse than
        admitting the number is missing.
    """
    currency: str = "USD"
    providers: dict[str, dict[str, float]] = None
    default_unknown_is_free: bool = False

    def price_table(self) -> dict[str, tuple[float, float]]:
        """Return ``{provider: (input_per_1m, output_per_1m)}``.

        Malformed entries are skipped rather than raising: a typo in a
        price should cost you that one provider's estimate, not the
        ability to read any estimate at all.
        """
        table: dict[str, tuple[float, float]] = {}
        for name, entry in (self.providers or {}).items():
            try:
                table[str(name).lower()] = (
                    float(entry["input_per_1m"]),
                    float(entry["output_per_1m"]),
                )
            except (KeyError, TypeError, ValueError):
                continue
        return table

@dataclass
class BackgroundSyncConfig:
    """Cadence for background local → provider sync work (app.yaml
    ``background_sync:``).

    Parameters
    ----------
    push_interval_minutes:
        How often the push router flushes ``scope='user'`` rows (todos
        and calendar events) to their providers.  Todos are routed by
        ``target_list`` to whichever provider owns that list.
    system_event_tick_seconds:
        How often due ``scope='system'`` events are checked and fired.
        The startup run is the downtime catch-up either way — missed
        events are simply still unfired.
    """
    push_interval_minutes: int = 2
    system_event_tick_seconds: int = 60

@dataclass
class LocaleConfig:
    country: str = "CA"
    province: str = "ON"
    language: str = "en"
    currency: str = "CAD"
    
    def get_locale_context(self) -> str:
        return f"{self.language}-{self.country}"

@dataclass
class WebSearchConfig:
    """Configuration for the web search skill.

    Lives in ``config/capabilities_plugins.yaml`` under
    ``capabilities_plugins.web_search`` (the SkillPlugin family).

    Supports multi-provider failover.  Providers are tried in the order
    listed in ``failover_order`` until one succeeds.  Each provider
    entry must have ``enabled`` (bool) and provider-specific fields
    (e.g. ``api_key`` for paid providers, ``backend`` for DDGS).

    Legacy fields ``engine`` / ``engines`` are kept for backward
    compatibility but ignored when ``failover_order`` is set.
    """
    enabled: bool = True
    engine: str = "duckduckgo"          # legacy: single-engine mode
    engines: dict = None                # legacy: per-engine config
    providers: dict = None              # new: per-provider config
    failover_order: list = None         # new: ordered list of provider names
    locale_aware: bool = True
    max_results: int = 5
    timeout: int = 10
    aggressive: bool = False

    def __post_init__(self):
        if self.engines is None:
            self.engines = {"duckduckgo": {}}
        if self.providers is None:
            self.providers = {}
        if self.failover_order is None:
            self.failover_order = []

    @classmethod
    def from_mapping(cls, data: Any) -> "WebSearchConfig":
        """Build from a settings mapping (dedicated file or legacy block)."""
        if not isinstance(data, dict):
            data = {}
        return cls(
            enabled=bool(data.get("enabled", True)),
            engine=str(data.get("engine", "duckduckgo")),
            engines=data.get("engines") or {"duckduckgo": {}},
            providers=data.get("providers") or {},
            failover_order=data.get("failover_order") or [],
            locale_aware=bool(data.get("locale_aware", True)),
            max_results=int(data.get("max_results", 5)),
            timeout=int(data.get("timeout", 10)),
            aggressive=bool(data.get("aggressive", False)),
        )


@dataclass
class CurrencyConfig:
    """Configuration for the currency exchange skill.

    Lives in ``config/capabilities_plugins.yaml`` under
    ``capabilities_plugins.currency``.

    Reference rates, **not** real-time.  Rates are published at most daily,
    so ``cache_ttl_hours`` is expressed in hours and never seconds — a short
    TTL would only hammer the provider for a number that has not moved.

    Providers are tried in ``failover_order`` until one can actually answer
    the question.  That second half is deliberate: a provider may respond
    ``200 OK`` with a table that omits the requested currency (Frankfurter
    carries ~30 codes, er-api ~160), and that counts as a miss rather than a
    success.  See ``docs/CURRENCY-WEATHER-SKILLS.md`` §10.

    Parameters
    ----------
    enabled:
        Master switch for the skill.
    failover_order:
        Provider names, tried in order.  An empty list disables lookups.
    cache_ttl_hours:
        Hours a cached table stays fresh.  ``0`` forces a refetch every call.
    timeout:
        Per-request timeout in seconds.
    home_currency:
        ISO 4217 code used when the caller does not name a source currency.
        Empty means: fall back to ``memory.json['currency']``, then
        ``locale.currency``.
    data_file:
        Where the rate table cache is written.
    providers:
        Per-provider settings, keyed by name (e.g. ``base_url``).
    """

    enabled: bool = True
    failover_order: list = None
    cache_ttl_hours: float = 12
    timeout: int = 10
    home_currency: str = ""
    data_file: str = "./data/fx_rates.json"
    providers: dict = None

    def __post_init__(self):
        if self.failover_order is None:
            self.failover_order = ["frankfurter", "er_api"]
        if self.providers is None:
            self.providers = {}


@dataclass
class WeatherConfig:
    """Configuration for the weather skill.

    Lives in ``config/capabilities_plugins.yaml`` under
    ``capabilities_plugins.weather``.

    Current, hourly, and daily data all arrive in a **single** Open-Meteo
    request, so one fetch refreshes every scope.  The three ``*_ttl_hours``
    settings therefore govern how the age of each scope is *reported* rather
    than when a refetch is triggered; the shortest one actually schedules the
    refetch.  See ``docs/CURRENCY-WEATHER-SKILLS.md`` §7.2.

    Parameters
    ----------
    enabled:
        Master switch for the skill.
    base_url / geocode_url:
        Open-Meteo forecast and geocoding endpoints.  Override for a
        self-hosted instance.
    temperature_unit:
        ``celsius`` or ``fahrenheit``.
    current_ttl_hours / hourly_ttl_hours / daily_ttl_hours:
        Per-scope freshness, in hours.
    forecast_days:
        Length of the daily outlook (1-16).
    timeout:
        Per-request timeout in seconds.
    home_location:
        Place used when no location is supplied.  Empty means: fall back to
        ``memory.json['user_location']``, then ``fallback_country``.
    fallback_country:
        Last resort for the home location, e.g. ``"CA"``.
    data_file:
        Where the forecast cache is written.
    """

    enabled: bool = True
    base_url: str = "https://api.open-meteo.com/v1"
    geocode_url: str = "https://geocoding-api.open-meteo.com/v1"
    temperature_unit: str = "celsius"
    current_ttl_hours: float = 1
    hourly_ttl_hours: float = 3
    daily_ttl_hours: float = 12
    forecast_days: int = 7
    timeout: int = 10
    home_location: str = ""
    fallback_country: str = ""
    data_file: str = "./data/weather_cache.json"


@dataclass
class RouteConfig:
    """Configuration for road routing (the road-trip planner's ground truth).

    Lives in ``config/capabilities_plugins.yaml`` under
    ``capabilities_plugins.routing``.

    Durations come from a **static road graph with no live traffic**, so a
    route duration is a "no traffic" figure.  That is the number every mapping
    product shows as its baseline, but it must be labelled as such rather than
    presented as a promise — the same honesty rule the LLM-generated estimates
    this replaces failed to follow.

    Parameters
    ----------
    enabled:
        Master switch for routing.
    failover_order:
        Provider names, tried in order.  An empty list disables routing.
    cache_ttl_hours:
        Hours a cached route stays fresh.  The default is deliberately long
        (**168**, one week) because road networks change rarely and a route is
        the one expensive call the planner makes — re-fetching it per trip
        would defeat the whole "fetch once, walk it" design.  ``0`` forces a
        refetch every call.
    timeout:
        Per-request timeout in seconds.
    data_file:
        Where the route cache is written.
    break_every_hours:
        Suggested interval between breaks, in hours of driving.  ``0``
        disables break suggestions entirely.

        One periodic mechanism serving **two** purposes, which is why it is a
        single knob rather than two: a break is a **safety** pause — long
        stretches of driving without stopping are a real fatigue risk — and it
        is also the natural **refuelling** cadence, so the driver can fuel up
        during the break instead of needing a separate fuel reminder.  A
        suggestion, never a constraint: a driver who wants to push through is
        free to, and the day's total is simply reported higher.
    providers:
        Per-provider settings, keyed by name.  ``osrm`` takes ``base_url`` and
        ``profile``; ``ors`` takes ``base_url`` and ``api_key``.
    """

    enabled: bool = True
    failover_order: list = None
    cache_ttl_hours: float = 168
    timeout: int = 15
    data_file: str = "./data/route_cache.json"
    break_every_hours: float = 2.5
    providers: dict = None

    def __post_init__(self):
        if self.failover_order is None:
            # OSRM first: it needs no API key and has no quota, so it is the
            # default that works with zero configuration.  ORS is the failover
            # and the source of the services OSRM lacks (isochrones, POIs).
            self.failover_order = ["osrm", "ors"]
        if self.providers is None:
            self.providers = {}


@dataclass
class GeoConfig:
    """Configuration for place resolution (addresses, businesses, towns).

    Lives in ``config/capabilities_plugins.yaml`` under
    ``capabilities_plugins.geocoding``.

    Distinct from :class:`WeatherConfig`'s ``geocode_url``: weather geocoding
    resolves **city names** for a forecast, while this resolves the specific
    places a road trip is anchored to — a Costco, a travel plaza, a hotel.
    "Orlando" is far too coarse to verify a stop against.

    Parameters
    ----------
    enabled:
        Master switch for place resolution.
    failover_order:
        Provider names, tried in order.  An empty list disables lookups.
    cache_ttl_hours:
        Hours a resolved place stays fresh.  Long by default: a road trip
        re-resolves the same names repeatedly, and the cache is what keeps a
        verification pass from re-fetching the whole plan on the return leg.
        ``0`` forces a refetch every call.
    timeout:
        Per-request timeout in seconds.
    min_interval_s:
        Minimum seconds between provider requests.  Nominatim's public
        instance asks for **one per second** with an identifying User-Agent;
        this is a usage-policy requirement, not a tuning knob, and
        :class:`~src.llm.geocoding._RateLimiter` enforces it in the provider
        path.  Raise it if you point ``base_url`` at a self-hosted instance.
    data_file:
        Where the place cache is written.
    providers:
        Per-provider settings, keyed by name.
    """

    enabled: bool = True
    failover_order: list = None
    cache_ttl_hours: float = 720
    timeout: int = 10
    min_interval_s: float = 1.0
    data_file: str = "./data/geo_cache.json"
    providers: dict = None

    def __post_init__(self):
        if self.failover_order is None:
            # Nominatim first: it is the only one of the two that resolves
            # addresses and businesses, which is what the planner needs.
            # open_meteo is the failover because the repo already depends on it
            # for weather, so it costs nothing to keep town lookups working.
            self.failover_order = ["nominatim", "open_meteo"]
        if self.providers is None:
            self.providers = {}


@dataclass
class ExitConfig:
    """Highway exits and the places at them -- the "what's at exit 27?" data.

    Lives in ``config/capabilities_plugins.yaml`` under
    ``capabilities_plugins.exits``.

    Distinct from :class:`RouteConfig`, which knows *which exits a route
    passes* but nothing about what is at them.  This points at the local copy
    of that dataset.

    Parameters
    ----------
    enabled:
        Master switch.  When false, exit lookups return nothing and the
        planner falls back to break suggestions with no places attached.
    corridors:
        Highways to **pre-warm** the local database for.  A list of plain
        strings in whatever spelling a human would type -- ``"i95"``,
        ``"I-95"``, ``"i 95"`` and ``"interstate 95"`` all work, because they
        are normalised to ``"i-95"`` before use (see
        :func:`src.llm.exits.normalise_highway`).

        This is a *seed list, not a filter*.  The corridors a trip actually
        needs are inferred from the route's own road references, so the seed
        only decides what is ready before the first drive.  Listing I-90 here
        does not prevent I-80 from being imported when you route down it.
    data_file:
        SQLite file holding the interstate corpus (OpenInterstate + cached
        pit-stop enrichment).  Written by ``scripts/import_openinterstate.py``
        and the enrichment fetcher, read-only at trip time.  Formerly the
        pit-stop crawl file (``./data/exits.db``) — deleted at cutover.
    openinterstate_home:
        Drop folder the first-run bootstrap watches for a downloaded
        OpenInterstate release (tarball or extracted ``release-*/`` dir).
        Relative paths resolve against the project root (plan §8.1 / D6).
    stale_after_days:
        Age past which the bootstrap prompts to freshen the release —
        manifest release date older than this triggers a warning and a
        one-line advisory on the next road-trip interaction (D6).
    enrich_enabled:
        Master switch for lazy pit-stop enrichment (plan §6/D4): per-exit
        venue fetches for itinerary exits only, 1 req/s, cached in
        ``data_file``. False = OpenInterstate-only corpus.
    min_interval_s:
        Minimum seconds between requests **to the source**, enforced by the
        enrichment fetcher.  The source's robots.txt documents a crawler that
        walked 1,400 URLs overnight and cost the site a Google demotion, so
        one per
        second is a floor rather than a default to tune upward.
    timeout:
        Per-request timeout in seconds, for the importer.
    max_places_per_exit:
        Cap on places stored per exit.  A dense urban exit can list 70+; the
        interesting ones are near the exit and flagged editorial.  Keeps the
        database a sensible size on a full import.
    base_url:
        Source site.  Changing this is a config change, not a code change.
    user_agent:
        Identifying User-Agent sent to the source.  Required by their usage
        expectations and the only way an operator can see who is calling.
    """

    enabled: bool = True
    corridors: list = None
    data_file: str = "./data/interstates.db"
    openinterstate_home: str = "./InterstateData"
    stale_after_days: int = 365
    enrich_enabled: bool = True
    min_interval_s: float = 1.0
    timeout: int = 20
    max_places_per_exit: int = 120
    base_url: str = "https://www.pit-stop-app.com"
    user_agent: str = (
        "CoraCortex/1.0 (road-trip planner; +https://github.com/coracortex)"
    )

    def __post_init__(self):
        if self.corridors is None:
            # Seeded with Interstates rather than every one of the 213
            # published corridors: these are the long-haul ones a road trip
            # planner is most likely to route down, and anything else is
            # inferred from the route on first use.
            self.corridors = ["i-75", "i-77", "i-81", "i-90"]

    def normalised_corridors(self) -> list:
        """The seed list in canonical form, deduplicated, invalid entries dropped.

        A typo in the config should not raise at plan time -- it should simply
        not be imported.  Anything unrecognised is logged and skipped.
        """
        from src.llm.exits import normalise_highway

        out: list = []
        for raw in self.corridors or []:
            canonical = normalise_highway(raw)
            if canonical:
                if canonical not in out:
                    out.append(canonical)
            else:
                logger.warning(
                    "Ignoring unrecognised corridor %r in exits.corridors "
                    "(expected something like i-95, US-1 or ca-1)", raw
                )
        return out


@dataclass
class MealTimes:
    """How long a meal stop takes, in minutes.

    Split by *meal* and by *venue* rather than one figure, because the number
    that matters for planning is how long the wheel is **stopped**, and a
    drive-through on the way to somewhere is a completely different commitment
    from sitting down to eat.

    A plan that assumed a 45-minute sit-down lunch at every stop would
    systematically over-promise on long days; a fast-food stop is genuinely
    20 minutes and should be allowed to occupy a short day.
    """

    breakfast_sitdown_min: float = 30.0
    breakfast_fast_min: float = 15.0
    lunch_sitdown_min: float = 45.0
    lunch_fast_min: float = 20.0
    dinner_sitdown_min: float = 60.0
    dinner_fast_min: float = 25.0


# Field name -> default, so ``from_file()`` can read the ``meals:`` block
# generically instead of repeating six ``float(...)`` lookups.  Kept next to
# the dataclass so adding a meal slot is a two-line change.
_MEAL_FIELD_DEFAULTS: tuple[tuple[str, float], ...] = (
    ("breakfast_sitdown_min", 30.0),
    ("breakfast_fast_min", 15.0),
    ("lunch_sitdown_min", 45.0),
    ("lunch_fast_min", 20.0),
    ("dinner_sitdown_min", 60.0),
    ("dinner_fast_min", 25.0),
)

_DEFAULT_EXCLUDED_MEAL_CHAINS: tuple[str, ...] = (
    "Dunkin'",
    "Starbucks",
    "Clean Juice",
)


@dataclass
class RoadTripPlannerConfig:
    """Configuration for the road trip planner skill.

    Configured in ``config/road_trip_planner.yaml``; the legacy
    ``capabilities_plugins.road_trip_planner`` block remains supported.

    Parameters
    ----------
    enabled:
        Register the skill at all.  When false the skill is not added to the
        registry, so it never appears in the tool schemas offered to the LLM
        and the vacation orchestrator's drive-to-port path finds nothing.
    max_drive_hours_per_day:
        Default wheel time when the caller does not supply one.

        This is **wheel time only** — time actually driving, EXCLUDING breaks,
        meals and any other stop.  A 9.5-hour day here means 9.5 hours on the
        road plus whatever is spent stopped, so the day ends *later* than 9.5
        hours after departure.

        ⚠️ **This is GUIDANCE, not a cap.**  It is the hours a driver is
        *comfortable* with, and it is deliberately exceeded when the user asks
        ("push it, we have nine hours left").  Two distinct ceilings bound it
        instead:

        * :attr:`drive_hours_hard_max` — the absolute limit.  Beyond it the
          day is refused with options, not silently planned.
        * :attr:`extra_driver_hours` — each additional driver raises what is
          achievable, because a second person at the wheel is a different
          fatigue calculation, not just a bigger number.

        The gap between them is not a failure state, it is a *reporting* state:
        :class:`~src.llm.day_window.EffortAssessment` names which band a day
        falls into so the plan can say "that's a long one" rather than refusing.
    drive_hours_hard_max:
        Absolute ceiling on wheel time, in hours, regardless of drivers or the
        user's request.  Past this the day is genuinely not viable.

        Kept separate from :attr:`max_drive_hours_per_day` because conflating
        "I would rather not" with "impossible" is how a planner talks someone
        into a drive they cannot safely make.
    extra_driver_hours:
        Wheel time each additional driver makes achievable, in hours.

        A second driver is not simply a bigger number — they need their own
        breaks, so the day also gains a driver-change stop.  Modelling only the
        hours would quietly plan a day nobody can actually complete.
    min_slack_hours:
        Guidance on the **least** time that must be spent stopped in a day.

        Fatigue comes from *skipping* breaks, not from taking them: "push it"
        shortens every stop to buy more wheel time, and past a point the day
        is technically shorter and completely exhausting.  This is the floor
        that stops it.

        It bounds "push it" from below — pushing may reduce slack, never below
        this.  It is guidance rather than a hard floor for the same reason
        :attr:`max_drive_hours_per_day` is: the planner names the tension
        ("that leaves under two hours stopped all day") and lets the user
        decide.
    earliest_on_road:
        Local time-of-day before which driving does not start, ``"HH:MM"``.
        Blank means unconstrained.
    latest_end_drive:
        Local time-of-day by which driving for the day is finished,
        ``"HH:MM"``.  Blank means unconstrained.

        **This is a guideline, not a hard stop.**  Finishing at 17:15 against
        a 17:00 guideline is acceptable and must not be reported as a problem:
        every figure here comes from a static road graph with no live traffic,
        so an exact-looking violation is noise, not a fault.  Overshoot up to
        :attr:`end_time_tolerance_min` is silently accepted.

        Deliberately *not* a bedtime or an arrival time — it is the moment the
        wheel stops for the day, so a long dinner afterwards does not push the
        next day's start earlier.
    end_time_tolerance_min:
        How far past :attr:`latest_end_drive` (or a user-stated finish time)
        is still acceptable, in minutes.  Beyond this the day genuinely does
        not fit and the user is told, rather than it being silently absorbed.

        Zero would be pedantic, not strict: the inputs are estimates, so a
        hard boundary at the exact minute manufactures false failures.
    drive_time_inflation_pct:
        Personal correction for how fast the driver actually goes versus the
        map's estimate.  ``150`` means "every 30 minutes the map says is
        really 45".

        This is applied when **reading** the route, never when parsing or
        caching it.  The route cache is keyed on origin/destination/profile/via
        and is shared across plans, so baking the factor into a cached route
        would poison every other plan and would double-apply on the second read
        of the same route.  Inflating at derivation time keeps the cached
        geometry and durations canonical.

        Note the interaction with :attr:`max_drive_hours_per_day`: that figure
        is real wheel time, so inflation **reduces how far you get** in a day
        rather than extending the day.
    break_duration_min:
        Minutes spent at a suggested break.  ``15`` is a comfort stop; ``5``
        is a fuel-and-coffee pause.  Used to compute how much of the day's
        window is unavailable for driving.
    meals:
        Per-meal dwell times, split by venue.  See :class:`MealTimes`.
    excluded_meal_chains:
        Food chains not treated as meal venues. A missing setting uses the
        defaults; an explicit list replaces them and an empty list disables
        these exclusions. This does not affect rest-stop choices.
    preferred_meal_chains:
        Chains the traveller likes. They are **nudged up the candidate list**,
        never forced: a bounded detour bonus (see
        :attr:`preferred_meal_bonus_s`) lets a preferred chain win a close
        contest with a nearer venue, but will not drag the car twenty minutes
        off route for a franchise. Defaults to empty — the system ships no
        taste of its own.
    preferred_meal_bonus_s:
        How many seconds a preferred chain is worth off its detour cost. 600
        is ten minutes: enough for a liked venue at the next exit to beat an
        indifferent one here, not enough to override a real detour. The same
        bonus applies to wiki-recorded likes *and* to preferred cuisines, so
        this is the single dial for "how hard should a preference push".
    excluded_cuisines:
        Cuisine classes never offered as meals (``seafood``, ``thai``, …) —
        matched against venue names and brands by the code lexicon in
        ``place_ranking.CUISINE_TOKENS``, food category only. Free-form
        words: an entry the lexicon does not know degrades to a plain name
        match rather than being ignored. Default empty.
    preferred_cuisines:
        Cuisine classes that earn the same bounded bonus as preferred
        chains (see :attr:`preferred_meal_bonus_s`). Nudge, never mandate —
        an un-preferred cuisine is never filtered. Default empty.
    default_hotel_type:
        ``budget``, ``mid-range``, or ``luxury``.
    require_llm:
        When true, refuse to plan rather than fall back to a template when the
        LLM is unavailable.  The template fallback emits zero distance, zero
        driving hours, and no hotels, so a plan is produced that looks
        structurally valid but plans nothing — for a trip, a visible
        near-empty result is easy to miss in a long summary.  Default false
        keeps the offline/demo behaviour the fallback exists for.  Note the
        flight planner's fallback is worse than this one: it invents
        airlines and prices outright.
    default_local_currency:
        ISO 4217 code used to convert hotel costs when the caller does not
        pass one.  Empty leaves costs in the home currency.
    """

    enabled: bool = True
    # -- wheel time: GUIDANCE, bounded by a hard max and raised by drivers --
    max_drive_hours_per_day: float = 8.0      # comfortable
    drive_hours_hard_max: float = 11.0       # absolute ceiling
    extra_driver_hours: float = 1.0           # per additional driver
    min_slack_hours: float = 1.5             # too FEW stops is tiring
    earliest_on_road: str = "08:00"
    latest_end_drive: str = "21:00"
    end_time_tolerance_min: float = 30.0
    drive_time_inflation_pct: float = 100.0
    break_duration_min: float = 15.0
    meals: "MealTimes" = None
    excluded_meal_chains: list[str] = field(
        default_factory=lambda: list(_DEFAULT_EXCLUDED_MEAL_CHAINS)
    )
    preferred_meal_chains: list[str] = field(default_factory=list)
    preferred_meal_bonus_s: float = 600.0
    excluded_cuisines: list[str] = field(default_factory=list)
    preferred_cuisines: list[str] = field(default_factory=list)
    default_hotel_type: str = "mid-range"
    require_llm: bool = False
    default_local_currency: str = ""

    def __post_init__(self):
        # The only collection-valued field on this dataclass; scalars carry
        # real defaults and are deliberately left alone.
        if self.meals is None:
            self.meals = MealTimes()
        if self.excluded_meal_chains is None:
            self.excluded_meal_chains = list(_DEFAULT_EXCLUDED_MEAL_CHAINS)
        else:
            self.excluded_meal_chains = [
                value.strip()
                for value in self.excluded_meal_chains
                if isinstance(value, str) and value.strip()
            ]
        # The three preference lists all default empty and clean the same
        # way; only the EXCLUSIONS list has a shipped default (above).
        for _attr in (
            "preferred_meal_chains", "excluded_cuisines", "preferred_cuisines",
        ):
            _value = getattr(self, _attr)
            if _value is None:
                setattr(self, _attr, [])
            else:
                setattr(self, _attr, [
                    v.strip() for v in _value
                    if isinstance(v, str) and v.strip()
                ])

    @classmethod
    def from_mapping(cls, data: Any) -> "RoadTripPlannerConfig":
        """Build from a settings mapping (dedicated file or legacy block)."""
        if not isinstance(data, dict):
            data = {}
        meals_data = data.get("meals") or {}
        meals = MealTimes(
            **{
                field_name: float(meals_data.get(field_name, default))
                for field_name, default in _MEAL_FIELD_DEFAULTS
            }
        ) if meals_data else MealTimes()
        if "excluded_meal_chains" not in data:
            excluded_meal_chains = list(_DEFAULT_EXCLUDED_MEAL_CHAINS)
        else:
            raw_exclusions = data.get("excluded_meal_chains")
            excluded_meal_chains = (
                [value for value in raw_exclusions if isinstance(value, str)]
                if isinstance(raw_exclusions, (list, tuple))
                else list(_DEFAULT_EXCLUDED_MEAL_CHAINS)
            )
        raw_preferred = data.get("preferred_meal_chains")
        preferred_meal_chains = (
            [value for value in raw_preferred if isinstance(value, str)]
            if isinstance(raw_preferred, (list, tuple))
            else []
        )
        raw_cuisine_excl = data.get("excluded_cuisines")
        excluded_cuisines = (
            [value for value in raw_cuisine_excl if isinstance(value, str)]
            if isinstance(raw_cuisine_excl, (list, tuple))
            else []
        )
        raw_cuisine_pref = data.get("preferred_cuisines")
        preferred_cuisines = (
            [value for value in raw_cuisine_pref if isinstance(value, str)]
            if isinstance(raw_cuisine_pref, (list, tuple))
            else []
        )
        return cls(
            enabled=bool(data.get("enabled", True)),
            max_drive_hours_per_day=float(
                data.get("max_drive_hours_per_day", 8)
            ),
            drive_hours_hard_max=float(
                data.get("drive_hours_hard_max", 11)
            ),
            extra_driver_hours=float(data.get("extra_driver_hours", 1)),
            min_slack_hours=float(data.get("min_slack_hours", 1.5)),
            earliest_on_road=str(data.get("earliest_on_road", "08:00") or ""),
            latest_end_drive=str(data.get("latest_end_drive", "21:00") or ""),
            end_time_tolerance_min=float(
                data.get("end_time_tolerance_min", 30)
            ),
            drive_time_inflation_pct=float(
                data.get("drive_time_inflation_pct", 100)
            ),
            break_duration_min=float(data.get("break_duration_min", 15)),
            meals=meals,
            excluded_meal_chains=excluded_meal_chains,
            preferred_meal_chains=preferred_meal_chains,
            preferred_meal_bonus_s=float(
                data.get("preferred_meal_bonus_s", 600)
            ),
            excluded_cuisines=excluded_cuisines,
            preferred_cuisines=preferred_cuisines,
            default_hotel_type=str(
                data.get("default_hotel_type", "mid-range")
            ),
            require_llm=bool(data.get("require_llm", False)),
            default_local_currency=str(
                data.get("default_local_currency", "") or ""
            ),
        )


@dataclass
class FlightPlannerConfig:
    """Configuration for the flight planner skill.

    Configured in ``config/capabilities_plugins.yaml`` under
    ``capabilities_plugins.flight_planner``.

    Parameters
    ----------
    enabled:
        Register the skill at all.
    require_llm:
        When true, refuse to search rather than fall back to template
        results.  The fallback invents airlines ("Major Carrier"), flight
        numbers ("XX 100"), and prices, then reports them the same way as a
        real search result - which for a booking task is actively harmful.
        Default false preserves the offline/demo behaviour.
    default_cabin_class:
        ``economy``, ``premium_economy``, ``business``, or ``first``.
    default_passengers:
        Default party size when the caller does not supply one.
    """

    enabled: bool = True
    require_llm: bool = False
    default_cabin_class: str = "economy"
    default_passengers: int = 1

    @classmethod
    def from_mapping(cls, data: Any) -> "FlightPlannerConfig":
        """Build from a settings mapping (dedicated file or legacy block)."""
        if not isinstance(data, dict):
            data = {}
        return cls(
            enabled=bool(data.get("enabled", True)),
            require_llm=bool(data.get("require_llm", False)),
            default_cabin_class=str(
                data.get("default_cabin_class", "economy")
            ),
            default_passengers=int(data.get("default_passengers", 1)),
        )


@dataclass
class TimeAwarenessConfig:
    """Give the LLM a clock it can read.

    An LLM has no clock of its own — its only sense of "now" is its
    training cutoff — so the framework supplies it.  See
    ``src/llm/time_awareness.py``.

    Attributes
    ----------
    enabled:
        Master switch.  When on, every outgoing user message is prefixed
        with a ``[now: ...]`` header carrying local **and** UTC time.
    stale_after_s:
        Silence beyond which the header warns the model that earlier
        observations may be out of date.
    timezone:
        Blank means: use ``memory.json['timezone']``, then the machine's
        own zone, then UTC.  The machine's zone is authoritative and the
        LLM never changes it — a message claiming another zone must not
        shift the header.
    """

    enabled: bool = True
    stale_after_s: int = 15 * 60
    timezone: str = ""


@dataclass
class SkillMemoryConfig:
    """Per-skill companion memory for opted-in ``SKILL.md`` documents.

    A skill that repeatedly causes the same failure cannot fix its own
    ``SKILL.md`` — that file is portable, reviewable, and may live in a
    root shared with other agent runtimes.  So instead the agent records
    what it learned about *this* skill here, and the note is injected the
    next time the skill loads.

    Storage is deliberately **not** beside ``SKILL.md``.  The skills root
    is read-only input; all learning goes to app-local ``data/``.
    """

    enabled: bool = True
    # Directory holding one <skill>.md per opted-in skill.
    root: str = "./data/skill_memory"
    # Hard cap per file.  A write that would exceed this is rejected, not
    # truncated — a half-written note is worse than none.
    max_chars: int = 4000
    # Ask the model to review skill memory during the periodic staleness
    # review.  Independent of `enabled` so memory can be read and injected
    # without ever being written.
    capture: bool = True


@dataclass
class SkillDocsConfig:
    """Configuration for progressive-disclosure skill documents.

    Roots are scanned in order and the first root wins on a duplicate name.
    Defaults to CoraCortex's own ``./skills`` directory — these are skills for
    *this* agent, not for a host tool like Copilot or Claude Code.  Add
    ``./config/skills`` here if you prefer to keep them beside the config.

    This is **not** the top-level ``skills:`` block (which configures web
    search) — it configures ``SKILL.md`` instruction documents.
    """
    enabled: bool = True
    roots: tuple[str, ...] = ("./skills",)
    # Turns a loaded skill stays active before the routing phase re-runs.
    session_ttl: int = 3
    # Skills withheld from the ROUTING catalog.  They remain discoverable
    # and loadable via ``load_skill``; exclusion only removes them from the
    # menu the routing model picks from.  Use it for skills whose body only
    # restates its tool description — the probe would spend a call to choose
    # one, and loading it would replace the synthesis grounding prompt.
    # Names matching no discovered skill are warned about at startup.
    exclude_from_routing: tuple[str, ...] = ()
    # Opt-in per-skill memory.  A skill participates only when its
    # SKILL.md frontmatter carries `memory: true`.
    memory: SkillMemoryConfig = None

    def __post_init__(self):
        if isinstance(self.roots, list):
            self.roots = tuple(self.roots)
        if not self.roots:
            self.roots = ("./skills",)
        if isinstance(self.exclude_from_routing, list):
            self.exclude_from_routing = tuple(self.exclude_from_routing)
        elif isinstance(self.exclude_from_routing, str):
            # A bare string would iterate character-by-character.
            self.exclude_from_routing = (self.exclude_from_routing,)
        self.exclude_from_routing = tuple(
            n.strip() for n in self.exclude_from_routing if str(n).strip()
        )
        if self.memory is None:
            self.memory = SkillMemoryConfig()


@dataclass
class SearchConfig:
    """Configuration for RAG vector search."""
    top_k: int = 10
    min_score: float = 0.5  # ChromaDB cosine distance threshold

@dataclass
class WebServerConfig:
    """Configuration for the HTTP web server."""
    host: str = "127.0.0.1"
    port: int = 8765
    api_key: str = ""                          # empty = no auth required
    allowed_origins: list[str] = field(
        default_factory=lambda: ["*"]
    )                                          # CORS allow-list; [] = CORS off
    max_body_bytes: int = 4 * 1024 * 1024      # 4 MB
    rate_limit: int = 30                       # requests per window
    rate_window: int = 60                      # seconds

@dataclass
class DataRetentionConfig:
    """Configuration for data retention policies."""
    conversation_days: int = 0                 # 0 = keep forever
    task_log_days: int = 90


@dataclass
class EmailConfig:
    """Configuration for a single email account.

    Role flags (symmetric with google_workspace.gmail and
    microsoft_graph.mail):
      - channel_enabled:   use this account as a communication channel
      - ingestion_enabled: use this account as a RAG ingestion source

    Same-account mode: one account with both flags set. Chat messages are
    identified by sender whitelist + subject trigger pattern; everything
    else is treated as ingestion data.
    """
    name: str = ""                          # account name (smtp_imap.email.accounts.<name>)
    channel_enabled: bool = False           # true = use as communication channel
    ingestion_enabled: bool = True          # true = use as RAG ingestion source
    cache_path: str = "./data/email_cache"     # path to cached .eml files
    mailbox: str = "INBOX"                     # mailbox to monitor
    source_type: str = "email"                 # source type label
    imap_host: str = ""                        # IMAP server host
    imap_port: int = 993                       # IMAP server port
    imap_username: str = ""                    # IMAP username
    imap_password: str = ""                    # IMAP password (use env CORA_IMAP_PASSWORD)
    imap_use_ssl: bool = True                  # use SSL for IMAP
    imap_idle_timeout: int = 1740              # IDLE timeout in seconds (29 min, IMAP max is 30)
    smtp_host: str = ""                        # SMTP server host
    smtp_port: int = 587                       # SMTP server port
    smtp_username: str = ""                    # SMTP username
    smtp_password: str = ""                    # SMTP password (use env CORA_SMTP_PASSWORD)
    smtp_use_tls: bool = True                  # use TLS for SMTP
    sync_interval: int = 300                   # seconds between email syncs
    max_message_size: int = 5242880            # 5 MB max message size
    auto_sync: bool = False                    # enable automatic email sync
    assistant_name: str = ""                   # assistant name for mark-as-read filter (e.g. "Cora")
    max_fetch_per_cycle: int = 25              # throttle: max messages per fetch cycle
    # Chat routing
    whitelist: list[str] = field(default_factory=list)  # allowed chat senders
    trigger_pattern: str = ""                  # subject must contain this (case-insensitive) to route to chat


@dataclass
class DualEmailConfig:
    """Configuration for the multi-account email architecture.

    Resolved from ``smtp_imap.email.accounts`` (named accounts with
    channel_enabled/ingestion_enabled flags) or the legacy
    ``email.account/ingest/chat`` format.

    - ``ingest``: primary ingestion account (first account with
      ingestion_enabled: true)
    - ``chat``: the channel account (channel_enabled: true). When it is
      the *same object* as ``ingest`` (single/combined account mode),
      one IDLE service handles both roles via whitelist + trigger
      routing. When it is a distinct object, chat runs on its own
      connection (dual-account mode).
    - ``extra_ingest``: additional ingestion-only accounts beyond the
      primary - each gets its own IDLE service feeding the RAG corpus.
    """
    assistant_name: str = "Cora"
    ingest: EmailConfig = field(default_factory=EmailConfig)
    chat: EmailConfig | None = None
    extra_ingest: list[EmailConfig] = field(default_factory=list)

    @property
    def is_dual_account(self) -> bool:
        """True when chat runs on a separate account (distinct config).

        Identity-based, not host-based: two mailboxes on the same IMAP
        server (e.g. two Gmail accounts) are still two accounts.
        """
        return self.chat is not None and self.chat is not self.ingest

    @property
    def ingestion_accounts(self) -> list[EmailConfig]:
        """All accounts that feed the RAG corpus (primary + extra)."""
        result: list[EmailConfig] = []
        for acct in [self.ingest, *self.extra_ingest]:
            if acct.ingestion_enabled and not any(acct is c for c in result):
                result.append(acct)
        return result

    @property
    def all_accounts(self) -> list[EmailConfig]:
        """Every distinct configured account (for cache dir creation, etc.)."""
        result: list[EmailConfig] = []
        for acct in [self.ingest, self.chat, *self.extra_ingest]:
            if acct is not None and not any(acct is c for c in result):
                result.append(acct)
        return result


@dataclass
class MicrosoftGraphConfig:
    """Microsoft Graph API integration settings."""
    enabled: bool = False
    client_id: str = ""                    # Azure AD app client ID
    token_path: str = "data/microsoft_tokens.json"
    authority: str = "consumers"            # consumers | organizations
    scopes: list[str] = None  # default: ["mail", "calendar", "tasks", "files"]
    # Outlook Mail
    mail_enabled: bool = False
    mail_channel_enabled: bool = False
    mail_ingestion_enabled: bool = False
    mail_folder: str = "inbox"
    mail_max_results: int = 25
    mail_sync_interval_minutes: int = 5
    # Outlook Calendar
    calendar_enabled: bool = False
    calendar_sync_enabled: bool = True
    calendar_sync_interval_minutes: int = 15
    calendar_id: str = "default"
    # Microsoft To-Do
    tasks_enabled: bool = False
    tasks_sync_enabled: bool = True
    tasks_sync_interval_minutes: int = 15
    tasks_list_id: str = ""               # empty = default list
    # OneDrive
    onedrive_enabled: bool = False
    onedrive_folder_path: str = "/"
    onedrive_max_file_size_mb: int = 25
    onedrive_file_extensions: list[str] = None
    onedrive_sync_interval_minutes: int = 60
    # Enrichment — None means "inherit app.yaml ingestion.images"
    onedrive_describe_images: bool | None = None
    onedrive_ocr_images: bool | None = None
    onedrive_vision_model: str | None = None

    def __post_init__(self):
        if self.scopes is None:
            self.scopes = ["mail", "calendar", "tasks", "files"]
        if self.onedrive_file_extensions is None:
            self.onedrive_file_extensions = []


@dataclass
class GoogleWorkspaceConfig:
    """Google Workspace integration settings."""
    enabled: bool = False
    credentials_path: str = "config/google_credentials.json"
    token_path: str = "data/google_tokens.json"
    scopes: list[str] = None  # default: ["gmail", "calendar", "tasks", "drive"]
    # Gmail
    gmail_enabled: bool = False
    gmail_channel_enabled: bool = False
    gmail_ingestion_enabled: bool = False
    gmail_labels: list[str] = None  # default: ["INBOX"]
    gmail_max_results: int = 25
    gmail_sync_interval_minutes: int = 5
    # Gmail push watch (Phase 2) — Pub/Sub pull, IMAP-IDLE equivalent
    gmail_push_enabled: bool = False
    gmail_push_project_id: str = ""
    gmail_push_topic: str = "cora-gmail-push"
    gmail_push_subscription: str = ""          # empty → "<topic>-sub"
    gmail_push_auth_mode: str = "oauth"        # oauth | service_account
    gmail_push_service_account_path: str = ""
    gmail_push_poll_interval: int = 10         # seconds between pulls
    # Calendar
    calendar_enabled: bool = False
    calendar_sync_enabled: bool = True
    calendar_sync_interval_minutes: int = 15
    calendar_id: str = "primary"
    # Tasks
    tasks_enabled: bool = False
    tasks_sync_enabled: bool = True
    tasks_sync_interval_minutes: int = 15
    tasks_list_id: str = "@default"
    # Drive
    drive_enabled: bool = False
    drive_folder_ids: list[str] = None
    drive_file_types: list[str] = None  # default: ["document", "spreadsheet", "presentation", "pdf"]
    drive_max_file_size_mb: int = 25
    drive_sync_interval_minutes: int = 60
    # Enrichment — None means "inherit app.yaml ingestion.images"
    drive_describe_images: bool | None = None
    drive_ocr_images: bool | None = None
    drive_vision_model: str | None = None

    def __post_init__(self):
        if self.scopes is None:
            self.scopes = ["gmail", "calendar", "tasks", "drive"]
        if self.gmail_labels is None:
            self.gmail_labels = ["INBOX"]
        if self.drive_folder_ids is None:
            self.drive_folder_ids = []
        if self.drive_file_types is None:
            self.drive_file_types = ["document", "spreadsheet", "presentation", "pdf"]


@dataclass
class TodoistConfig:
    """Todoist task sync settings."""
    enabled: bool = False
    api_token_env: str = "TODOIST_API_TOKEN"
    tasks_enabled: bool = False
    tasks_sync_enabled: bool = True
    tasks_sync_interval_minutes: int = 15
    tasks_project_id: str = ""


@dataclass
class ImageIngestConfig:
    """Global defaults for image enrichment (app.yaml: ``ingestion.images``).

    Per-scope overrides — ``microsoft_graph.onedrive`` / ``google_workspace.drive`` (``describe_images``/``ocr_images``) and the
    ``photo_album`` plugin in ``ingestion_plugins.json`` — layer on top of these;
    the most specific scope wins.

    Decides *whether* to enrich, never *which model*.  The model is the
    ``models.vision_ingest`` profile; the ``vision_provider`` / ``vision_model``
    fields that used to live here were inert on the wired path and are gone.
    """
    describe: bool = False
    ocr: bool = False
    vision_prompt: str = ""


@dataclass
class AttachmentImageConfig:
    """Image policy for email attachments (app.yaml: ``ingestion.email_attachments.images``).

    Email images fall into three very different buckets, and treating them
    all the same is what makes an RAG corpus unusable: corporate logos and
    tracking pixels (noise), screenshots and ad banners carrying *text*
    (captured cheaply by OCR), and personal photos (only meaningful with a
    vision "describe" call).  The gate separates them before spending
    anything.

    These are FLAGS, not a model choice.  An attachment photo is described by
    the same ``models.vision_ingest`` profile as a photo album or a loose
    file — same code path, same model.  The ``vision_provider`` /
    ``vision_model`` fields that used to sit here claimed to override the
    ingest model per source; they never did, because the route was hardcoded.
    If attachments ever need their own model, that is a new profile under
    ``models:``, not a model name in this block.
    """
    enabled: bool = True
    #: Skip images below this size (logos, spacers, tracking pixels).
    min_bytes: int = 10_000
    #: Skip images whose smallest dimension is under this (icons, banners).
    min_dimension: int = 120
    #: Run cheap OCR to capture text baked into images.
    ocr: bool = True
    #: Run a vision "describe" on images that look like personal photos.
    describe_photos: bool = True
    #: Minimum longest-edge for a photo to be worth a vision call.
    describe_min_dimension: int = 640


@dataclass
class AttachmentIngestConfig:
    """Email attachment ingestion (app.yaml: ``ingestion.email_attachments``).

    Attachments are extracted from the message, written to a
    content-addressed store (originals retained), and ingested as their own
    documents linked back to the parent email.
    """
    enabled: bool = True
    #: Where the retained original bytes live.
    root: str = "data/email_attachments"
    #: Skip any single attachment larger than this (0 = unlimited).
    max_mb: int = 25
    #: Extract ``Content-Disposition: inline`` parts (signature images).
    include_inline: bool = True
    #: Track revisions of the same logical document (supersedes chain).
    versioning: bool = True
    images: AttachmentImageConfig = None

    def __post_init__(self):
        if self.images is None:
            self.images = AttachmentImageConfig()


@dataclass
class PluginGlobalConfig:
    """Global default settings for a plugin type (e.g. onenote, pdf)."""
    clean_html: bool = True
    extract_path_metadata: bool = True
    ocr_enabled: bool = False
    # Extensible — add fields as new plugin types need global config.

@dataclass
class AppConfig:
    assistant_name: str = "Cora"
    kb_root: Path = Path("./kb")
    wiki_root: Path = Path("./wiki")
    data_root: Path = Path("./data")
    vector_db_path: Path = Path("./data/chroma.db")
    metadata_db_path: Path = Path("./data/metadata.db")
    conversation_db_path: Path = Path("./data/conversations.db")
    task_root: Path = Path("./tasks")
    auto_wiki_write: bool = False
    logging_level: str = "INFO"
    # Rotating file log in addition to the console (empty = console only).
    # Keeps a record of crashes/tracebacks that scroll away in the terminal.
    log_file: str = "data/cora.log"
    
    locale: LocaleConfig = None
    model_routes: dict[str, ModelRoute] = None
    web_search: WebSearchConfig = None
    # Built-in lookup skills backed by a free external API.  Configured in
    # config/capabilities_plugins.yaml alongside web_search, and NOT in
    # config/ingestion_plugins.json — that file is for document source
    # connectors, a different plugin family.
    currency: CurrencyConfig = None
    weather: WeatherConfig = None
    # Road routing — the road-trip planner's ground-truth layer.  Not an
    # agent tool and not a SkillPlugin: it is a service consumed by
    # RoadTripPlannerSkill, like currency/weather are consumed by skills.
    routing: RouteConfig = None
    # Place resolution — turns the addresses and business names a road trip is
    # written in ("El Panadero Restaurant", "12167 Apopka Vinelnd Rd") into
    # coordinates.  Separate from weather's city geocoding, which is far too
    # coarse for verifying a specific stop.
    geocoding: GeoConfig = None
    # Highway exits and the places at them -- the "what's at exit 27?" dataset.
    # Imported on demand for the corridors a route actually touches, then read
    # locally.  Separate from routing, which knows which exits a route passes
    # but nothing about what is there.
    exits: ExitConfig = None
    # Composite (multi-skill) planners.  Same capabilities_plugins file as
    # the lookup skills above: they are registered into the skill registry,
    # not the orchestrator registry.
    road_trip_planner: RoadTripPlannerConfig = None
    flight_planner: FlightPlannerConfig = None
    # Progressive-disclosure SKILL.md documents (distinct from web_search)
    skill_docs: SkillDocsConfig = None
    # Per-turn [now: ...] header so the model has a clock
    time_awareness: TimeAwarenessConfig = None
    search: SearchConfig = None
    web_server: WebServerConfig = None
    data_retention: DataRetentionConfig = None
    email: EmailConfig = None
    # 0 = ingest mail of any age; older messages are dropped at ingest
    # (app.yaml: email.maximum_age_days)
    email_max_age_days: int = 0
    dual_email: DualEmailConfig | None = None
    plugin_defaults: dict[str, PluginGlobalConfig] = None
    providers: dict[str, LLMProviderConfig] = None
    wiki_auto_promote: WikiAutoPromoteConfig = None
    memory: MemoryConfig = None
    resource_lock: ResourceLockConfig = None
    # Per-provider token prices, so recorded usage can be turned into a
    # cost.  Purely reporting: nothing about capture depends on it.
    pricing: PricingConfig = None
    background_sync: BackgroundSyncConfig = None
    image_ingest: ImageIngestConfig = None
    email_attachments: AttachmentIngestConfig = None
    google_workspace: GoogleWorkspaceConfig = None
    microsoft_graph: MicrosoftGraphConfig = None
    todoist: TodoistConfig = None
    
    def __post_init__(self):
        if self.email_attachments is None:
            self.email_attachments = AttachmentIngestConfig()
        if self.locale is None:
            self.locale = LocaleConfig()
        if self.model_routes is None:
            # Same profile vocabulary as ``from_file`` below — the two must
            # stay in sync, or a default AppConfig and a loaded one resolve
            # different models for the same profile name.
            self.model_routes = {
                "analysis": ModelRoute("ollama", "llama3.1", ProcessingTier.FAST, routing=routing_meta("analysis")),
                "synthesis": ModelRoute("ollama", "llama3.1", ProcessingTier.STANDARD, routing=routing_meta("synthesis")),
                "reasoning": ModelRoute("ollama", "llama3.1", ProcessingTier.STANDARD, routing=routing_meta("reasoning")),
                "reasoning_strong": ModelRoute("ollama", "llama3.1", ProcessingTier.COMPLEX, routing=routing_meta("reasoning_strong")),
                "vision": ModelRoute("ollama", "llama3.1", ProcessingTier.COMPLEX, routing=routing_meta("vision")),
                "vision_ingest": ModelRoute("ollama", "llama3.1", ProcessingTier.FAST, routing=routing_meta("vision_ingest")),
                "speech": ModelRoute("ollama", "llama3.1", ProcessingTier.COMPLEX, routing=routing_meta("speech")),
                "video": ModelRoute("ollama", "llama3.1", ProcessingTier.COMPLEX, routing=routing_meta("video")),
                # Personal-document extraction lane (see from_file): tools
                # off by construction here, same fast tier as analysis.
                "sensitive": ModelRoute("ollama", "llama3.1", ProcessingTier.FAST, routing=routing_meta("sensitive")),
            }
        if self.web_search is None:
            self.web_search = WebSearchConfig()
        if self.currency is None:
            self.currency = CurrencyConfig()
        if self.weather is None:
            self.weather = WeatherConfig()
        if self.routing is None:
            self.routing = RouteConfig()
        if self.geocoding is None:
            self.geocoding = GeoConfig()
        if self.road_trip_planner is None:
            self.road_trip_planner = RoadTripPlannerConfig()
        if self.flight_planner is None:
            self.flight_planner = FlightPlannerConfig()
        if self.skill_docs is None:
            self.skill_docs = SkillDocsConfig()
        if self.search is None:
            self.search = SearchConfig()
        if self.web_server is None:
            self.web_server = WebServerConfig()
        if self.data_retention is None:
            self.data_retention = DataRetentionConfig()
        if self.email is None:
            self.email = EmailConfig()
        if self.dual_email is None:
            self.dual_email = DualEmailConfig(ingest=self.email)
        if self.plugin_defaults is None:
            self.plugin_defaults = {}
        if self.providers is None:
            self.providers = _default_providers()
        if self.wiki_auto_promote is None:
            self.wiki_auto_promote = WikiAutoPromoteConfig()
        if self.memory is None:
            self.memory = MemoryConfig()
        if self.resource_lock is None:
            self.resource_lock = ResourceLockConfig()
        if self.pricing is None:
            self.pricing = PricingConfig()
        if self.background_sync is None:
            self.background_sync = BackgroundSyncConfig()
        if self.image_ingest is None:
            self.image_ingest = ImageIngestConfig()
        if self.google_workspace is None:
            self.google_workspace = GoogleWorkspaceConfig()
        if self.microsoft_graph is None:
            self.microsoft_graph = MicrosoftGraphConfig()
        if self.todoist is None:
            self.todoist = TodoistConfig()

    @property
    def ingest_email(self) -> EmailConfig:
        """Email config for the ingestion account."""
        return self.dual_email.ingest

    @property
    def chat_email(self) -> EmailConfig:
        """Email config for the chat account (falls back to ingest)."""
        return self.dual_email.chat or self.dual_email.ingest
    
    @classmethod
    def from_file(cls, config_path: str = None) -> "AppConfig":
        """Load config from YAML file.

        Searches for the config file in this order:
        1. Explicit ``config_path`` argument
        2. ``CORA_CONFIG`` environment variable
        3. ``./config/app.yaml`` (project root)
        4. ``~/.coracortex/app.yaml`` (user home)
        5. Fall back to defaults
        """
        
        resolved = _resolve_config_path(config_path)
        if resolved is None:
            print("No config file found; using defaults.")
            return cls()
        
        print(f"Loading config from: {resolved}")
        # encoding="utf-8" is explicit rather than left to the OS default:
        # on Windows the default is cp1252, so a config containing any
        # non-ASCII character (an em-dash in a comment, a currency symbol,
        # an accented name) raises UnicodeDecodeError. YAML files are UTF-8
        # by convention, so pin it and fail loudly on a genuinely bad file
        # rather than on a stray character.
        with open(resolved, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        app_data = data.get("app", {})
        storage = data.get("storage") or {}
        locale_data = data.get("locale", {})
        # `models:` with no body parses to None, so `or {}` is required here.
        models = data.get("models") or {}
        # The SkillPlugin family (code-backed capabilities: web_search,
        # currency, weather, road_trip_planner, flight_planner) lives in its
        # OWN file, config/capabilities_plugins.yaml, not under a `skills:`
        # key here.  Do not confuse it with `skill_docs:` below, which
        # configures Copilot/Claude-compatible SKILL.md prompt documents —
        # a different extension point with no code behind it.
        capabilities_data = _load_capabilities_block(resolved)
        if "skills" in data and isinstance(data.get("skills"), dict):
            # HARD CUTOVER, loud on purpose.  The `skills:` block moved to
            # config/capabilities_plugins.yaml.  A stale copy left in app.yaml
            # would otherwise be ignored silently and every SkillPlugin would
            # revert to its default with no sign of why — the worst failure
            # mode for a config rename.  Name the moved keys explicitly so the
            # user knows which settings stopped taking effect.
            logger.warning(
                "app.yaml still has a top-level `skills:` block, which was "
                "MOVED to config/%s and is being IGNORED here. Affected "
                "keys: %s. Move them to that file's "
                "`capabilities_plugins:` block, then delete `skills:` from "
                "app.yaml.",
                CAPABILITIES_FILENAME,
                ", ".join(sorted(data["skills"])) or "(empty)",
            )
        web_search_data = capabilities_data.get("web_search", {}) or {}
        currency_data = capabilities_data.get("currency", {}) or {}
        weather_data = capabilities_data.get("weather", {}) or {}
        routing_data = capabilities_data.get("routing", {}) or {}
        geocoding_data = capabilities_data.get("geocoding", {}) or {}
        exits_data = capabilities_data.get("exits", {}) or {}
        road_trip_data = capabilities_data.get("road_trip_planner", {}) or {}
        meals_data = road_trip_data.get("meals", {}) or {}
        flight_data = capabilities_data.get("flight_planner", {}) or {}
        # Skill documents are configured under their own top-level key —
        # NOT in the capabilities file, which holds code-backed plugins.
        skill_docs_data = data.get("skill_docs", {}) or {}
        # `memory:` nests inside skill_docs (indented under it in YAML).
        memory_data = skill_docs_data.get("memory", {}) or {}
        # Time awareness — its own top-level key, distinct from skill_docs.
        time_data = data.get("time_awareness", {}) or {}
        web_server_data = data.get("web_server", {})
        retention_data = data.get("data_retention", {})
        plugins_data = data.get("plugins", {})
        # Preferred: smtp_imap.email (symmetric with google_workspace:gmail
        # and microsoft_graph:mail). Falls back to legacy top-level email:,
        # then plugins.email:.
        smtp_imap_data = data.get("smtp_imap") or {}
        email_data = (
            smtp_imap_data.get("email")
            or data.get("email")
            or plugins_data.get("email")
            or {}
        )
        dual_email = _resolve_dual_email(email_data)
        assistant_name = str(app_data.get("assistant_name", "")).strip()
        if not assistant_name:
            assistant_name = str(dual_email.assistant_name or "").strip() or "Cora"
        dual_email.assistant_name = assistant_name
        for email_account in (
            [dual_email.ingest]
            + ([dual_email.chat] if dual_email.chat is not None else [])
            + dual_email.extra_ingest
        ):
            if email_account is not None:
                email_account.assistant_name = assistant_name
        # Email age gate: email.maximum_age_days (top-level email: block,
        # falling back to smtp_imap.email:). 0 = ingest mail of any age.
        email_block = data.get("email") or {}
        email_max_age_days = int(
            email_block.get(
                "maximum_age_days",
                (smtp_imap_data.get("email") or {}).get("maximum_age_days", 0),
            )
            or 0
        )
        providers_data = data.get("providers", {})
        wiki_data = data.get("wiki", {})
        wiki_promote_data = wiki_data.get("auto_promote", {}) if wiki_data else {}
        memory_data = data.get("memory", {})
        resource_lock_data = data.get("resource_lock", {})
        pricing_data = data.get("pricing", {}) or {}
        sync_data = data.get("background_sync", {}) or {}
        gws_data = data.get("google_workspace", {})
        ms_data = data.get("microsoft_graph", {})
        todoist_data = data.get("todoist", {}) or {}
        ingestion_data = data.get("ingestion", {}) or {}
        image_ingest_data = ingestion_data.get("images", {}) or {}
        attach_data = ingestion_data.get("email_attachments", {}) or {}
        attach_image_data = attach_data.get("images", {}) or {}

        def route(name: str, *legacy_names: str) -> ModelRoute:
            values = models.get(name)
            if values is None:
                for legacy_name in legacy_names:
                    values = models.get(legacy_name)
                    if values is not None:
                        break
            values = values or {}
            tier = values.get("tier", "standard")
            if tier == "simple":
                tier = ProcessingTier.FAST.value
            # Parse capability overrides
            vision_val = values.get("vision")
            if vision_val is not None:
                vision_val = bool(vision_val)
            tools_data = values.get("tools")
            tools_enabled = None
            tools_allowed: tuple[str, ...] | None = None
            tools_disallowed: tuple[str, ...] = ()
            if isinstance(tools_data, dict):
                tools_enabled = bool(tools_data.get("enabled", True))
                # Distinguish "key absent" (None -> no allow-list, every tool
                # minus the deny-list) from "key present but empty" (() -> NO
                # tools at all).  A bare truthiness check would collapse an
                # explicit ``allowed: []`` into None, silently granting every
                # tool — the exact opposite of what the user wrote.  A "*"
                # entry is kept as-is here and normalised by
                # ModelRoute.effective_tools(), so the logs still distinguish
                # an explicit wildcard from an unstated allow-list.
                # Only a real sequence becomes a list; a scalar (e.g. the
                # legacy ``allowed: true``) is ignored rather than crashing.
                allowed = tools_data.get("allowed")
                if allowed is None:
                    tools_allowed = None
                elif isinstance(allowed, (list, tuple)):
                    tools_allowed = tuple(allowed)
                else:
                    tools_allowed = None
                disallowed = tools_data.get("disallowed", [])
                if isinstance(disallowed, (list, tuple)):
                    tools_disallowed = tuple(disallowed)
                else:
                    tools_disallowed = ()
            elif tools_data is not None:
                tools_enabled = bool(tools_data)
            audio_val = values.get("audio")
            if audio_val is not None:
                audio_val = bool(audio_val)
            tts_val = values.get("tts")
            if tts_val is not None:
                tts_val = bool(tts_val)
            # Optional per-profile `routing:` block (spec §6).  Merged over
            # the code defaults; invalid values warn and fall back per key.
            routing_val = routing_meta(name, values.get("routing"))
            return ModelRoute(
                provider=values.get("provider", "ollama"),
                model=values.get("model", "llama3.1"),
                tier=ProcessingTier(tier),
                vision=vision_val,
                tools_enabled=tools_enabled,
                tools_allowed=tools_allowed,
                tools_disallowed=tools_disallowed,
                audio=audio_val,
                tts=tts_val,
                routing=routing_val,
            )
        
        # The profile vocabulary is CLOSED and defined by the ``model_routes``
        # dict passed to ``cls(...)`` below, not by the YAML.  That is
        # deliberate: an open set would let a plugin author mint a private
        # profile (``plug1``, ``plug2``) for a tier that already exists, and two
        # names for one job is worse than no second name.  The cost is that a
        # hand-added YAML block is silently dead unless it is also registered in
        # code, so an unknown key under ``models:`` is reported loudly here
        # rather than ignored.
        #
        # Legacy aliases are excluded from the check: they are alternate
        # spellings of a real profile, not profiles of their own.
        _LEGACY_ROUTE_ALIASES = {
            "intent_detection", "summarization", "entity_extraction", "ocr",
        }
        _known_profiles = {
            "analysis", "synthesis", "reasoning", "reasoning_strong",
            "vision", "vision_ingest", "speech", "video", "sensitive",
        }
        for _yaml_key in models:
            if _yaml_key in _known_profiles or _yaml_key in _LEGACY_ROUTE_ALIASES:
                continue
            logger.warning(
                "models: %r is not a known profile and will be IGNORED. "
                "The profile vocabulary is closed and defined in "
                "src/config.py (model_routes). Known profiles: %s. Register the "
                "name there before adding a block here, or this configuration "
                "will look effective while doing nothing.",
                _yaml_key, ", ".join(sorted(_known_profiles)),
            )

        return cls(
            assistant_name=assistant_name,
            kb_root=Path(storage.get("kb_root", "./kb")).resolve(),
            wiki_root=Path(storage.get("wiki_root", "./wiki")).resolve(),
            data_root=Path(storage.get("data_root", "./data")).resolve(),
            vector_db_path=Path(storage.get("vector_db_path", "./data/chroma.db")).resolve(),
            metadata_db_path=Path(storage.get("metadata_db_path", "./data/metadata.db")).resolve(),
            conversation_db_path=Path(storage.get("conversation_db_path", "./data/conversations.db")).resolve(),
            task_root=Path(storage.get("task_root", "./tasks")).resolve(),
            auto_wiki_write=_env_bool(
                "CORA_AUTO_WIKI_WRITE",
                bool(storage.get("auto_wiki_write", False)),
            ),
            logging_level=app_data.get("logging_level", "INFO"),
            log_file=app_data.get("log_file", "data/cora.log"),
            locale=LocaleConfig(
                country=locale_data.get("country", "CA"),
                province=locale_data.get("province", "ON"),
                language=locale_data.get("language", "en"),
                currency=locale_data.get("currency", "CAD")
            ),
            model_routes={
                "analysis": route("analysis", "intent_detection"),
                "synthesis": route("synthesis", "summarization", "entity_extraction"),
                # Heavy multi-step tool work: skills, tool chaining, bigger
                # context than synthesis.  ``reasoning_strong`` is the same
                # contract on a stronger model, not a separate kind of work.
                "reasoning": route("reasoning"),
                "reasoning_strong": route("reasoning_strong"),
                # Two vision profiles, split by CONTEXT rather than capability.
                # ``vision`` serves interactive chat (a question about an
                # image) and can afford a strong, slow model; ``vision_ingest``
                # serves continuous background enrichment and wants a small,
                # fast one.  Both run the identical code path — only the
                # configured model differs.
                "vision": route("vision", "ocr"),
                "vision_ingest": route("vision_ingest"),
                "speech": route("speech"),
                "video": route("video"),
                # The personal-document extraction lane (venue-opinion mining
                # from bank statements, receipts, itineraries): local-model
                # default, no tools, fast tier.  The second argument makes
                # ``analysis`` the *default source* — with no ``sensitive:``
                # block in the YAML this resolves to exactly analysis's
                # provider/model/tier/policy, and an operator can override it
                # per key without touching the others.  Keep the tool policy
                # tools-off: these prompts carry personal documents, and the
                # job never needs to execute anything.
                "sensitive": route("sensitive", "analysis"),
            },
            web_search=WebSearchConfig(
                enabled=web_search_data.get("enabled", True),
                engine=web_search_data.get("engine", "duckduckgo"),
                engines=web_search_data.get("engines", {"duckduckgo": {}}),
                providers=web_search_data.get("providers", {}),
                failover_order=web_search_data.get("failover_order", []),
                locale_aware=web_search_data.get("locale_aware", True),
                max_results=web_search_data.get("max_results", 5),
                timeout=web_search_data.get("timeout", 10),
                aggressive=web_search_data.get("aggressive", False),
            ),
            currency=CurrencyConfig(
                enabled=bool(currency_data.get("enabled", True)),
                failover_order=list(
                    currency_data.get("failover_order")
                    or ["frankfurter", "er_api"]
                ),
                cache_ttl_hours=float(
                    currency_data.get("cache_ttl_hours", 12)
                ),
                timeout=int(currency_data.get("timeout", 10)),
                home_currency=str(currency_data.get("home_currency", "") or ""),
                data_file=str(
                    currency_data.get("data_file", "./data/fx_rates.json")
                ),
                providers=currency_data.get("providers") or {},
            ),
            weather=WeatherConfig(
                enabled=bool(weather_data.get("enabled", True)),
                base_url=str(
                    weather_data.get(
                        "base_url", "https://api.open-meteo.com/v1"
                    )
                ),
                geocode_url=str(
                    weather_data.get(
                        "geocode_url",
                        "https://geocoding-api.open-meteo.com/v1",
                    )
                ),
                temperature_unit=str(
                    weather_data.get("temperature_unit", "celsius")
                ),
                current_ttl_hours=float(
                    weather_data.get("current_ttl_hours", 1)
                ),
                hourly_ttl_hours=float(
                    weather_data.get("hourly_ttl_hours", 3)
                ),
                daily_ttl_hours=float(
                    weather_data.get("daily_ttl_hours", 12)
                ),
                forecast_days=int(weather_data.get("forecast_days", 7)),
                timeout=int(weather_data.get("timeout", 10)),
                home_location=str(
                    weather_data.get("home_location", "") or ""
                ),
                fallback_country=str(
                    weather_data.get("fallback_country", "") or ""
                ),
                data_file=str(
                    weather_data.get(
                        "data_file", "./data/weather_cache.json"
                    )
                ),
            ),
            routing=RouteConfig(
                enabled=bool(routing_data.get("enabled", True)),
                failover_order=routing_data.get(
                    "failover_order"
                ) or ["osrm", "ors"],
                cache_ttl_hours=float(
                    routing_data.get("cache_ttl_hours", 168)
                ),
                timeout=int(routing_data.get("timeout", 15)),
                break_every_hours=float(
                    routing_data.get("break_every_hours", 2.5)
                ),
                data_file=str(
                    routing_data.get("data_file", "./data/route_cache.json")
                ),
                providers=routing_data.get("providers") or {},
            ),
            geocoding=GeoConfig(
                enabled=bool(geocoding_data.get("enabled", True)),
                failover_order=geocoding_data.get(
                    "failover_order"
                ) or ["nominatim", "open_meteo"],
                cache_ttl_hours=float(
                    geocoding_data.get("cache_ttl_hours", 720)
                ),
                timeout=int(geocoding_data.get("timeout", 10)),
                min_interval_s=float(
                    geocoding_data.get("min_interval_s", 1.0)
                ),
                data_file=str(
                    geocoding_data.get("data_file", "./data/geo_cache.json")
                ),
                providers=geocoding_data.get("providers") or {},
            ),
            exits=ExitConfig(
                enabled=bool(exits_data.get("enabled", True)),
                corridors=exits_data.get("corridors"),
                data_file=str(exits_data.get("data_file", "./data/interstates.db")),
                openinterstate_home=str(
                    exits_data.get("openinterstate_home", "./InterstateData")
                ),
                stale_after_days=int(
                    exits_data.get("stale_after_days", 365)
                ),
                enrich_enabled=bool(
                    exits_data.get("enrich_enabled", True)
                ),
                min_interval_s=float(exits_data.get("min_interval_s", 1.0)),
                timeout=int(exits_data.get("timeout", 20)),
                max_places_per_exit=int(
                    exits_data.get("max_places_per_exit", 120)
                ),
                base_url=str(
                    exits_data.get("base_url", "https://www.pit-stop-app.com")
                ),
                # user_agent carries a sensible identifying default, so an
                # explicitly blank config value must not erase it -- that
                # would leave us unidentified to the source site.
                user_agent=str(
                    exits_data.get("user_agent", "") or ""
                ) or ExitConfig.user_agent,
            ),
            road_trip_planner=RoadTripPlannerConfig(
                enabled=bool(road_trip_data.get("enabled", True)),
                max_drive_hours_per_day=float(
                    road_trip_data.get("max_drive_hours_per_day", 8)
                ),
                drive_hours_hard_max=float(
                    road_trip_data.get("drive_hours_hard_max", 11)
                ),
                extra_driver_hours=float(
                    road_trip_data.get("extra_driver_hours", 1)
                ),
                min_slack_hours=float(
                    road_trip_data.get("min_slack_hours", 1.5)
                ),
                earliest_on_road=str(
                    road_trip_data.get("earliest_on_road", "08:00") or ""
                ),
                latest_end_drive=str(
                    road_trip_data.get("latest_end_drive", "21:00") or ""
                ),
                end_time_tolerance_min=float(
                    road_trip_data.get("end_time_tolerance_min", 30)
                ),
                drive_time_inflation_pct=float(
                    road_trip_data.get("drive_time_inflation_pct", 100)
                ),
                break_duration_min=float(
                    road_trip_data.get("break_duration_min", 15)
                ),
                meals=MealTimes(
                    **{
                        field_name: float(meals_data.get(field_name, default))
                        for field_name, default in _MEAL_FIELD_DEFAULTS
                    }
                ) if meals_data else MealTimes(),
                default_hotel_type=str(
                    road_trip_data.get("default_hotel_type", "mid-range")
                ),
                require_llm=bool(road_trip_data.get("require_llm", False)),
                default_local_currency=str(
                    road_trip_data.get("default_local_currency", "") or ""
                ),
            ),
            flight_planner=FlightPlannerConfig(
                enabled=bool(flight_data.get("enabled", True)),
                require_llm=bool(flight_data.get("require_llm", False)),
                default_cabin_class=str(
                    flight_data.get("default_cabin_class", "economy")
                ),
                default_passengers=int(
                    flight_data.get("default_passengers", 1)
                ),
            ),
            skill_docs=SkillDocsConfig(
                enabled=bool(skill_docs_data.get("enabled", True)),
                roots=tuple(skill_docs_data.get("roots", ["./skills"])),
                session_ttl=int(skill_docs_data.get("session_ttl", 3)),
                exclude_from_routing=tuple(
                    skill_docs_data.get("exclude_from_routing", []) or []
                ),
                memory=SkillMemoryConfig(
                    enabled=bool(memory_data.get("enabled", True)),
                    root=str(memory_data.get("root", "./data/skill_memory")),
                    max_chars=int(memory_data.get("max_chars", 4000)),
                    capture=bool(memory_data.get("capture", True)),
                ),
            ),
            time_awareness=TimeAwarenessConfig(
                enabled=bool(time_data.get("enabled", True)),
                stale_after_s=int(time_data.get("stale_after_s", 15 * 60)),
                timezone=str(time_data.get("timezone", "") or ""),
            ),
            search=SearchConfig(
                top_k=data.get("search", {}).get("top_k", 10),
                min_score=data.get("search", {}).get("min_score", 0.5),
            ),
            web_server=WebServerConfig(
                host=web_server_data.get("host", "127.0.0.1"),
                port=web_server_data.get("port", 8765),
                api_key=_env_or(web_server_data, "api_key", "CORA_API_KEY", ""),
                allowed_origins=(
                    web_server_data["allowed_origins"]
                    if web_server_data.get("allowed_origins") is not None
                    else ["*"]
                ),
                max_body_bytes=web_server_data.get("max_body_bytes", 4 * 1024 * 1024),
                rate_limit=web_server_data.get("rate_limit", 30),
                rate_window=web_server_data.get("rate_window", 60),
            ),
            data_retention=DataRetentionConfig(
                conversation_days=retention_data.get("conversation_days", 0),
                task_log_days=retention_data.get("task_log_days", 90),
            ),
            email=dual_email.ingest,
            email_max_age_days=email_max_age_days,
            dual_email=dual_email,
            plugin_defaults={
                name: PluginGlobalConfig(
                    clean_html=cfg.get("clean_html", True),
                    extract_path_metadata=cfg.get("extract_path_metadata", True),
                    ocr_enabled=cfg.get("ocr_enabled", False),
                )
                for name, cfg in plugins_data.items()
            },
            providers=_parse_providers(providers_data),
            wiki_auto_promote=WikiAutoPromoteConfig(
                enabled=_env_bool(
                    "CORA_WIKI_AUTO_PROMOTE",
                    bool(wiki_promote_data.get("enabled", False)),
                ),
                min_confidence=float(wiki_promote_data.get("min_confidence", 0.7)),
                page_types=wiki_promote_data.get("page_types", []),
                tags=wiki_promote_data.get("tags", []),
            ),
            memory=MemoryConfig(
                enabled=bool(memory_data.get("enabled", True)),
                sync_interval_minutes=int(memory_data.get("sync_interval_minutes", 5)),
                sync_on_shutdown=_env_bool(
                    "CORA_MEMORY_SYNC_ON_SHUTDOWN",
                    bool(memory_data.get("sync_on_shutdown", True)),
                ),
            ),
            resource_lock=ResourceLockConfig(
                enabled=_env_bool(
                    "CORA_RESOURCE_LOCK_ENABLED",
                    bool(resource_lock_data.get("enabled", True)),
                ),
                idle_timeout=float(resource_lock_data.get("idle_timeout", 120)),
                resource_name=resource_lock_data.get("resource_name", "llm"),
            ),
            pricing=PricingConfig(
                currency=str(pricing_data.get("currency", "USD")),
                providers=dict(pricing_data.get("providers") or {}),
                default_unknown_is_free=bool(
                    pricing_data.get("default_unknown_is_free", False)
                ),
            ),
            background_sync=BackgroundSyncConfig(
                # Clamped to >= 1: APScheduler jobs are at least 1s/1min.
                push_interval_minutes=max(
                    1, int(sync_data.get("push_interval_minutes", 2))
                ),
                system_event_tick_seconds=max(
                    1, int(sync_data.get("system_event_tick_seconds", 60))
                ),
            ),
            image_ingest=ImageIngestConfig(
                describe=bool(image_ingest_data.get("describe", False)),
                ocr=bool(image_ingest_data.get("ocr", False)),
                vision_prompt=image_ingest_data.get("vision_prompt") or "",
            ),
            email_attachments=AttachmentIngestConfig(
                enabled=bool(attach_data.get("enabled", True)),
                root=attach_data.get("root") or "data/email_attachments",
                max_mb=int(attach_data.get("max_mb", 25) or 0),
                include_inline=bool(attach_data.get("include_inline", True)),
                versioning=bool(attach_data.get("versioning", True)),
                images=AttachmentImageConfig(
                    enabled=bool(attach_image_data.get("enabled", True)),
                    min_bytes=int(attach_image_data.get("min_bytes", 10_000)),
                    min_dimension=int(
                        attach_image_data.get("min_dimension", 120)
                    ),
                    ocr=bool(attach_image_data.get("ocr", True)),
                    describe_photos=bool(
                        attach_image_data.get("describe_photos", True)
                    ),
                    describe_min_dimension=int(
                        attach_image_data.get("describe_min_dimension", 640)
                    ),
                ),
            ),
            google_workspace=GoogleWorkspaceConfig(
                enabled=gws_data.get("enabled", False),
                credentials_path=gws_data.get("credentials_path", "config/google_credentials.json"),
                token_path=gws_data.get("token_path", "data/google_tokens.json"),
                scopes=gws_data.get("scopes", ["gmail", "calendar", "tasks", "drive"]),
                gmail_enabled=gws_data.get("gmail", {}).get("enabled", False),
                gmail_channel_enabled=gws_data.get("gmail", {}).get("channel_enabled", False),
                gmail_ingestion_enabled=gws_data.get("gmail", {}).get("ingestion_enabled", False),
                gmail_labels=gws_data.get("gmail", {}).get("labels", ["INBOX"]),
                gmail_max_results=gws_data.get("gmail", {}).get("max_results", 25),
                gmail_sync_interval_minutes=gws_data.get("gmail", {}).get("sync_interval_minutes", 5),
                gmail_push_enabled=(gws_data.get("gmail", {}).get("push") or {}).get("enabled", False),
                gmail_push_project_id=(gws_data.get("gmail", {}).get("push") or {}).get("project_id", ""),
                gmail_push_topic=(gws_data.get("gmail", {}).get("push") or {}).get("topic", "cora-gmail-push"),
                gmail_push_subscription=(gws_data.get("gmail", {}).get("push") or {}).get("subscription", ""),
                gmail_push_auth_mode=(gws_data.get("gmail", {}).get("push") or {}).get("auth_mode", "oauth"),
                gmail_push_service_account_path=(gws_data.get("gmail", {}).get("push") or {}).get("service_account_path", ""),
                gmail_push_poll_interval=int((gws_data.get("gmail", {}).get("push") or {}).get("poll_interval", 10)),
                calendar_enabled=gws_data.get("calendar", {}).get("enabled", False),
                calendar_sync_enabled=gws_data.get("calendar", {}).get("sync_enabled", True),
                calendar_sync_interval_minutes=gws_data.get("calendar", {}).get("sync_interval_minutes", 15),
                calendar_id=gws_data.get("calendar", {}).get("calendar_id", "primary"),
                tasks_enabled=gws_data.get("tasks", {}).get("enabled", False),
                tasks_sync_enabled=gws_data.get("tasks", {}).get("sync_enabled", True),
                tasks_sync_interval_minutes=gws_data.get("tasks", {}).get("sync_interval_minutes", 15),
                tasks_list_id=gws_data.get("tasks", {}).get("task_list_id", "@default"),
                drive_enabled=gws_data.get("drive", {}).get("enabled", False),
                drive_folder_ids=gws_data.get("drive", {}).get("folder_ids", []),
                drive_file_types=gws_data.get("drive", {}).get("file_types", ["document", "spreadsheet", "presentation", "pdf"]),
                drive_max_file_size_mb=gws_data.get("drive", {}).get("max_file_size_mb", 25),
                drive_sync_interval_minutes=gws_data.get("drive", {}).get("sync_interval_minutes", 60),
                drive_describe_images=gws_data.get("drive", {}).get("describe_images"),
                drive_ocr_images=gws_data.get("drive", {}).get("ocr_images"),
                drive_vision_model=gws_data.get("drive", {}).get("vision_model"),
            ),
            microsoft_graph=MicrosoftGraphConfig(
                enabled=ms_data.get("enabled", False),
                client_id=ms_data.get("client_id", ""),
                token_path=ms_data.get("token_path", "data/microsoft_tokens.json"),
                authority=ms_data.get("authority", "consumers"),
                scopes=ms_data.get("scopes", ["mail", "calendar", "tasks", "files"]),
                mail_enabled=ms_data.get("mail", {}).get("enabled", False),
                mail_channel_enabled=ms_data.get("mail", {}).get("channel_enabled", False),
                mail_ingestion_enabled=ms_data.get("mail", {}).get("ingestion_enabled", False),
                mail_folder=ms_data.get("mail", {}).get("folder", "inbox"),
                mail_max_results=ms_data.get("mail", {}).get("max_results", 25),
                mail_sync_interval_minutes=ms_data.get("mail", {}).get("sync_interval_minutes", 5),
                calendar_enabled=ms_data.get("calendar", {}).get("enabled", False),
                calendar_sync_enabled=ms_data.get("calendar", {}).get("sync_enabled", True),
                calendar_sync_interval_minutes=ms_data.get("calendar", {}).get("sync_interval_minutes", 15),
                calendar_id=ms_data.get("calendar", {}).get("calendar_id", "default"),
                tasks_enabled=ms_data.get("tasks", {}).get("enabled", False),
                tasks_sync_enabled=ms_data.get("tasks", {}).get("sync_enabled", True),
                tasks_sync_interval_minutes=ms_data.get("tasks", {}).get("sync_interval_minutes", 15),
                tasks_list_id=ms_data.get("tasks", {}).get("task_list_id", ""),
                onedrive_enabled=ms_data.get("onedrive", {}).get("enabled", False),
                onedrive_folder_path=ms_data.get("onedrive", {}).get("folder_path", "/"),
                onedrive_max_file_size_mb=ms_data.get("onedrive", {}).get("max_file_size_mb", 25),
                onedrive_file_extensions=ms_data.get("onedrive", {}).get("file_extensions", []),
                onedrive_sync_interval_minutes=ms_data.get("onedrive", {}).get("sync_interval_minutes", 60),
                onedrive_describe_images=ms_data.get("onedrive", {}).get("describe_images"),
                onedrive_ocr_images=ms_data.get("onedrive", {}).get("ocr_images"),
                onedrive_vision_model=ms_data.get("onedrive", {}).get("vision_model"),
            ),
            todoist=TodoistConfig(
                enabled=bool(todoist_data.get("enabled", False)),
                api_token_env=todoist_data.get("api_token_env", "TODOIST_API_TOKEN"),
                tasks_enabled=bool(todoist_data.get("tasks", {}).get("enabled", False)),
                tasks_sync_enabled=bool(
                    todoist_data.get("tasks", {}).get("sync_enabled", True)
                ),
                tasks_sync_interval_minutes=int(
                    todoist_data.get("tasks", {}).get("sync_interval_minutes", 15)
                ),
                tasks_project_id=str(
                    todoist_data.get("tasks", {}).get("project_id", "") or ""
                ),
            ),
        )

    def trip_plans_db_path(self) -> Path:
        """Absolute path to the trip-plan SQLite database.

        Resolved against ``data_root`` for the same reason — the database
        belongs beside the other state, not wherever the process happened
        to start.
        """
        return self.data_root / "trip_plans.db"


    def ensure_directories(self):
        """Create necessary directories"""
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.kb_root.mkdir(parents=True, exist_ok=True)
        self.wiki_root.mkdir(parents=True, exist_ok=True)
        self.task_root.mkdir(parents=True, exist_ok=True)
        Path("./config").mkdir(parents=True, exist_ok=True)
        # Ensure email cache directories (one per distinct account)
        if self.dual_email:
            for acct in self.dual_email.all_accounts:
                Path(acct.cache_path).mkdir(parents=True, exist_ok=True)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_config_path(explicit: str = None) -> Path | None:
    """Find the config file by searching multiple locations.

    Order:
    1. Explicit path (from argument or ``CORA_CONFIG`` env var)
    2. ``./config/app.yaml`` (project root)
    3. ``~/.coracortex/app.yaml`` (user home)
    """
    # 1. Explicit / env var
    candidate = explicit or os.getenv("CORA_CONFIG")
    if candidate:
        p = Path(candidate)
        if p.exists():
            return p
        return None  # explicit path specified but not found

    # 2. Project root
    project_root = Path("./config/app.yaml")
    if project_root.exists():
        return project_root

    # 3. User home
    home_config = Path.home() / ".coracortex" / "app.yaml"
    if home_config.exists():
        return home_config

    return None


CAPABILITIES_FILENAME = "capabilities_plugins.yaml"
"""Sibling file holding the SkillPlugin (code-backed capability) settings.

Resolved relative to the app.yaml that was actually loaded, so a
``~/.coracortex/`` install finds ``~/.coracortex/capabilities_plugins.yaml``
rather than silently reaching back into the repo.
"""


def _load_capabilities_block(app_config_path: Path | None) -> dict[str, Any]:
    """Load the ``capabilities_plugins:`` block for the SkillPlugin family.

    Degrades to an empty mapping on ANY problem — missing file, bad YAML,
    wrong shape.  A malformed capabilities file must not stop the app
    booting; every consumer has a dataclass default behind it.

    Separate from app.yaml because this family grows with the plugin set and
    has its own lifecycle: it is one entry per registered SkillPlugin, in the
    same way ``ingestion_plugins.json`` is one entry per DocumentPlugin and
    ``orchestrator_plugins.json`` one per OrchestratorPlugin.
    """
    if app_config_path is None:
        return {}

    path = Path(app_config_path).parent / CAPABILITIES_FILENAME
    if not path.exists():
        logger.info(
            "No %s beside %s — SkillPlugin settings fall back to defaults",
            CAPABILITIES_FILENAME, app_config_path,
        )
        return {}

    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeDecodeError) as exc:
        logger.warning(
            "Could not read %s (%s) — SkillPlugin settings fall back to "
            "defaults", path, exc,
        )
        return {}

    if not isinstance(loaded, dict):
        logger.warning(
            "%s is not a YAML mapping — using defaults", path
        )
        return {}

    block = loaded.get("capabilities_plugins")
    if block is None:
        # A file that exists but carries no block is treated the same as an
        # absent one rather than an error.
        return {}
    if not isinstance(block, dict):
        logger.warning(
            "%s: `capabilities_plugins` is not a mapping — using defaults",
            path,
        )
        return {}

    # Keys here are skill names; anything that is not a mapping would break
    # `.get()` on it below, so drop those with a warning instead of raising.
    clean: dict[str, Any] = {}
    for name, value in block.items():
        if isinstance(value, dict):
            clean[name] = value
        else:
            logger.warning(
                "%s: capabilities_plugins.%s is not a mapping — ignored",
                path, name,
            )
    return clean


def _env_or(data: dict, key: str, env_name: str, default: str) -> str:
    """Return ``data[key]`` if present, else ``os.getenv(env_name)``, else *default*."""
    value = data.get(key)
    if value:
        return str(value)
    env_val = os.getenv(env_name)
    return env_val if env_val is not None else default


def _get_account_config(data: dict) -> EmailConfig:
    """Build an EmailConfig from a YAML sub-section.

    Handles the named-account (``smtp_imap.email.accounts.<name>``),
    nested (``account:``, ``ingest:``, ``chat:``) and flat
    (``plugins.email:``) config formats.
    """
    return EmailConfig(
        name=str(data.get("name", "")),
        channel_enabled=bool(data.get("channel_enabled", False)),
        ingestion_enabled=bool(data.get("ingestion_enabled", True)),
        cache_path=data.get("cache_path", "./data/email_cache"),
        mailbox=data.get("mailbox", "INBOX"),
        source_type=data.get("source_type", "email"),
        imap_host=data.get("imap_host", ""),
        imap_port=int(data.get("imap_port", 993)),
        imap_username=data.get("imap_username", ""),
        imap_password=_env_or(data, "imap_password", "CORA_IMAP_PASSWORD", ""),
        imap_use_ssl=bool(data.get("imap_use_ssl", True)),
        imap_idle_timeout=int(data.get("imap_idle_timeout", 1740)),
        smtp_host=data.get("smtp_host", ""),
        smtp_port=int(data.get("smtp_port", 587)),
        smtp_username=data.get("smtp_username", ""),
        smtp_password=_env_or(data, "smtp_password", "CORA_SMTP_PASSWORD", ""),
        smtp_use_tls=bool(data.get("smtp_use_tls", True)),
        assistant_name=data.get("assistant_name", ""),
        max_fetch_per_cycle=int(data.get("max_fetch_per_cycle", 25)),
        whitelist=data.get("whitelist", []),
        trigger_pattern=data.get("trigger_pattern", ""),
    )


def _resolve_dual_email(data: dict) -> DualEmailConfig:
    """Resolve email config from YAML data.

    Supports three formats:
    1. Preferred ``smtp_imap.email:`` with named ``accounts:`` and
       per-account ``channel_enabled`` / ``ingestion_enabled`` flags
    2. Legacy top-level ``email:`` with ``account:``, ``ingest:``, ``chat:``
    3. Legacy flat ``plugins.email:`` format
    """
    if "accounts" in data:
        return _resolve_accounts_email(data)

    assistant_name = data.get("assistant_name", "Cora")

    # Nested format: email.account / email.ingest / email.chat
    base_data = data.get("account", data)  # fallback: treat flat as shared account
    ingest_data = data.get("ingest") or {}
    chat_data = data.get("chat") or None

    # Merge account + section overrides
    merged_ingest = {**base_data, **ingest_data}
    ingest_config = _get_account_config(merged_ingest)
    # Propagate assistant_name into EmailConfig (used for mark-as-read filter)
    if not ingest_config.assistant_name:
        ingest_config.assistant_name = assistant_name

    chat_config = None
    if chat_data is not None and isinstance(chat_data, dict):
        merged_chat = {**base_data, **chat_data}
        chat_config = _get_account_config(merged_chat)
        if not chat_config.assistant_name:
            chat_config.assistant_name = assistant_name

    if chat_config is None:
        # No chat section: the ingest account also serves chat
        # (whitelist + assistant_name subject trigger routing).
        ingest_config.channel_enabled = True
        ingest_config.ingestion_enabled = True
    elif (chat_config.imap_host == ingest_config.imap_host
          and chat_config.imap_username == ingest_config.imap_username):
        # Same mailbox = single-account mode: merge the chat section's
        # routing rules into the ingest config so _is_chat_message() can
        # route messages to the chat handler, and treat chat/ingest as
        # ONE account (same object -> not dual).
        if chat_config.whitelist and not ingest_config.whitelist:
            ingest_config.whitelist = chat_config.whitelist
            logger.info("Single-account mode: merged chat whitelist into ingest config (%d senders)",
                        len(chat_config.whitelist))
        if chat_config.trigger_pattern and not ingest_config.trigger_pattern:
            ingest_config.trigger_pattern = chat_config.trigger_pattern
        ingest_config.channel_enabled = True
        ingest_config.ingestion_enabled = True
        chat_config = ingest_config
    else:
        # Distinct mailboxes = dual-account mode.
        ingest_config.channel_enabled = False
        ingest_config.ingestion_enabled = True
        chat_config.channel_enabled = True
        chat_config.ingestion_enabled = False

    return DualEmailConfig(
        assistant_name=assistant_name,
        ingest=ingest_config,
        chat=chat_config,
    )


def _resolve_accounts_email(data: dict) -> DualEmailConfig:
    """Resolve ``smtp_imap.email`` named-account format.

    YAML shape (flags per account, symmetric with google_workspace:gmail
    and microsoft_graph:mail)::

        smtp_imap:
          email:
            assistant_name: "Cora"
            whitelist: ["me@example.com"]   # chat senders (service-level)
            accounts:
              primary:
                channel_enabled: true       # communication channel
                ingestion_enabled: true     # RAG ingestion source
                imap_host: "..."
              archive:
                channel_enabled: false
                ingestion_enabled: true
                imap_host: "..."

    Rules:
    - At most ONE account may set ``channel_enabled: true`` (validated).
    - ``ingestion_enabled`` may be set on any number of accounts; each
      gets its own IDLE service feeding the shared RAG corpus.
    - Service-level ``whitelist`` / ``trigger_pattern`` apply to the
      channel account (the one that routes chat); if no channel account
      exists they fall back to the primary ingest account.
    """
    assistant_name = data.get("assistant_name", "Cora")
    service_whitelist = data.get("whitelist") or []
    service_trigger = str(data.get("trigger_pattern") or "")

    accounts: list[EmailConfig] = []
    for acc_name, acc_data in (data.get("accounts") or {}).items():
        if not isinstance(acc_data, dict):
            continue
        acc = _get_account_config(acc_data)
        acc.name = str(acc_name)
        acc.channel_enabled = bool(acc_data.get("channel_enabled", False))
        acc.ingestion_enabled = bool(acc_data.get("ingestion_enabled", True))
        if not acc.assistant_name:
            acc.assistant_name = assistant_name
        accounts.append(acc)

    if not accounts:
        logger.warning("smtp_imap.email: no accounts configured")
        return DualEmailConfig(assistant_name=assistant_name)

    channel_accts = [a for a in accounts if a.channel_enabled]
    if len(channel_accts) > 1:
        raise ValueError(
            "smtp_imap.email: only one account may set channel_enabled: true "
            f"(found: {', '.join(a.name for a in channel_accts)})"
        )
    channel = channel_accts[0] if channel_accts else None
    ingest_accts = [a for a in accounts if a.ingestion_enabled]

    if ingest_accts:
        primary = ingest_accts[0]
    elif channel is not None:
        # Channel-only config: reuse the channel account as the primary
        # view (its idle runs chat_only since ingestion is disabled).
        primary = channel
    else:
        primary = EmailConfig()
        logger.warning(
            "smtp_imap.email: no account has channel_enabled or ingestion_enabled"
        )

    # Chat routing lives on the channel account (or the primary fallback).
    routing_target = channel if channel is not None else primary
    if service_whitelist and not routing_target.whitelist:
        routing_target.whitelist = list(service_whitelist)
    if service_trigger and not routing_target.trigger_pattern:
        routing_target.trigger_pattern = service_trigger

    extra_ingest = [
        a for a in ingest_accts
        if a is not primary and a is not channel
    ]

    return DualEmailConfig(
        assistant_name=assistant_name,
        ingest=primary,
        chat=channel if channel is not None else None,
        extra_ingest=extra_ingest,
    )


# ---------------------------------------------------------------------------
# LLM provider helpers
# ---------------------------------------------------------------------------

def _default_providers() -> dict[str, LLMProviderConfig]:
    """Built-in provider defaults.

    These ship with the project so that a clean checkout works out of the
    box with a local Ollama server.  Users can override any field in
    ``app.yaml`` under the ``providers:`` section, or add entirely new
    providers (OpenRouter, Xiaomi Mimo, etc.).
    """
    return {
        "ollama": LLMProviderConfig(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            default_model="llama3.1",
            api_key_env="OLLAMA_API_KEY",
        ),
        "openai": LLMProviderConfig(
            base_url="",
            api_key="",
            default_model="gpt-4o",
            api_key_env="OPENAI_API_KEY",
        ),
        "google": LLMProviderConfig(
            base_url="",
            api_key="",
            default_model="gemini-2.0-flash",
            api_key_env="GOOGLE_API_KEY",
        ),
    }


def _parse_providers(data: dict) -> dict[str, LLMProviderConfig]:
    """Parse the ``providers:`` section of ``app.yaml``.

    Starts from built-in defaults and merges/overrides with user-supplied
    values.  Users can:

    - Override any field of a built-in provider.
    - Add a new provider by adding a new key.
    - Remove a built-in provider by setting ``enabled: false``.

    Example YAML::

        providers:
          ollama:
            base_url: "http://my-server:11434/v1"
            default_model: "mixtral"
          openrouter:
            base_url: "https://openrouter.ai/api/v1"
            api_key: ""
            api_key_env: "OPENROUTER_API_KEY"
            default_model: "mistralai/mixtral-8x7b-instruct"
    """
    providers = _default_providers()

    for name, cfg in data.items():
        if not isinstance(cfg, dict):
            continue

        # Allow disabling a built-in provider
        if cfg.get("enabled") is False:
            providers.pop(name, None)
            continue

        if name in providers:
            # Merge: only override fields that are explicitly set
            existing = providers[name]
            providers[name] = LLMProviderConfig(
                base_url=cfg.get("base_url", existing.base_url),
                api_key=cfg.get("api_key", existing.api_key),
                default_model=cfg.get("default_model", existing.default_model),
                api_key_env=cfg.get("api_key_env", existing.api_key_env),
            )
        else:
            # New custom provider
            providers[name] = LLMProviderConfig(
                base_url=cfg.get("base_url", ""),
                api_key=cfg.get("api_key", ""),
                default_model=cfg.get("default_model", ""),
                api_key_env=cfg.get("api_key_env", ""),
            )

    return providers

        