# Design: Currency Exchange & Weather Skills

Two new built-in skills — **currency exchange** and **weather** — built to the
same pattern as `calculator` and `convert_units`, each backed by a free
no-key web API, cached to `data/` on an hours-granularity TTL, and exposing a
**plain public API** that plugins and orchestrators can call without an LLM.

**Status:** design settled, implementation pending.

## Contents

1. [What a "built-in skill" means here](#1-what-a-built-in-skill-means-here)
2. [The pattern being copied](#2-the-pattern-being-copied)
3. [Design decisions](#3-design-decisions)
4. [Architecture](#4-architecture)
5. [Configuration (capabilities_plugins.yaml)](#5-configuration-capabilities_pluginsyaml)
6. [Module APIs](#6-module-apis)
7. [Caching design](#7-caching-design)
8. [Tool definitions](#8-tool-definitions)
9. [Skill documents](#9-skill-documents)
10. [Provider failover](#10-provider-failover)
11. [Edge cases and failure policy](#11-edge-cases-and-failure-policy)
12. [Non-LLM consumers](#12-non-llm-consumers)
13. [Deliberately out of scope](#13-deliberately-out-of-scope)
14. [Implementation order](#14-implementation-order)
15. [Test plan](#15-test-plan)

---

## 1. What a "built-in skill" means here

A built-in skill in CoraCortex is **not one thing**. It is three cooperating
pieces, and a feature is incomplete without all three:

| Piece | Lives in | Role |
|---|---|---|
| **Instruction document** | `skills/<name>/SKILL.md` | Frontmatter `name` + `description`. The routing phase sees *only* this. The body tells the model when and how to call the tool. |
| **Tool registration** | `src/llm/agent_tools.py` → `_TOOL_DEFS` | An `AgentTool` = JSON Schema + handler. Picked up by `resolve_agent_tools()` when named. |
| **Backing module** | `src/llm/currency.py`, `src/llm/weather.py` | Plain functions and error classes. No LLM, no tool plumbing. **This is the API that the rest of the code calls.** |

That third column is the one that is easy to forget and that the user asked
for explicitly: *"Both skills should also expose api to the rest of the code.
This will allow an LLM to request the data, or a plugin or orchestrator to
also use that data without invoking a llm."*

### Two different "skill" concepts coexist

`app.yaml` has a block whose name used to collide with the SKILL.md system,
and it is worth being precise about which is which:

| Block | Configures | Used by |
|---|---|---|
| `capabilities_plugins:` | `WebSearchConfig` — a `SkillPlugin` registered in `SkillRegistry`, invoked via `execute()` | `web_search` |
| `skill_docs:` | `SKILL.md` progressive-disclosure documents | `calculator`, `format-response` |

These two were never the same thing, and the collision was made worse by
putting both under names a newcomer would read the same way round. Since
2026-10-02 the code-backed family has its own file,
`config/capabilities_plugins.yaml`, so the remaining `skill_docs:` block in
`app.yaml` can never be mistaken for it.

This work follows the **calculator / units** pattern, so it lands with
`web_search` in the capability family (`capabilities_plugins.currency` and
`capabilities_plugins.weather`). The user's own reasoning for this is the
better argument:

> *"Isn't this similar concept to web_search? We're essentially doing the
> websearch for currency or weather. 'what color are cardinal birds', 'what is
> the weather in New York tomorrow', 'what is $100 CAD in USD'?"*

Correct — these are all the same shape of question: **a fact the model cannot
know and must look up.** That class is what the capability-plugins file means
in this codebase.

A consequence to note once: `capabilities_plugins:` will now hold one
`SkillPlugin` (`web_search`) and two `AgentTool`-backed skills. Mild impurity, but the naming
consistency is worth more than the purity, and the `AgentTool` pattern is the
correct fit — these are deterministic lookups the model must never answer from
memory, exactly like `calculate`.

> **Possible later extension.** `SkillPlugin` also offers `get_context()`,
> which supplies read-only `Evidence` to the `ActionClassifier`. If weather or
> rates should ever be *injected as evidence* on a trip-planning question
> rather than pulled by a tool call, a thin `SkillPlugin` wrapper can be added
> later. The modules below are designed so that wrapper needs no changes.

---

## 2. The pattern being copied

`calculator` and `convert_units` are the reference implementations. Traced
end to end:

```mermaid
flowchart LR
    A["skills/calculator/SKILL.md<br/>instructions"] -->|tells the model| B["resolve_agent_tools()<br/>schema + handler"]
    B --> C["_handle_calculate()"]
    C --> D["src/llm/safe_eval.py<br/>evaluate_expression()"]
    D -.->|public API, no LLM| E["plugins / orchestrators"]
```

The analogues for this work:

| Calculator | Currency | Weather |
|---|---|---|
| `evaluate_expression()` | `convert_currency()` | `get_forecast()` |
| `ConversionError` | `RateError` | `WeatherError` |
| `calculate` tool | `convert_currency` tool | `get_weather` tool |
| pure function, no deps | remote fetch + cache | remote fetch + cache |
| — | failover chain | single provider |

### Three wiring gotchas

These are the things that will silently break the feature if missed. All three
are verified against the current codebase.

1. **The `synthesis` route uses a strict allow-list.**

   ```yaml
   # config/app.yaml
   models:
     synthesis:
       tools:
         allowed: ["calculate", "convert_units", "load_skill"]
   ```

   New tool names **must** be added here or the model never sees them. The
   `analysis` and `tools` routes use `allowed: ["*"]` and need no change.

2. **`tests/test_tool_policy_config.py` validates those names against
   `_REGISTRY`.** Adding a name to `allowed:` before the `AgentTool` exists
   fails the test. **Register the tool first, then edit `app.yaml`.**

3. **`SKILL.md` frontmatter is not real YAML.** `_parse_frontmatter` is a flat
   `key: value` split. Consequences: the description must be a **single
   line**, and a colon inside it will be mangled. The frontmatter `name`
   must equal the directory name or `_load_skill_doc` raises.

---

## 3. Design decisions

| # | Decision | Rationale |
|---|---|---|
| 1 | **Config lives in `config/capabilities_plugins.yaml`, not `config/ingestion_plugins.json`** | `ingestion_plugins.json` is for **document source connectors** (`PluginRegistry.BUILT_IN_PLUGINS`) — a different extension point. The code-backed capability family has its own file, one entry per `SkillPlugin`, matching the layout of the other plugin families. (Moved out of `app.yaml`'s `skills:` block on 2026-10-02, once that block passed 100 lines; `app.yaml` also configures `skill_docs`, which is SKILL.md documents — a different thing entirely.) |
| 2 | **One `AgentTool` per skill** | `convert_currency` and `get_weather` are unrelated queries. Separate tools stay clear for the model and fail independently. |
| 3 | **Weather: option B** — one fetch, three sub-records, per-scope ages | See §7.2. |
| 4 | **Currency failover now: `frankfurter → er_api`** | Frankfurter is ECB-sourced: ~30 currencies, weekday-only. er-api has 160 including the travel-planning set. |
| 5 | **Failover triggers on a *missing currency*, not only on error** | See §10 — this is the single most important correctness detail. |
| 6 | **These modules never write `memory.json`** | See §11.3 — protects against a real data-corruption bug. |
| 7 | **TTL in hours, never seconds** | The user is explicit: *"I don't want users configuring a stale cache every minute or 30 seconds (banging at the API)."* |
| 8 | **Stale data is served when a refresh fails** | A trip planner must not lose a conversion to a network blip. |
| 9 | **Every result carries `cached` / `stale` / `fetched_at` / `age_hours`** | Lets the LLM say "using rates from this morning" instead of implying live data. |
| 10 | **No `memory: true` on either `SKILL.md`** | Both are stateless, like `calculator`. The `_TRUTHY` gate would otherwise opt them into reflection cost for no benefit. |

---

## 4. Architecture

```mermaid
flowchart TD
    subgraph llm["LLM path"]
        S1["skills/currency/SKILL.md"]
        S2["skills/weather/SKILL.md"]
        R["resolve_agent_tools()<br/>models.synthesis.tools.allowed"]
        T1["AgentTool: convert_currency"]
        T2["AgentTool: get_weather"]
        H1["_handle_convert_currency()"]
        H2["_handle_get_weather()"]
    end

    subgraph mods["Backing modules — public API, no LLM"]
        M1["src/llm/currency.py<br/>convert_currency()<br/>get_rate_table()"]
        M2["src/llm/weather.py<br/>get_forecast()"]
    end

    subgraph ext["External, free, no API key"]
        P1["Frankfurter<br/>30 currencies"]
        P2["er-api<br/>160 currencies"]
        P3["Open-Meteo<br/>forecast + geocoding"]
    end

    subgraph disk["Disk cache in data/"]
        C1[("fx_rates.json")]
        C2[("weather_cache.json")]
    end

    subgraph mem["Shared memory — READ ONLY"]
        MJ[("memory.json<br/>currency, user_location")]
    end

    subgraph consumers["Non-LLM consumers"]
        O["road_trip_planner<br/>flight_planner (future)"]
        API["Web API / other code"]
    end

    S1 --> R
    S2 --> R
    R --> T1
    R --> T2
    T1 --> H1 --> M1
    T2 --> H2 --> M2
    M1 --> C1
    M2 --> C2
    M1 -->|failover| P1
    M1 -->|failover| P2
    M2 --> P3
    M1 -.->|read only| MJ
    M2 -.->|read only| MJ
    O -.->|direct call| M1
    O -.->|direct call| M2
    API -.->|direct call| M1
    API -.->|direct call| M2
```

### 4.1 The data path, step by step

```mermaid
sequenceDiagram
    participant C as Caller<br/>(LLM, plugin, orchestrator)
    participant M as currency.py / weather.py
    participant D as data/*.json
    participant A as Free API

    C->>M: convert_currency(250, "GBP")
    M->>D: read cache
    alt cache fresh (age < ttl)
        D-->>M: rate table
        Note over M: served from cache<br/>cached=true, age_hours=0.4
    else cache stale or missing
        M->>A: HTTPS GET
        alt success AND requested currency present
            A-->>M: rate table
            M->>D: atomic_write_text
            Note over M: cached=false
        else request failed
            alt cache exists
                Note over M: serve STALE<br/>stale=true, age_hours=14.2
            else no cache
                M-->>C: RateError
            end
        else success BUT currency missing
            Note over M: coverage miss →<br/>fail over to next provider
        end
    end
    M-->>C: result + provenance
```

---

## 5. Configuration (config/capabilities_plugins.yaml)

```yaml
capabilities_plugins:
  web_search:
    # ... unchanged ...

  # ── Currency exchange ────────────────────────────────────────────
  # Reference rates, not real-time. ECB/market rates are published at
  # most daily, so the TTL is in HOURS and never seconds — a short TTL
  # would only hammer the provider for a number that has not moved.
  currency:
    enabled: true
    failover_order: [frankfurter, er_api]
    cache_ttl_hours: 12          # HOURS, not seconds
    timeout: 10
    home_currency: ""            # blank = memory.json["currency"], then locale.currency
    data_file: "./data/fx_rates.json"
    providers:
      frankfurter:
        enabled: true
        base_url: "https://api.frankfurter.dev/v1"
      er_api:
        enabled: true
        base_url: "https://open.er-api.com/v6"

  # ── Weather ──────────────────────────────────────────────────────
  # current + hourly + daily all come from ONE Open-Meteo request, so a
  # single fetch refreshes all three scopes; the per-scope TTLs below
  # govern per-scope AGE REPORTING (see §7.2).
  weather:
    enabled: true
    base_url: "https://api.open-meteo.com/v1"
    geocode_url: "https://geocoding-api.open-meteo.com/v1"
    temperature_unit: "celsius"     # celsius | fahrenheit
    current_ttl_hours: 1
    hourly_ttl_hours: 3
    daily_ttl_hours: 12
    forecast_days: 7
    timeout: 10
    home_location: ""                # blank = memory.json["user_location"]
    data_file: "./data/weather_cache.json"
    # NOTE: Open-Meteo's free tier is 10,000 calls/day. At
    # current_ttl_hours: 1 that is ~24 calls per cached location per day,
    # which is not a practical limit. A commercial plan is only needed
    # well beyond ordinary personal-assistant use.
```

### 5.1 Config classes

Added to `src/config.py`, mirroring `WebSearchConfig`, and parsed in
`AppConfig.from_file()`:

```python
@dataclass
class CurrencyConfig:
    enabled: bool = True
    failover_order: list = field(default_factory=lambda: ["frankfurter", "er_api"])
    cache_ttl_hours: float = 12
    timeout: int = 10
    home_currency: str = ""
    data_file: str = "./data/fx_rates.json"
    providers: dict = field(default_factory=dict)

@dataclass
class WeatherConfig:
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
    data_file: str = "./data/weather_cache.json"
```

### 5.2 Home values come from `memory.json`

`data/memory.json.sample` shows the intended shape:

```json
"user_location": {
  "text": "405 Dundas St W, Whitby, ON, Canada ",
  "latitude": 43.87826024277004,
  "longitude": -78.94617837941719,
  "postal_code": "L1N 6A1"
},
"currency": "CAD"
```

Note the **trailing space** in `text` — it must be `.strip()`ed before
geocoding or the query is malformed.

---

## 6. Module APIs

The surface that plugins, orchestrators, and the web API call. **No LLM
involved.**

### 6.1 `src/llm/currency.py`

```python
class RateError(ValueError):
    """Raised when a rate cannot be obtained or converted."""


@dataclass(frozen=True)
class RateTable:
    base: str                    # e.g. "USD"
    rates: dict[str, float]      # units of 1 base -> 1 target
    as_of: str                   # provider's rate date, ISO
    fetched_at: str              # ISO-8601 UTC, when WE fetched
    provider: str                # which provider supplied it

    def has(self, currency: str) -> bool: ...
    def convert(self, amount: float, to_currency: str) -> float: ...
    def cross_rate(self, src: str, dst: str) -> float: ...   # via base
    def age_hours(self) -> float: ...
    def is_stale(self, ttl_hours: float) -> bool: ...


# Module-level — convenient for one-shot callers.
def get_rate_table(base: str = None, *, force_refresh: bool = False) -> RateTable: ...
def convert_currency(amount: float, to_currency: str,
                     from_currency: str = None) -> dict: ...
```

`from_currency=None` resolves to the **home currency**, in order:
explicit config (`capabilities_plugins.currency.home_currency`) → `memory.json["currency"]`
→ `app.yaml` `locale.currency`.

The module-level convenience API wires the memory lookup by default, so
`convert_currency(200, "EUR")` resolves to CAD out of the box rather than
demanding an explicit source. It **reads** the key and never writes it.

Return shape, deliberately parallel to `units.convert()`:

```python
{
  "amount": 250.0, "from": "USD", "to": "GBP",
  "rate": 0.75489, "result": 188.72,
  "as_of": "2026-09-29",
  "fetched_at": "2026-09-29T14:03:11+00:00",
  "age_hours": 0.4,
  "provider": "frankfurter",
  "cached": True, "stale": False,
}
```

### 6.2 `src/llm/weather.py`

```python
class WeatherError(ValueError): ...


@dataclass(frozen=True)
class CurrentConditions:
    time: str; temperature: float; apparent_temperature: float
    weather_code: int; description: str
    wind_speed: float; wind_direction: float
    precipitation: float; humidity: float; is_day: bool


@dataclass(frozen=True)
class HourlyPoint:
    time: str; temperature: float; weather_code: int; description: str
    precipitation_probability: int; precipitation: float; is_day: bool


@dataclass(frozen=True)
class DailyPoint:
    date: str; weather_code: int; description: str
    temp_max: float; temp_min: float
    sunrise: str; sunset: str
    precipitation_probability_max: int; wind_speed_max: float


@dataclass(frozen=True)
class Forecast:
    location: str; latitude: float; longitude: float; timezone: str
    current: CurrentConditions
    hourly: list[HourlyPoint]      # today + tomorrow
    daily: list[DailyPoint]        # 7 days
    fetched_at: str
    # + age_hours() / is_stale() / per-scope ages

    def age_hours(self) -> float: ...
    def scope_age_hours(self, scope: str) -> float: ...


def get_forecast(location: str = None, *, scope: str = "full",
                 force_refresh: bool = False) -> Forecast: ...
```

All four views the user asked for come from **one** request:

| View | Source |
|---|---|
| Current | `current=…` |
| Hourly today + tomorrow | `hourly=…`, sliced to 48 h |
| 7-day overview (day/evening) | `daily=…` + `sunrise`/`sunset`, so "evening" is derivable |
| Other locations | geocode `"City, CC"` → lat/lon (cached separately) |

**WMO codes** are mapped to English text client-side via a local
`WMO_CODES` table — Open-Meteo returns numeric codes only and explicitly
documents that the client must map them, so the LLM receives readable text.

### 6.3 Location resolution

```mermaid
flowchart TD
    S["get_forecast(location=None)"] --> A{"location given?"}
    A -->|yes| U["use it"]
    A -->|no| B{"memory.json lat/lon<br/>both non-zero?"}
    B -->|yes| C["use coords directly<br/>NO geocoding call"]
    B -->|no| D{"memory.json text<br/>non-empty?"}
    D -->|yes| E["strip() then geocode"]
    D -->|no| F{"home_location configured?"}
    F -->|yes| G["geocode it"]
    F -->|no| H{"locale.country?"}
    H -->|yes| I["geocode it"]
    H -->|no| J["WeatherError:<br/>no home location configured"]
```

Step 2 matters: when `memory.json` holds real coordinates, use them and
**skip geocoding entirely**. One fewer API call, and a full street address
geocodes ambiguously.

---

## 7. Caching design

### 7.1 Files

| File | Keyed by | Contents |
|---|---|---|
| `data/fx_rates.json` | base currency | one `RateTable` per base |
| `data/weather_cache.json` | normalised location | one `Forecast` per location |

Both files written with the existing `src/helper/atomic_write.py`
(`atomic_write_text`) — the same helper `MemoryStore` uses.

```json
{
  "version": 1,
  "entries": {
    "USD": {
      "base": "USD",
      "rates": { "EUR": 0.88067, "GBP": 0.75489, "...": 0 },
      "as_of": "2026-09-29",
      "fetched_at": "2026-09-29T14:03:11+00:00",
      "provider": "frankfurter"
    }
  }
}
```

### 7.1a The weather cache stores an alias

Geocoding rewrites the requested string: `"Whitby, ON, Canada"` becomes
`"Whitby, Canada"`. Filing the entry under the *resolved* name alone means
the next identical request never finds it, so every repeat question re-geocodes
**and** re-fetches — precisely the "banging the API" the TTLs exist to prevent.

Each fetch therefore writes **two** keys: the resolved name and the string the
caller actually asked for. The cost is a few bytes; the saving is a network
round-trip per repeat question.

### 7.2 Weather TTL: why option B

**The constraint:** `current=`, `hourly=` and `daily=` are query parameters on
the *same* Open-Meteo endpoint, and the JSON response carries all three. So
**one request returns everything.**

That means a naive split-TTL implementation buys nothing: a single cached
bundle means the *shortest* TTL governs, and the other two are decorative. With
`current_ttl_hours: 1` you would refetch hourly — and each refetch also
re-downloads a 7-day forecast you did not need refreshed.

| Option | Behaviour | Fetches/day | Verdict |
|---|---|---|---|
| **A** | One bundle; `current_ttl_hours` governs | 24 | Simple, but the other TTLs are lies |
| **B** ✅ | Three sub-records; one fetch refreshes all; per-scope ages tracked and reported | 24 | **Chosen** |
| **C** | Two separate calls so the TTLs genuinely bite | 26 | 2× the calls for no user benefit |

**Why B still earns its place** even though its fetch count matches A:

1. The result can honestly report `current_age_hours: 0.4` alongside
   `daily_age_hours: 9.2`, so the LLM can say *"the 7-day outlook is from
   this morning."*
2. Raising `current_ttl_hours` to 6 for pure trip-planning use leaves the
   7-day data independently reportable.
3. It is the shape that leaves room to split calls later **without changing
   the cache format**.

The anti-"banging the API" goal is met by *hours vs. seconds* regardless.
For scale: 24 fetches/location/day × 10 cached locations = **240/day** against
a 10,000/day free tier.

---

## 8. Tool definitions

### 8.1 `convert_currency`

```json
{
  "name": "convert_currency",
  "description": "Convert an amount between currencies using published reference rates. Use this for ANY currency conversion — shopping on a foreign site, comparing prices, budgeting a trip. Never convert between currencies from memory or estimate a rate; call this. Rates are reference rates, not real-time: the exact rate your bank or card issuer applies will differ. Example: amount 250, to_currency 'GBP' returns ~188.7 when the home currency is USD.",
  "parameters": {
    "type": "object",
    "properties": {
      "amount":        {"type": "number", "description": "Amount to convert, e.g. 250"},
      "to_currency":   {"type": "string", "description": "ISO 4217 code, e.g. 'GBP'"},
      "from_currency": {"type": "string", "description": "ISO 4217 code, e.g. 'USD'. Omit to use the user's home currency."}
    },
    "required": ["amount", "to_currency"]
  }
}
```

### 8.2 `get_weather`

```json
{
  "name": "get_weather",
  "description": "Get current conditions, an hourly outlook for the next 48 hours, and a 7-day forecast for a location. Use this for ANY weather question — 'will it rain tomorrow', 'what should I pack', 'weather at my destination'. Never guess the weather; call this. Pass a location whenever the user names a place; omit it to use their home location.",
  "parameters": {
    "type": "object",
    "properties": {
      "location": {"type": "string", "description": "Place as 'City' or 'City, CC', e.g. 'Reykjavik, IS'. Omit for home."},
      "scope": {
        "type": "string",
        "enum": ["current", "hourly", "daily", "full"],
        "default": "full",
        "description": "current = right now; hourly = next 48h; daily = 7-day; full = all of them"
      }
    }
  }
}
```

### 8.3 Handler conventions

Both handlers follow `_handle_convert_units` exactly:

- Wrap the backing call in `try/except RateError | WeatherError` and return
  `{"error": str(exc)}` rather than raising into the tool loop.
- **Tolerate loose phrasing**, as the codebase already does in
  `_parse_conversion_phrase` — a model may well send
  `"250 USD to GBP"` as a single string. Parse with a **strict regex**,
  never `str.split` (splitting mangles `USD/GBP` style input and is exactly
  the bug that helper's docstring warns about).
- Round for display only; carry the unrounded value alongside, matching
  `units.convert()`'s `value` + `exact` convention.

### 8.4 `app.yaml` tool policy

Registered **after** the `AgentTool`s exist (see §2, gotcha 2):

```yaml
  synthesis:
    tools:
      allowed: ["calculate", "convert_units", "load_skill",
                "convert_currency", "get_weather"]
```

---

## 9. Skill documents

`skills/currency/SKILL.md` and `skills/weather/SKILL.md`. Picked up
automatically by `SkillLibrary.discover(["./skills"])` — **no registration
step**.

```markdown
---
name: currency
description: Convert an amount between currencies using published reference rates rather than estimating.
---

# Currency

For any conversion between two currencies, call `convert_currency` before
answering. Do not estimate a rate from memory.

Omit `from_currency` when the user has not named a source currency — it
defaults to their home currency.

These are published reference rates, not real-time. If the user needs the
exact figure their bank or card will apply, say so.
```

`weather/SKILL.md` additionally carries the location conventions: pass a city
whenever the user names one, omit for home; use `scope: hourly` for "will it
rain tomorrow" and `scope: daily` for "what's the week like".

Neither carries `memory: true` — both are stateless (see decision 10).

---

## 10. Provider failover

Chain: **`frankfurter → er_api`**.

| Provider | Coverage | Update cadence | Character |
|---|---|---|---|
| Frankfurter | ~30 currencies | Weekdays only (ECB) | Authoritative reference rates |
| er-api | **160 currencies** | Daily | Broad coverage, market-derived |

er-api was added specifically because Frankfurter lacks the travel-planning
currencies: `AED`, `SAR`, `EGP`, `NGN`, `VND`, `THB`, `ARS`, `COP`.

> ⚠️ **The old `api.frankfurter.app` domain now redirects — use `.dev/v1`.**

### 10.1 Failover must trigger on a *missing currency*

`web_search.py`'s `FailoverSearchEngine` fails over on error or empty
results. **That is wrong for currency.** Consider:

> User asks `AED → THB`. Frankfurter responds `200 OK` with 30 rates, none
> of which is `AED`. A naive success check returns "success" — and then
> `cross_rate()` raises, or worse, silently returns a wrong number.

So the success predicate is **two-part**:

```
provider succeeded  AND  requested currencies are present in the returned table
```

A `200 OK` that omits a requested currency is a **coverage miss** and must
fail over. This is the most important correctness detail in the module.

As with `web_search`, a provider that hard-errors is **disabled for the
process lifetime**, so a dead provider is not retried on every call.

---

## 11. Edge cases and failure policy

### 11.1 Stale-serve on refresh failure

| Cache state | Fetch | Result |
|---|---|---|
| Fresh | *(skipped)* | Serve cache, `cached: true` |
| Stale | Succeeds | Serve fresh, `cached: false` |
| Stale | Fails | **Serve stale** with `stale: true`, real `age_hours` |
| Empty | Fails | Raise `RateError` / `WeatherError` |

A trip planner must not lose a conversion because a network blipped. A stale
rate with an honest `age_hours` beats an error; the alternative is silently
fabricating a number, which is the one outcome never acceptable.

### 11.2 Other cases

| Case | Behaviour |
|---|---|
| Corrupt / truncated cache file | Log, start fresh, refetch — **never raise on a cache read** |
| Unknown currency code | `RateError` naming the code and listing supported ones |
| Same-currency conversion | Short-circuit; return `rate: 1.0` without a fetch |
| Unrecognised location | `WeatherError` echoing the query |
| Rate limit / HTTP 429 | Log, treat as a failure → stale-serve path |
| Non-finite or NaN input | Reject, matching `units.convert()`'s guards |
| Provider returns malformed JSON | Treat as failure → stale-serve path |
| Untrusted code echoed in an error | Truncated to 16 chars — error text goes into the model's context, so a hostile value must not be reflected wholesale |

### 11.2a Unpriced items are skipped, not zeroed

`road_trip_planner` cost conversion skips any hotel whose price is missing or
non-numeric. Converting `None` would yield `0.00` — turning "price unknown"
into a confident-looking line in the trip budget, which is worse than leaving
it out. The original value is left untouched.

### 11.3 `memory.json` is read-only — and why

The user was explicit:

> *"The LLM should update location and/or home currency for the user's 'home
> location', not update it while travelling. Recall both the code and llm
> share memory.json and the llm is free to update. It might be the app's
> first interaction with the user is 'Hi, I'm Jim and I live in Whitby,
> Ontario'."*

So: these modules **read** `memory.json` and **never write** it. The existing
`MemoryStore` plus the LLM memory-review pass remain the only writers.

This needs to be a hard guard, because the naive implementation has a real
bug. A caching module that helpfully "remembers the last location queried"
would persist `Lisbon` as home after one trip-planning query, and every later
*"what's the weather?"* would return Portugal. That is **data corruption**, not
a hypothetical. It gets an explicit regression test (§15).

---

## 12. Non-LLM consumers

The point of the backing modules: a plugin or orchestrator can get this data
with no LLM call, no tool round-trip, and no prompt cost.

### 12.1 `road_trip_planner`

`RoadTripPlannerSkill._generate_plan_with_llm` currently produces cost
estimates with **nothing behind them** — hotel prices are converted (or
invented) by the model. Wiring `convert_currency()` in as a direct call makes
those numbers real, at zero LLM cost.

### 12.2 `flight_planner` (planned)

A trip planner with a flight tomorrow wants weather at **both** the origin
and the destination — two `get_forecast()` calls, no LLM.

### 12.3 The web API

The same functions back REST endpoints, so a front-end can render a trip
budget without the model being involved at all.

### 12.4 Future `market_data` skill

See §13.2 — it will consume `convert_currency()` to answer *"1 BTC ≈ CAD
X"* while sourcing the price itself from Yahoo.

---

## 13. Deliberately out of scope

### 13.1 Crypto

Neither provider covers crypto. This is an **acknowledged, deliberate gap**,
not an oversight.

Crypto is overwhelmingly an **investment vehicle**; its transactional use is
almost entirely **stablecoins** (USDC/USDT), which are fiat-pegged. The part
of crypto demand that looks like currency conversion is therefore already fiat
conversion with an extra hop — a stablecoin converts to CAD at roughly the
CAD/USD rate already in hand. What remains is speculation, which is a price
feed, not an exchange rate.

A reference-rate table is the wrong shape for it regardless of cadence:

| | Fiat | Crypto |
|---|---|---|
| Canonical ID | ISO 4217, closed set (~160) | No standard; thousands, churning |
| One request → table? | Yes | No |
| Authority | Central banks (ECB et al.) | Fragmented across exchanges — "the price" is venue-dependent |
| Movement | ~0.1 %/day | 5–10 %/day |

Exchange-venue fragmentation alone disqualifies crypto from a cached reference
table: **there is no single authoritative crypto rate.** When a trip involves
crypto, fall back to the fiat leg and say the rate is approximate.

### 13.2 `market_data` (a future third skill)

Equity, ETF, commodity and crypto quotes via **yfinance** — a natural fit for
this same pattern, and the right home for crypto.

**Why yfinance is not a currency provider here:** it returns **one pair per
request** (`USDCAD=X`), not a table. Building a `USD`-base table from it would
cost ~160 requests versus 1. That is ~160× the API load, and it would exhaust
free tiers in a week. Its quotes are also ~15-minute delayed, which
contradicts an hours-granularity TTL by construction.

The two skills compose cleanly, and `convert_currency()` is the seam.

### 13.3 A `SkillPlugin` wrapper

`get_context()` evidence injection is possible later without touching the
backing modules (§1). Not built now.

---

## 14. Implementation order

The order matters. Reversing 3 and 4 breaks `tests/test_tool_policy_config.py`.

| Step | Deliverable | Gate |
|---|---|---|
| 1 | `src/llm/currency.py`, `src/llm/weather.py` | Offline-testable, no tool or config wiring |
| 2 | `CurrencyConfig` / `WeatherConfig` in `src/config.py` + the `capabilities_plugins:` block in `config/capabilities_plugins.yaml` | `AppConfig.from_file()` parses |
| 3 | `AgentTool`s in `src/llm/agent_tools.py` | Registered in `_REGISTRY` |
| 4 | Add both names to `models.synthesis.tools.allowed` | **After** step 3 |
| 5 | `skills/currency/SKILL.md`, `skills/weather/SKILL.md` | Discovered by `SkillLibrary` |
| 6 | Wire `convert_currency` into `road_trip_planner` | Direct call, no LLM |
| 7 | Tests (§15) | Green |
| 8 | Doc pass on this file | — |

---

## 15. Test plan

`tests/test_currency.py`, `tests/test_weather.py` — offline, with the fetch
layer monkeypatched.

| Test | Asserts |
|---|---|
| Cache hit | No fetch performed; `cached: true` |
| Cache expired | Fetch performed; `cached: false` |
| **Stale-serve on fetch failure** | Returns data with `stale: true` and a real `age_hours` |
| Empty cache + fetch failure | Raises `RateError` / `WeatherError` |
| Corrupt cache file | Logged, refetched, **never raised** |
| **Failover on missing currency** | Frankfurter omits `AED` → falls through to er-api |
| Failover on hard error | Provider disabled for the process lifetime |
| Provider returns requested pair | No failover — first provider used |
| **Home location not written on trip query** | After `get_forecast("Lisbon")`, `memory.json` `user_location` is unchanged |
| Home currency resolution | config → `memory.json` → `locale.currency` |
| Valid lat/lon in `memory.json` | Used **directly**; geocode is not called |
| `text` with trailing space | `.strip()`ed before geocoding |
| WMO code mapping | Known codes → expected English text |
| Same-currency conversion | `rate: 1.0`, no fetch |
| Unknown currency / location | Error names the offending value |
| Temperature unit | `fahrenheit` honoured |
| One-request guarantee | `current` + `hourly` + `daily` arrive from a single request |
| Corrupt/live `memory.json` zeros | `user_location` `0.0/0.0` rejected → falls through the chain |

---

## Appendix: verified API endpoints

Checked live while writing this document.

| Purpose | Endpoint |
|---|---|
| Frankfurter latest | `https://api.frankfurter.dev/v1/latest?base=USD` |
| Frankfurter currencies | `https://api.frankfurter.dev/v1/currencies` |
| er-api latest | `https://open.er-api.com/v6/latest/USD` |
| Open-Meteo forecast | `https://api.open-meteo.com/v1/forecast` |
| Open-Meteo geocoding | `https://geocoding-api.open-meteo.com/v1/search` |

Both require **no API key**, return JSON over HTTPS, and are best-effort —
no SLA, and rate limiting is possible. The stale-serve policy in §11.1 is the
mitigation.

### A note on rate accuracy

Reference rates are the right answer for this feature, and their limits should
be stated rather than hidden. For trip planning the rate will have moved by
the time of travel; for online shopping the bank or card issuer applies its own
spread. Both were accepted as correct by the user, and the tool description
tells the model to say so.
