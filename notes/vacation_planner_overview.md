# Vacation Planner Orchestrator — Overview & Status

> Status doc written 2026-10-02. Answers the three questions: (1) what it is
> supposed to do, (2) how the components fit together, (3) where we actually are.
>
> Short version (updated 2026-10-03): the **state machine, storage, config, and
> conversation flow are real and well-tested**, and the **road trip is now
> measured** — real routes, real distances, real day splits, real exit data.
> What is still missing is **persistence** (plans do not survive a restart),
> **stop ordering**, and **flights** — which do not exist at all.
>
> ⚠️ Sections 1–3 below still describe the **2026-10-02** state and read as
> history, not as current status. The current status is §"Where we actually
> are" near the end. In particular "does it use mapping to actually plan a
> roadtrip?" was **No** then and is **Yes** now.

---

## 1. What it is supposed to do

It is the reference implementation of the **orchestrator plugin pattern**: a
stateful, multi-session workflow that treats atomic capability skills and the LLM
as *resources* while owning a phase machine over a single persisted trip.

Intended lifecycle (from the module docstring, `planner.py:8-15`):

```
initial_planning  → gather basic trip info
itinerary_building→ research, email check, RAG lookup
booking           → track bookings
preparation       → packing, docs, road trip
active            → trip underway          (future)
post_trip         → review, lessons        (future)
```

The vision: you chat about a trip over many sessions; the orchestrator keeps the
trip state, schedules check-ins, and calls skills (todos, calendar, email,
road-trip) at the right moment — so you never have to remember "you should check
your documents 60 days out."

It is **not** a travel-booking engine. It does not book anything, and it does not
consult travel data sources.

---

## 2. How the components work together

### Code map

| Component | Path | Role |
|---|---|---|
| `VacationPlannerOrchestrator` | `src/plugins/orchestrators/vacation/planner.py` (~1710 lines, 38 methods) | the orchestrator: phase machine, dispatch, check-ins |
| `Trip`, `TripCheckIn`, `VacationPhase` | `…/vacation/models.py` | data model |
| `TripStore` | `…/vacation/store.py` | SQLite persistence |
| 20 prompt templates | `…/vacation/prompts.py` | all LLM instructions (JSON-extraction style) |
| `TripExtractor` | `…/vacation/extractor.py` | LLM natural-language → structured trip fields |
| `VacationConfig` | `src/plugins/orchestrators/config.py:141-210` | config dataclass |
| config | `config/orchestrator_plugins.json` | `enabled`, `checkin_offsets_days`, … |
| activation trigger | `src/query/action_classifier.py:97-98` | decides when the orchestrator takes over a message |
| related skills (separate!) | `src/plugins/skills/road_trip_planner.py`, `flight_planner.py` | configured in `capabilities_plugins.yaml` / `app.yaml` |

### The phase machine

`_determine_phase()` (`planner.py:1603-1615`) is a **pure function of persisted
data** — there is no explicit "advance" step:

```python
if not trip.start_date or not trip.destination:       return INITIAL_PLANNING
if not trip.model_extra.get("itinerary_confirmed"):    return ITINERARY_BUILDING
if not trip.model_extra.get("bookings_complete"):      return BOOKING
return PREPARATION
```

- **INITIAL_PLANNING** — LLM extracts trip details from conversation; on success
  calls `_create_initial_artifacts` (a real calendar event + todos, gated by
  `auto_create_artifacts`) and schedules check-ins.
- **ITINERARY_BUILDING** — `_detect_itinerary_intent` routes to
  provide-itinerary / search-email / confirm / research. Confirming sets
  `itinerary_confirmed = True`.
- **BOOKING** — a *single-wait* state. Its only job is to wait for the user to
  declare bookings done (see the LLM classifier below). It books nothing;
  `Trip.bookings` is never populated.
- **PREPARATION** — a **substring keyword router** (`planner.py:1082-1116`):
  "pack" → packing list; "drive/route" → road trip; "checklist/left/remaining"
  → final checklist; "document/passport/visa" → document check.

### Booking-completion classifier (LLM, deliberately conservative)

`_classify_bookings_done` runs a `classify_bookings_complete` prompt
(`route_name="synthesis"`, i.e. qwen3.5) asking the LLM to return
`{"bookings_complete": bool, "reason": str}`. A keyword pre-filter
(`_mentions_bookings_done`) exists *only* to avoid paying for an LLM call on
unrelated messages; the LLM is the real decider. The prompt is intentionally biased
toward NO, because "a false NO only means the user says it again; a false YES
advances the trip and *hides* remaining booking work."

> Historical bug (fixed): nothing ever wrote `bookings_complete`, so a confirmed
> itinerary parked in BOOKING forever and PREPARATION was unreachable via
> `handle_message`. Now fixed by `mark_bookings_complete()`.

### Scheduling (`checkin_offsets_days`)

`schedule_checkins` (`planner.py:295-348`) turns each offset into a dated check-in
`start_date - N days` (labels derived: `checkin_60d_before`, …), skipping past dates
and duplicates (idempotent). Called after initial planning, on itinerary confirm,
and on bookings-complete. A background job `orchestrator_checkins` fires them
(`main.py:2201-2248`) — deliberately **not** at startup, because a check-in asks
the LTM a question and firing one on every restart is noise.

### Storage

SQLite at `data/trips.db` (path from `data_root`). Two tables: `trips` (state as a
JSON blob, with phase/status denormalised into indexed columns) and
`trip_checkins`. `get_active_trip()` = most-recently-updated — so **one active trip
at a time by design**.

---

## 3. Where exactly are we

### Your three specific questions

**"Does it use mapping to actually plan a roadtrip?"** — **No.** There is no
mapping, routing, or geocoding API in the whole planning path. The road-trip skill
asks the LLM to *"Estimate driving distance and time for each day"* — the model
invents the numbers. Stops are not ordered by driving distance; the LLM composes a
plausible day-by-day narrative. With no LLM, it falls back to a fixed template
(`"Rest stop" / "Halfway point"`, zero distance).

**"Does it find flights online?"** — **No.** `flight_planner` is a **separate
skill** the orchestrator **never calls** (it only fires via the action classifier
when you ask about flights directly). Even that skill invents flights via the LLM
(or a template with fake "Major Carrier" fares) — there is no airline/OTA API.

**"Does it use an API to find what is nearby to exits on the highways?"** — **No.**
No nearby/POI/exit lookup exists anywhere. The only geocoding in the whole repo is
Open-Meteo's, used by the **weather** module.

### Genuinely implemented ✅
- Phase machine + transition logic (incl. the bookings-complete fix)
- SQLite persistence and the active-trip model
- Config plumbing (`orchestrator_plugins.json` → `VacationConfig`), with the
  deliberate empty-vs-junk offset distinction
- LLM trip extraction, itinerary generation, and the booking classifier
- Email-search path (via `email_ops`, subject-scoped)
- Calendar + todo artifact creation
- Check-in scheduling and firing
- Road-trip *delegation* to the skill; real currency-rate localisation inside it
- Tool-safety invariant: orchestrator LLM calls run with `tools=[]` (deliberately
  off, pinned by tests)

### Thin / stub ⚠️
- **Road-trip planning itself** — LLM estimate, not measurement (see above).
- **PREPARATION routing** — substring matching, not semantic; "let's pack the car"
  hits the packing list, "what's left in the route" hits road-trip.
- `_handle_research` reads only your own KB notes (no web), so with an empty RAG it
  just prints a menu of what it *could* research.
- A few imported-but-unused prompts; `packing_list_doc` is a dead field.

### Not started ❌
- **ACTIVE and POST_TRIP phases** — no handlers, no transition out of PREPARATION.
  `status` is never set to anything but `"active"`, so a trip never retires; no
  post-trip review.
- **BOOKING does no booking** (single-wait state).
- **Real route solving, flight search, highway-exit/nearby lookup** — none exist.

### The one real external data path
The road-trip skill's `_localise_costs` makes a **direct, non-LLM** call to the
currency service to localise costs (recording rate/date/age per conversion). It
carefully skips a conversion when the nightly rate is unknown, so "price unknown"
never becomes a confident `0.00`. That — plus weather — is about the extent of
grounded data in the trip flow.

---

## TL;DR for the roadmap

The vacation planner is a **well-tested conversational state machine with a
document/todo/calendar backend** — a working multi-session trip-tracking workflow.
Its *planning* is text generation. The road trip is a plausible-looking narrative
the LLM composes, not a computed route; flight, maps, and exit data simply do not
exist in the codebase.

> "If someone asked it 'how far is it and what's at exit 42?', it would either
> decline or invent an answer."

**A caution about the design doc:** `docs/ORCHESTRATOR-DESIGN.md` §7 overstates
reality. It diagrams `web_search` as a research node (never implemented), it
hand-writes a `TripStore` signature that differs from the real one, and its §7.4
inventory lists 33 methods while the file has grown to 38 — several newer
behaviours (the LLM booking classifier and `mark_bookings_complete`) are
undocumented. Trust this doc, not that one, for status.

---

## Evidence pointers (for follow-up)

- Phase machine: `planner.py:1603-1615`
- Booking classifier + bug history: `planner.py:1456-1573`, `prompts.py:622+`
- Preparation keyword router: `planner.py:1082-1116`
- Check-in scheduling: `planner.py:295-348`; firing in `main.py:2201-2248`
- Road-trip LLM estimate + fallback: `road_trip_planner.py:468`, `:502`
- Currency localisation (real data): `road_trip_planner.py:251-320`
- Config dataclass: `orchestrators/config.py:141-210`; file: `config/orchestrator_plugins.json`
- Tests that pin behaviour: `tests/test_vacation_planner.py` (~96),
  `tests/test_vacation_config.py` (~30). These validate *plumbing*, not planning
  quality — nothing asserts route correctness, distance accuracy, stop ordering,
  or real flight/map data.


---

## Candidate APIs — evaluated 2026-10-02

### The gap they need to fill

Three missing capabilities: **routing** (real distance/driving time), **geocoding/POI**, and **highway-exit detail**. Evaluated against those.

### 1. Routing — OSRM (primary) + OpenRouteService (enrichment/failover)

| | OSRM | OpenRouteService |
|---|---|---|
| URL | `project-osrm.org/docs/v26.4.0/http` | `openrouteservice.org/dev/#/api-docs` |
| Key | **none, ever** | required (free tier) |
| Licence | 2-clause BSD, self-hostable | open source, donation-funded |
| Cost | free | free tier (verify current limits) |

**OSRM services:** `route`, `nearest`, `table`, `match`, **`trip`**, `tile`.

- **`/trip` solves the TSP** — greedy farthest-insertion (10+ waypoints), brute force below. This is the answer to "does it actually *plan* a roadtrip": hand it the stops, it returns the *order*.
- **`/table`** — duration + distance matrices, `sources`/`destinations` for asymmetric queries. This is the day-splitter's input.
- **`/route`** with `steps=true` → turn-by-turn carrying `ref` (road numbers) and `on_ramp`/`off_ramp` maneuvers, i.e. **which highway exits the route uses**. This is the join key to the exit database below.
- Gotchas: `/trip` requires all coordinates *connected* (`NoTrips` otherwise — matters for Hawaii, Newfoundland). `/table` has `fallback_speed` (estimates unreachable pairs as-the-crow-flies) and returns `fallback_speed_cells` so estimated values can be **flagged as guesses rather than silently trusted**.
- The `router.project-osrm.org` demo server publishes **no stated rate limit** — treat as dev-only, no SLA.

**ORS adds what OSRM lacks:** isochrones ("within a 45-min drive"), elevation, POIs, and VROOM optimization. Verified per-request caps: directions 50 waypoints / 6,000 km; matrix 3,500 origin×dest; **POIs 2 km max radius**; optimization 50 routes but only **3 vehicles**; isochrones driving range max 1 h.
⚠️ Daily free-tier numbers are on the plans page, which redirects to `account.heigit.org/info/plans` — check before relying on them.

**Decision:** `RouteProvider` ABC → `OsrmProvider` + `OrsProvider`, `failover_order: ["osrm", "ors"]` — mirroring the existing `RateProvider`/`failover_order` shape in `src/llm/currency.py`. OSRM owns `/route`, `/table`, `/trip`; ORS supplies isochrones/elevation/POIs and covers for a down demo server. Self-hosting OSRM later is a `base_url` change, not a code change.

### 2. Highway exits — pit-stop-app.com ✅ **reclassified: usable**

Originally dismissed as "not an API." That was wrong — it is a **structured, static, crawlable dataset** and robots.txt explicitly welcomes machine readers.

- **Scale:** 19,675 exits / 205,810 places across all 50 states + DC, organised state → interstate → exit number. Example: `pit-stop-app.com/guide/i-95-new-york-exit-2`.
- **Categories per exit** — exactly the four a road trip needs: **Gas**, **Food & restaurants**, **Hotels & stays**, **Things to see**. Exit 2 on I-95 NY has 16/29/13/15 respectively, 73 total.
- **Per place:** name, distance (`at the exit`, `0.3 mi`), subtype (`gas station`, `fuel`, `bakery`, `domestic restaurant`, `hotel`, `hostel`, `museum`, …), and a `call` flag where a phone number exists. Also a `♥` "worth the stop" editorial marker and milepost numbers per exit.
- **Cross-links:** prev/next exits with mileposts, per-interstate index, and "best stops on" pages.
- **Static HTML** — the data *is* the page, no JS rendering required.
- **robots.txt:** `User-agent: * → Allow: /`, and it *explicitly* `Allow: /` for `GPTBot`, `OAI-SearchBot`, `ChatGPT-User`, `ClaudeBot`, `Claude-User`, `PerplexityBot`, `Google-Extended`, `Applebot-Extended` — with the comment *"AI assistants and answer engines are welcome to read and cite this site."* Only `/claim` (a checkout funnel) is disallowed. Two sitemaps published.
- **Data source is OpenStreetMap (ODbL)** — stated in both the page footer and the privacy policy's "Data sources" section.

**The strategic point: this is a finite, static dataset — so import it once, don't scrape per query.** 205,810 places is small enough to hold locally. Do a **sitemap-driven bulk import** into a `highway_exits` SQLite table (same store pattern as `trips.db`), rate-limited, with an identifying User-Agent, then serve lookups locally and offline. No trip-time scraping, no per-query dependency on their site.

Being a good citizen matters here: they've been burned before (the robots.txt documents a bot walking 1,400 `/claim` URLs overnight, and a Google demotion for thin pages). Import once, politely, from the sitemap.

⚠️ **Licensing:** ODbL requires attribution, and has share-alike implications for derived databases. A non-issue for personal use; a real consideration if this ever ships. Note the `♥`/phone data may carry extra rights beyond ODbL.

**Alternative:** query **Overpass API** directly for `highway=motorway_junction` + `ref`. Legally cleanest and no dependency, but you must do the join work themselves — pit-stop has already done the "what's at exit 42" curation.

### 3. Geocoding / POI — latlng.work

- **Free:** 3,000 geocoding/day, 300 reverse/day, places nearby & search, vector tiles, key auth. Pro $29/mo.
- Endpoints: `GET /api` (forward geocode), `/reverse`, **`/v1/places/nearby`** (radius max 5,000 m, `category` filter, returns `distance_m`), `/v1/places/search`, `/v1/places/categories`, `/suggest` autosuggest, `/v1/static` map images.
- ⚠️ **No routing endpoint** — no `/route`, no `/matrix`. Confirmed against the full endpoint list. It cannot do the road-trip planning.
- 3,000/day is a *unified pool* across all endpoint types (rate-limit headers `X-RateLimit-Limit` / `-Remaining` on every response).
- Overlaps Open-Meteo geocoding, which the repo **already uses** for weather — so adopting this means a second geocoder.

**Alternative:** OpenTripMap — 5,000 req/day, 10 req/s, but **non-commercial use only**. Fine for CoraCortex, disqualifying if it ever ships.

### 4. Gas prices — GasBuddy (deprioritise)

No official public API. The GraphQL endpoint at `gasbuddy.com/graphql` (`operationName: LocationBySearchTerm`, `fuel` 1–4, `search` = ZIP) returns `trends[].today` / `todayLow` per fuel grade, and is **not protected**. But:

- It's an undocumented private endpoint → can break or be blocked without notice.
- Scraping a site with no API is a flakiness and ToS risk.

If pursued, isolate behind a provider that **degrades to "prices unavailable"** rather than failing the plan. Explicitly *not* a foundation to build on.

### Composition — the actual chain

This supersedes the earlier bin-pack sketch and reflects the corrected model.
The road trip becomes a **loop with the human as the oracle**, not a pipeline:

```
route (OSRM, fetched once, cached)
  → cursor at time T ("where are we at 12:14?")
  → exits in the time window
  → places at those exits (from the local pit-stop-app DB)
  → rank by preference, minus dislikes, within the day's meal budget
  → show EXACT name + exit + URL → human disposes
       ↓ "a little earlier / later"
  widen (guided by exit density) → repeat until no NEW candidates
```

Every link is grounded and deterministic. The LLM only *phrases* the shortlist;
it never invents a place. The URL is the guardrail — if a candidate can't be
linked to a real exit page, it can't be shown.

### MVP slicing (three honest tiers)

- **MVP 1 — the core loop.** Route service + cursor + "exits near this route
  position" + what's at them + shortlist with URLs. No LLM needed to be useful.
- **MVP 2 — preference sort.** Load the dining profile; rank candidates (Chili's
  first if present, dislikes hard-filtered). Persist newly learned finds.
- **MVP 3 — LLM polish.** Help phrase the shortlist. Presentation only.

Exit-window enumeration is MVP 1 (not brand search) because it needs no LLM, is
high-precision, finite/cacheable, and its value doesn't depend on unreliable OSM
brand tagging.

### Preference model (durable)

Three parts, all keyed by geography (travel differs from home):

```json
"travel_dining_us": {
  "likes_brands": ["chilis", "texas_roadhouse", "olive_garden"],
  "likes_fast_food": ["mcdonalds", "wendys", "arbys"],
  "dislikes_brands": ["white_castle"],
  "cuisines": {"explore": ["fish", "seafood"], "likes": ["italian-mid"]}
}
```

`dislikes_brands` is a **hard filter** — a disliked chain is never proposed, in
any window. This is distinct from the *situational* meal budget below: a dislike
is durable ("we don't like White Castle"), a budget is a per-day constraint.

### The day's meal budget (situational, NOT a blocklist)

"We like Chili's and Texas Roadhouse, but not both in one day — they're heavy
meals and driving is a lot of sitting." So:

```
heavy_budget: 1 per day   (soft default; user can override)
```

Texas Roadhouse at lunch consumes the day's budget → Chili's is *not* proposed at
dinner that day → **but the budget resets next day, so Chili's at dinner on day 2
is perfectly fine.** This is a consumed resource on the day's state, not a
rejection of Chili's. (Getting this wrong — treating a situational "no today" as
a durable suppression — is exactly the flaw in a naive session-wide blocklist.)

### The iterative loop — cheap because data is local

Route and exit dataset are fetched/imported **once**; every widening iteration is
local SQL + a sort. So calls are cheap and the human's time is the bottleneck →
**lean toward showing more options rather than guessing harder.**

- **Exit density guides widening** — exits-per-mile varies hugely (rural ~1 per
  30–60 min; city approach 3 in 4 min). Density near the cursor tells the engine
  how far to widen, and lets it answer honestly: "this is a sparse stretch, the
  next cluster is at 3:40."
- **Convergence guards** — cap the window (±15→±30→±60 min), and **stop when
  expansion yields no new candidates** (terminates on the data's shape, not an
  arbitrary count).

### Honest gaps

- **No live traffic.** OSRM is a static road graph; times are "no traffic" times.
- **No prices.** "Not expensive" can only be a weak proxy from subtype
  (`fast food`/`buffet` ≲ `steakhouse`) — labeled as a guess, never as a price.
  Real prices ⇒ GasBuddy-style scraping, already rejected as a foundation.
- **No parking availability** — POI lookup finds the lot, can't tell it's full.
- **No border wait times** (Peace Bridge).

### Still missing: flights

---

## The trip-plan data model

Full sketch lives in its own file: **`notes/trip_plan_data_model.md`**
(shapes, storage, open questions, build order). Summary of the load-bearing idea:

- **The plan is a persisted document; the table / map / paragraph are
  renderings of it.** Never parse the table back to recover state.
- **The route is stable, the cursor moves.** A `Route` is fetched once and a
  `RouteCursor.offset_s` advances along it. Replanning is
  `route.point_at(offset_s)` — no refetch.
- **A day is `(start_offset_s, end_offset_s)`, not a stored list of segments.**
  Everything inside a day is derived.
- **Origin shift ≠ route refetch.** A cruise docking in Norfolk instead of
  Baltimore changes the forward projection only; the completed drive stands.
- **No stored route preferences** — `route_options()` answers "which way?"
  at the moment of asking, which is the only useful time.
- **`TIMING` stops are advisory** — "stop before Atlanta because it's Friday"
  is a reason to consider a stop, never a row in the table.

Open question that blocked the "what's near exit 6" story — **now resolved, and
the answer was that the premise was wrong.** Exit steps *do* carry coordinates
(100% of the time, on `maneuver.location`), so OSRM `/nearest` was never needed.
The real defect was a spelling mismatch: OSRM sends `"off ramp"` (space) while
the code tested for `"off_ramp"` (underscore), so `is_exit` matched **nothing**
and exits were only ever caught by accident via a populated `exits` field. Two
further data-quality issues surfaced while measuring:

- `ref` is frequently `None` on exit steps (25–50% drop rate across five
  interstate runs), so `exits()` no longer requires it.
- References arrive as `I 95` / `US 1` / `GA 25 Connector`, and exit numbers as
  `13` / `1B-C` / `143A-B`. Hence `_format_road_ref()` and
  `RouteStep.exit_label()`, which render `"I-95 exit 27"`.

None of the above do flights. Real flight data is a separate problem
(Amadeus/Skyscanner, restricted access). Decide separately whether it's a goal.

---

# Where we actually are — status as of 2026-10-03

> This section answers "do we hook into ORS, and do we need a key?" directly,
> then gives the two-part status. Everything below was verified by reading the
> code and running the tests, not inferred.

## The short answer to the ORS question

**We are hooked into ORS in configuration only, and you do not need a key.** The
live fetches never touch it — they hit OSRM, which has no key concept at all.

| | OSRM (primary) | ORS (failover) |
|---|---|---|
| Configured | ✅ `enabled: true` | ⚠️ `enabled: false` |
| API key | **none exists** — the provider class has no key parameter | `api_key: ""` — empty |
| Called at runtime | ✅ yes, since step 1 | ❌ never |
| What it adds | `/route` | isochrones, elevation, POIs |

Verified from the live service:

```
available_providers: ['osrm']      ← ORS is not even in the list
  osrm   api_key=EMPTY  base_url=https://router.project-osrm.org
```

Every public ORS endpoint requires an `Authorization` header; there is no
keyless tier. So "are we using the part that doesn't need a key?" — there's no
such part, we simply never call ORS. `OrsProvider` fails fast and deliberately
(`routing.py:1246`): a missing key raises a configuration error *before* the
request rather than as a 401.

**When you'd need one:** only for isochrones ("what's within a 45-minute
drive"), elevation, or ORS POIs — capabilities OSRM lacks. Not for driving
times and distances.

## The real gap — and it is not configuration

The deeper issue behind your question: **the entire routing/geocoding stack was
built, tested, and unreachable.** It was a library with no caller.

```
src/llm/routing.py    (~2000 lines, 118 tests)  ← built ✅
src/llm/geocoding.py  (~860 lines,  40 tests)    ← built ✅
src/llm/day_window.py (~1000 lines, 105 tests)   ← built ✅
        │
        │  ← ✂️ WAS THE GAP: no edge below this line
        │  ← ✅ now wired (step 1, 2026-10-03)
        │
src/plugins/skills/road_trip_planner.py  → routing.get_service()
                                            → geocoding.resolve()
```

Verified by searching every `get_service` call site in `src/`: before the
wiring, the only non-module-internal callers were `currency` (from
`road_trip_planner.py:271`) and Google's own unrelated `get_service`.
`geocoding` was imported by **nothing**; `routing` only by `geocoding` (for
`detour()`); `day_window` only by itself.

**`day_window.py` is now wired** (step 6, via `plan_render.derive_days()`), which
closes the last gap under that line.

---

## 1. Road trip planner — status

### Complete ✅ (built and unit-tested — all against stub providers)

| Module | What it does | State |
|---|---|---|
| `src/llm/routing.py` | Real distances/driving times via OSRM (+ORS failover), turn-by-turn steps, polyline points, route cache | ✅ 118 tests |
| `src/llm/geocoding.py` | "El Panadero" → coordinates via Nominatim (+Open-Meteo failover), 1 req/s policy enforced, month-long cache. `Place.place_class` / `is_lodging` added (task 2) | ✅ 40+ tests |
| `src/llm/day_window.py` | The timing model: two-of-three derivation, effort ladder, push/ease/push_past | ✅ 105 tests, ✅ **wired** (step 6) |
| `src/llm/exits.py` + `exit_parse.py` | Exit/place store and offline parser (pit-stop-app.com, ODbL) | ✅ 214 tests, wired via importer |
| `src/llm/exit_match.py` | Route exits → real exits by number+state, refuses to guess | ✅ 52 tests |
| `src/llm/trip_plan.py` | The plan as a persisted document; the cursor that moves | ✅ 69 tests, built by the planner (step 6) |
| `src/llm/plan_render.py` | Day clock derivation + the `/table` rendering | ✅ 57 tests, ✅ **wired** (step 6) |
| `src/config.py` | Timing window, effort ladder, meals, tolerance, routing + geo config dataclasses | ✅ wired + tested |
| `road_trip_planner` | Resolves endpoints → routes → builds a `TripPlan` → splits into days at the cap; attaches computed breaks **before** deriving the clock (task 1); gates lodging on `destination_is_lodging` (task 2) | ✅ **wired** (steps 1, 6, 8, 9) |

Specific capabilities that now exist and are pinned by tests:

- **Route as ground truth.** `Route` with `point_at(offset)` — "where are we at
  12:14?" — plus the **inverse** `offset_of(lat, lon)`, projecting onto
  *segments* (not vertices) with a `max_detour_m` guard that returns `None`
  rather than confidently snapping a wrong place to the route end.
- **Day timing with real arithmetic.** `DayWindow.derive()` requires 2 of
  {start, wheel, end} and *derives* the third; `assess_effort()` returns
  COMFORTABLE / LONG / VERY_LONG / BEYOND_LIMIT from driver count, inflation,
  and a hard ceiling.
- **Propose-then-correct, not interrogate.** `propose()` returns a concrete
  window and asks nothing; `push()` / `ease()` / `push_past()` apply one change
  at a time — including the positional case ("go past Atlanta to dodge morning
  rush") which is *not* the same as driving longer.
- **Exit extraction.** Highway exits are identified, labelled (`"I-95 exit 27"`),
  and enumerable in a time window — `exits_between()`, `exit_density()`.
- **Detour cost.** `geocoding.detour()` answers "is that stop 10 minutes or an
  hour off the path?" — the actual decision a driver makes.

### Not done ❌ (verified 2026-10-03)

- **The plan is still not persisted.** `TripPlan`/`TripPlanStore` exist and are
  tested (step 5), and the planner now *builds* a `TripPlan` (step 6), but
  `src/plugins/skills/road_trip_planner.py` still does not call `TripPlanStore`,
  so the plan lives only for the life of the skill instance and
  `data/trip_plans.db` is not yet written. **This is the top gap**: without it
  the plan cannot survive a restart and the cursor cannot be advanced mid-trip.
- **`data/exits.db` is now POPULATED (2026-10-03, step 3 import run).**
  `scripts\import_exits.py i-95` finished: **883 exits / 41,213 places**
  (736 newly stored, 146 already present, 1 empty, 0 failed; the run resumed
  once across midnight, so the two halves sum to 883 rather than duplicating).
  Exit data is real, but **the planner still does not attach a shortlist of
  places to the day's stops**, so nothing answers "what's at exit 27?" in the
  chat yet.
- **Exit numbers are ambiguous without a position.** The store keys on
  `highway|state|exit_number`, and exit `4` exists in 8 different I-95 states.
  A route gives us a *milepost*, not a state, so resolving a route exit
  requires the corridor + milepost window, not `exits_by_number`. This is
  the actual work in step 7.
- **No `/trip` (TSP stop ordering).** Days are cut at a fixed cap, not
  optimised; stops are not ordered by driving distance.
- **No map rendering.** `overview=false`, so there is no polyline for `gr.Map`.
- **Day boundaries are unnamed.** A day's "From"/"To" shows a road name, so a
  mid-trip row reads `From | Korean War Veterans Memorial Highway`. Fixable
  with one geocode per boundary — the *endpoints* are already named, because
  the plan knows what the traveller asked for.
- **No place verification end-to-end.** `geocoding.detour()` exists and is
  tested, but nothing calls it, so a suggested stop is not yet costed.
- **`Route.with_offsets()` has a real off-by-one** (see below). It is worked
  around in `plan_render` and `trip_plan`, not fixed at the source.
- **Flights do not exist.** `flight_planner` is a separate skill the
  orchestrator never calls; it invents flights via LLM or a template. Not a
  regression — never built.

### The build order from here

**Steps 1–6 are DONE** (2026-10-03). Steps 7+ remain.

| # | Step | State |
|---|---|---|
| 1 | Wire `road_trip_planner` → `routing.get_service()`, replacing the LLM estimate | ✅ **done** — 24 tests |
| 2 | Run against **live** OSRM + Nominatim; capture real payloads as fixtures | ✅ **done** — 8 fixtures, 37 tests |
| 3 | Import pit-stop-app.com exits into SQLite (`data/exits.db`) | ✅ **done** — store + parser + importer, 214 tests |
| 4 | `match_place()` at exit coordinates → shortlist with URLs | ✅ **done** — 52 tests, see below |
| 5 | Persist the plan; move the cursor | ✅ **done** — `trip_plan.py`, 69 tests |
| 6 | Day splitting + `/table` rendering | ✅ **done** — `plan_render.py`, 45 tests, wired to the planner |
| 7 | Persist through `TripPlanStore`; attach exit places to stops | ⬜ **next** |
| 8 | Rest stops must exist **before** the clock is derived | ✅ **done** — task 1, below |
| 9 | Lodging is a fact, not a guess | ✅ **done** — task 2, below |

**Live result** (Baltimore → Savannah, real OSRM + Nominatim):

```
Distance: ~617.5 miles, ~11.67 hours driving
Distances and times are measured from the road network, not estimated.
```

### What steps 1–2 actually produced

- **A measured plan path.** `_build_computed_plan()` resolves both endpoints,
  routes them, and cuts the route into days at the driving cap. Marks the plan
  `source: "routing_service"` and says in the summary that figures are measured
  and exclude traffic.
- **`_reconcile_with_narrative()`** — the load-bearing piece. The LLM still
  supplies hotels and taste; its opinion about *distance* is written
  over by the measured value. Without this the wiring would be cosmetic.
  - ⚠️ **2026-10-03 — the LLM's stops are now quarantined.** It used to merge
    them into `day["stops"]`, which is how *"Plan me a drive from Baltimore MD to
    Washington DC"* came back claiming a **3-hour National Mall stop** beside a
    09:00 arrival: the clock is derived from the stops *code* planned, so any
    stop grafted on afterwards is one the timeline does not contain. The row
    contradicted itself and no amount of `source: suggested` labelling fixed
    it, because the number was already wrong.
  - **The schedule is now code-owned, end to end.** Model-named places go to
    `day["suggested_places"]` — visible, promotable via `add_stop`, but never in
    `stops`, never time-shifting, never rendered as part of the itinerary. The
    user decides what they actually do; we say where they will be and when.
  - The prompt no longer *asks* for stops at all (`"stops": []` is the only
    permitted value), and the summary states the stop list explicitly —
    including **"no stops on this leg"** when it is empty. A blank in an
    otherwise-complete itinerary is an invitation the model fills with a
    landmark.
- **DI seams** (`routing_service=` / `geocoding_service=` constructor params) so
  tests cannot reach the network. An autouse fixture in
  `tests/test_vacation_planner.py` forces offline for the pre-existing tests.
- **`scripts/capture_provider_payloads.py`** — captures live payloads to
  `tests/fixtures/providers/`, trimmed 2.9 MB → 136 KB. Re-run it and
  `git diff` to see whether a provider has drifted.
- **`tests/test_provider_fixtures.py`** — replays those real payloads through the
  real parsers, offline, in 0.2s.

### What step 3 produced (exit import)

The question *"what is actually at exit 27?"* is now answerable offline from
`data/exits.db`, built from pit-stop-app.com (OpenStreetMap, **ODbL** —
attribution required).

- **`src/llm/exits.py`** — the store: SQLite with `exits`, `places`, `corridor`
  bookkeeping, a thread-safe RLock connection, and reads that return empty (never
  raise) when a corridor simply isn't imported.
- **`src/llm/exit_parse.py`** — the page parser, fully offline and fixture-tested.
  Extracts exit identity, milepost, cross streets, and per-place
  name / category / distance-from-ramp / editorial ♥ / has-phone.
- **`scripts/import_exits.py`** — the importer. 1 req/sec **floor** (clamped so
  config can't speed it up), identifying User-Agent, resumable per corridor,
  on-demand. `--dry-run`, `--limit`, `--fresh`, `--all` for safe testing.

**The import actually ran** (2026-10-03): `i-95` → **883 exits / 41,213
places**, 0 failed. It only completed after a slug-parsing bug stopped it dead
at 146/883:

> `_SLUG_EXIT_RE` was `r"-exit-([0-9]+[a-z]?(?:-[a-z0-9]+)*)$"`, which
> **requires a hyphen** after the digits. Real slugs like
> `i-95-florida-exit-205ab` matched nothing, so the importer treated them as
> "not an exit page" and skipped them — silently, at a rate of hundreds.
> Now `r"-exit-([0-9]+(?:[a-z]+)?(?:-[a-z0-9]+)*)$"`, with `re.I`.
> After the fix, **0 of 19,559 sitemap URLs** were rejected.

The lesson is the same one the `logger` bug taught: a *silent* failure at
scale looks exactly like success until you check the totals. "146 stored, 0
failed" is a passing-looking line that was in fact a 6% sample.
- **`config/capabilities_plugins.yaml`** — the `exits:` block. The corridor list
  is a **seed**, not a filter: routes infer the highways they need via
  `corridors_for_route()`.
- **`tests/fixtures/exits/`** — 7 real captured pages replayed offline.

No network on any test path — a suite that quietly generated a request per run
would eventually generate one too many against a site whose own docs describe
getting demoted by a crawler.

Run it (this does hit the network, patiently):

```
.\.venv\Scripts\python.exe scripts\import_exits.py i-95        # ~15 min
.\.venv\Scripts\python.exe scripts\import_exits.py --dry-run i-95   # plan only
```

### Four bugs only the live payloads revealed

1. **OSRM sends `"off ramp"` (space)**, not `"off_ramp"` — so `is_exit` matched
   nothing and exits were caught only by accident.
2. **`"Savannah GA"` resolves to a street in Ontario, Canada** — rank 1, no
   error, ~1,500 km off. A substring guard does *not* catch it ("Savannah Gate"
   contains "Savannah"), and neither does a distance guard (950 km is
   unremarkable). The working signal is `address.state`: `"Ontario"` ≠ `"GA"`.
   Now guarded, with `Place.address` and `Place.importance` added to carry the
   evidence.
3. **A stale cache entry defeated the guard** — `cache_ttl_hours` is 720, so a
   v1 entry lacking `address`/`importance` passed silently. Bumped
   `_CACHE_VERSION` so unverifiable entries are refetched.
4. **`"rest area I-95 Georgia"` returns zero results** — Nominatim has no US
   freeway rest-area data. Must surface as a clean error, not an empty plan.

### Three more, from the exit pages (step 3)

None of these are visible from the site's documentation; all three would have
produced a silently half-empty database rather than an error.

1. **The JSON-LD `ItemList` is truncated.** I-95 exit 2 NY declares
   `"numberOfItems": 73` but lists only **50**. The `<table>` rows are the
   source of truth; the JSON-LD must never be trusted to be complete.
   (Relatedly, the sitemap's 21,109 URLs include blog posts with "exit" in the
   title — filter on `/guide/` **and** `-exit-`, not a substring match.)
2. **The editorial ♥ rides inside the table `<td>`**, appended to the name
   (`Bryant Park ♥`), not only in the prose "Worth the stop ♥:" line. Reading
   only the prose under-matches; reading only the cells leaves the heart in the
   name and every name search fails. It is read from the cell and stripped.
3. **The `places` table has no natural key.** I-95 exit 2 lists two distinct
   "76" gas stations at the same distance with the same subtype — only their
   phone numbers differ, and those aren't stored. The original
   `PRIMARY KEY (highway, state, exit_number, name)` therefore could not hold
   real data. Replaced with a surrogate key; idempotency now comes from
   `add_exit()` deleting an exit's rows before re-inserting them.

A fourth case is a **design decision rather than a bug**: exits with **0 places
are real pages** (I-90 exit 0 at Lookout Pass is a genuine interchange with
nothing beside the ramps). The parser distinguishes "no table, and the lead
says '0 places'" — a valid empty exit, worth storing, since *"there is an exit
here and nothing at it"* is information — from "no table and no stated count",
which is the signature of a markup change and raises.

### Step 4 — matching route exits to real exits (`src/llm/exit_match.py`)

The build-order table called step 4 "`match_place()` at exit coordinates".
**It is not that, and the difference is the whole problem.** `routing.match_place()`
resolves a *coordinate* onto a route — used for "stop at Disney World", where the
geocoder gives you a point. The exit data has no coordinates to give it: the
source publishes each place's **distance from the exit**, never a latitude. So
matching cannot be geometric and is done by **exit number + state**, inferred
from the route's own exit sequence.

**Why state inference is the crux.** Measured from the live sitemap: on I-95,
**36% of exit numbers appear in more than one state**, exit 7 exists in **ten**,
and the highway spans 15 states. "I-95 exit 27" names six different exits. So the
matcher picks, per highway, the single state whose stored exit-number sequence best
explains the route's observed sequence — rewarding **coverage** (how many observed
numbers it actually has) and **span fit** (how tightly the observed range sits
inside its range). Two real-data facts make this work: exit numbers ascend
monotonically within a state, and each state occupies a distinct slice of the
number space (NY 1–22, GA 1–109, VA 4–177, FL 1–380).

**It refuses to guess.** If the top two states are within 0.02, or the corridor
wasn't imported, or a route names an exit the store lacks, that exit goes to
`result.unresolved` with a reason — never a wrong match. A wrong state yields a
confidently wrong list of restaurants. Verified on **882 real I-95 exits across
15 states**: New York→New York (conf 0.99), Connecticut→Connecticut (0.98),
Georgia→Georgia (0.94), Florida→Florida (0.63 — right, lower confidence because
its huge 1–380 range overlaps others). Virginia (90/120/177) genuinely ties with
Florida and is correctly left undecided. A **single** exit number cannot
disambiguate and is refused rather than guessed.

**A latent store bug this surfaced** (fixed, regression-tested): `exits_by_number`
and `exits_between_mileposts` lowercased the **query** state but compared it to the
stored title-cased value, so *every state-filtered query returned nothing*. Inside
step 4 that reads as "this corridor has no exits" rather than "this query is
broken". Fixed with `LOWER(state) = ?`; the stored value stays title-cased because
it is part of `exit_key` and is what gets displayed.

### Step 5 — the plan as a document, and the cursor that moves (`src/llm/trip_plan.py`)

Implements `notes/trip_plan_data_model.md`. 69 tests, no network.

**The claim it delivers:** the four events that break a generate-once planner — a
storm closes the highway, the ship re-docks in a different port, you slept late, the
kids need a bathroom — are all *the same operation*. Verified end to end: losing
three hours to a storm moved the cursor from Baltimore to Wilmington (39.75, -74.95),
cut remaining driving 10h → 7.5h, and flipped the passed "Fuel" stop into *needs a
decision* while "Lunch" stayed ahead — with the route object **byte-identical
throughout**, and offset, day, note and stale stops all surviving a full database
close/reopen.

**A route is stable; a cursor moves.** `RouteCursor.offset_s` — not a coordinate,
not a day index — is the source of truth, because a day index is a *label* over a
range of offsets and labels get re-cut when the boundaries move.
`rebase_after_origin_change()` keeps the past rather than re-deriving from the new
origin, which is what stops a re-dock from discarding the drive already completed.

**A day is a window, not a list.** `PlanDay` stores `(start_offset_s, end_offset_s)`
and derives everything else, and stores **only two of** `{start_at, max_drive_s,
end_at}` — the third is `DayWindow`'s to derive. Storing all three creates a second
source of truth that can disagree with the first, invisibly, until a day renders
three hours short.

**Traps handled deliberately:**
- `advance_cursor()` **clamps to the route** — an offset past the end becomes the
  end, because a cursor beyond the route has no position and every answer derived
  from it is nonsense (the same trap as `point_at` clamping a far-future point back
  to the origin).
- `remaining_miles()` **falls back to a duration ratio** when steps carry no
  coordinates (`overview=false`), and `remaining_is_exact()` says so. Returning
  `0.0` there would read as *"you have arrived"* — the most dangerous answer the
  method could give.
- `PlanDay.contains()` is half-open `[start, end)` except on the last day, so a stop
  on a day boundary belongs to one day and not two; otherwise a midnight stop
  renders twice and per-day totals disagree with the trip total.
- `detour_s=None` ("not costed") and `0.0` ("on the way") stay distinct.
- An unreadable row is logged and treated as absent; a plan written by a **newer**
  version is refused rather than misparsed, because a misparsed plan places the
  traveller on the wrong road.

### Step 6 — the plan rendered, and the wire-up that stopped it lying (`src/llm/plan_render.py`)

45 tests in `tests/test_plan_render.py`, 20 in `tests/test_vacation_planner.py`. No network.

**The claim it delivers:** every cell of the day table is *derived from the route
timeline*, never re-summarised — so it cannot drift from the plan the traveller is
looking at. And **a day's miles must sum to the route's miles**, which is now a
pinned invariant rather than a hope (`TestDistanceIsConserved`).

```
| Date | Leave | From | Status | To | Drive | Finish | Notes |
|---|---|---|---|---|---|---|---|
| 2027-01-10 | 08:00 | Baltimore | current | seg22 | 6.0h (360 mi) | 16:00 |  |
| 2027-01-11 | 08:00 | seg22 | planned | Savannah | 4.0h (240 mi) | 16:00 |  |
```

**`day_window.py` is now actually called.** `derive_days()` hands each day its wheel
seconds and its stops, takes back an `end_at`, and writes the clock on — so a 45-minute
lunch pushes the finish out by 45 minutes instead of being silently absorbed.

**Two-of-three is respected.** A stored `start_at`/`end_at` is derived *against*, not
overwritten, so a hand-set correction survives a re-render. Deriving twice is stable.

**Status is derived, never stored.** `planned`/`current`/`done` comes from the cursor
at render time, so the table cannot disagree with where the traveller actually is.

**Two real bugs found and fixed here**, both from the same root cause:
- `Route.with_offsets()` accumulates `cum_*` **before** assigning, so a step's
  cumulative time marks its **end** while `RouteStep.lat/lon` is its **start**.
  Measuring a day's span as `[cum, cum + duration]` dropped one step at the head of
  every window: 8 hours of a 10-hour route reported **420 mi instead of 480 mi**,
  while looking entirely plausible. Fixed by measuring `[cum - duration, cum]`.
- The same off-by-one made `TripPlan.remaining_miles()` report **585 of 600 miles**
  remaining at the *start* of the trip. Now measured by summing step overlaps, with
  a test asserting `travelled + remaining == total` at seven cursor positions.

**The planner is wired up.** `_split_route_into_days()` now builds a real `TripPlan`,
calls `derive_days()`, and projects the days back into the summary dict — so the
summary and the table read off the same partition and cannot disagree. New
`get_table` action renders the table (and degrades to plain lines when there is no
measured route, rather than erroring).

**Not fixed at the source:** `routing.py` is left as it is. 118 routing tests depend
on current behaviour, and a fix needs its own audit of every `distance_at()`/`point_at()`
caller. Worked around in `plan_render` and `trip_plan`; recorded in
`memories/repo/routing-with-offsets-cumulative-semantics.md`.

### Two more bugs found by *running* it (2026-10-03, post-wiring)

Both were found by doing the thing the test guide asks a human to do — checking
the arithmetic on a rendered row — not by reading the code or running the suite.
Worth remembering: **3435 tests passed while both of these were live.**

1. **A one-hour drive finished at 16:00.** `derive_days()` fell through to
   `DayWindow.propose()` when a day carried no override, and `propose()`
   *deliberately ignores wheel time* — it builds a day's shape from config,
   because it exists to **offer** a day to someone who hasn't chosen one yet.
   But a route had already measured the leg. So a 40-mile leg rendered
   "Leave 08:00 … Finish 16:00". Every number was defensible; all of them were
   about a different day than the one being driven. The worst kind of bug: it
   reads as *generous* rather than wrong, and it teaches the reader to distrust
   the whole table. Fixed by passing the measured `wheel_s` to `derive()` and
   deriving the finish. Now `finish == depart + wheel + stops` always, pinned by
   `TestFinishTimeIsArithmetic`.
2. **`"Richmond VA"` planned 0 miles.** Nominatim's rank-1 answer is
   *"Richmond Vale, New South Wales, Australia"* — and it returns only **two**
   candidates, neither in Virginia, so scanning deeper cannot fix it. The
   existing `_plausible_match` guard correctly rejected it (same class as the
   old Savannah→Ontario bug), but the trip was then abandoned entirely and the
   user got a confusing "0 miles". Fixed with a retry ladder: full query →
   scan candidates → **strip the region token and scan again**. Bare `"Richmond"`
   returns Virginia at rank 0. The region check is **never** dropped — every
   candidate is still judged against the *original* query, which is what stops
   the retry from reintroducing the Savannah bug.

   ⚠️ `_strip_region` excludes `St`/`Rd`/`Ave`/compass points, because they are
   two letters and therefore look like state codes — stripping one turns
   `"123 Main St"` into `"123 Main"`. The asymmetry is deliberate: failing to
   strip a region costs one retry, wrongly stripping one corrupts the query.

3. **`Skill road_trip_planner failed: name 'logger' is not defined`** — the
   reported symptom, and **not in the road-trip code at all**.
   `src/plugins/skills/base.py` referenced a `logger` it never imported, on the
   **success** path of `execute_from_query()` (the default plugin-first entry
   point `main.py:2013` calls for every skill without its own override). Three
   things made this survive since the file was created (`ed8a6f1`):
   - The crash was **after** the plan was already computed, so every number was
     correct; only the logging failed.
   - The `NameError` escaped the `try`, then the `except` handler raised the
     **same** `NameError` from `logger.warning`, masking the original.
   - **3441 tests passed throughout** — the bug lived one level above every
     skill test, and nothing tested `execute_from_query` at all.

   Now covered by `tests/test_skill_base.py` (9 tests; removing the logger
   fails 7 of them). Generalisable lesson: *a shared base-class path that
   `main.py` calls but no test touches is invisible* — when a skill fails
   mysteriously in the app but passes everything, suspect the base class.

### Tasks 1 & 2 — the two "code first, LLM backed up" fixes (2026-10-03)

These came from the user reporting a specific wrong render and then a
specific architectural objection. Both are worth recording because the
*reasoning* is reusable, not just the diff.

#### Why code-first is a necessity here, not a preference

The target is the user's own machine — a model that fits in **8–12 GB**. A
model that size has no reliable knowledge of individual hotels, campgrounds,
restaurants or attractions, and certainly nothing up to date. So the split is
forced:

| Layer | Owns | Why it cannot be the LLM |
|---|---|---|
| **CODE** | distance, duration, departure/arrival, rest stops, day boundaries, whether the destination is already a hotel | verifiable against a road network, and either exactly right or visibly wrong |
| **LLM** | prose, narrative, taste, ranking what to offer | judgement is the thing it is actually good at |

An LLM asked for a hotel name on that hardware produces a *confident specific
fiction*. Worse than "no hotel", because it looks checkable. The rule this
project now follows: **if CODE can know a fact, CODE supplies it and the LLM
is not asked.**

#### Task 1 — stops must exist *before* the clock is derived

The user's report was arithmetic: *"Driving time = 1h 1m / Depart 8am, arrive
9am calculation correct / 30 minute rest = 1h 31m. calculation incorrect."*

The rest stop was real and displayed, and the arrival time ignored it. Two
facts, one row, mutually exclusive. The cause was **ordering**: `derive_days`
ran on a day whose `stops` list was still empty, and the merge attached the
stops afterwards. A dict-based stop has no place in `DayWindow`'s arithmetic,
so a dict stop could only ever be *described*, never *counted*.

Fix: `_plan_stops_for_leg()` returns real `PlanStop` objects, and they are
attached to `day.stops` **before** `derive_days()`. Verified live on a 813-mile
Scranton → Savannah run:

```
Day 1:  08:00 -> 16:45   driving 8.0h   elapsed 8h 45m
          Break at 2h 30m (15m); Break at 5h — Capital Beltway (15m); Break at 7h 30m (15m)
          CHECK wall=525  drive+dwell=525  OK
Day 2:  08:00 -> 16:20   driving 7.6h   elapsed 8h 21m
          CHECK wall=500  drive+dwell=501  OK
```

Also added: `elapsed_time` per day, and `source="derived"` / `source="suggested"`
provenance on every stop so an automatic break is never presented as something
the traveller chose.

#### The bug the tests could not see ⚠️

After task 1 the arithmetic was correct but *every break was at the origin* —
three stops all labelled `"Break at 0m"`, and **day 2 had no breaks at all**.

`RouteService.suggest_breaks` publishes `at_s` / `where` / `nearby_exits` /
`point`. The reader in `_plan_stops_for_leg` was written against `offset_s` /
`lat` / `lon` / `exits` — names that exist **nowhere in `routing.py`**. So
`item.get("offset_s", 0.0)` returned `0.0` for every break, and the
`at_s < start_s` window guard then discarded every break on day 2 onwards.

Dwell totals stayed correct, which is exactly why **every test passed**. The
positions were nonsense and nothing could see it.

The aggravating factor: `tests/test_planner_config.py`'s `_StubRouting` stubbed
`suggest_breaks` with **the same wrong keys**. The stub and the reader agreed
with each other and disagreed with reality. *A stub that invents a shape hides
precisely the class of bug it exists to catch.*

Fixed both sides: the reader now matches the real contract, the stub publishes
the real shape, and `TestBreakContractMatchesTheRealProvider` calls the **real**
`RouteService` so no stub can redefine the contract again. Reintroducing the bug
makes 3 of those 4 tests fail.

#### Task 2 — "is the destination already somewhere to stay?"

`Place.is_lodging` is a new property backed by a new field. The OSM `element`
(`hotel`, `motel`, `camp_site`, `guest_house`, …) is now captured verbatim as
`Place.place_class`, because `_classify()` *deliberately* collapses hotel /
motel / hostel / camp_site into `"poi"` — a good generalisation that destroys
the one distinction this feature needs. Caching version bumped 2 → 3 so stale
entries cannot deserialize with `place_class=""` and report a real hotel as
not-lodging.

Verified live:

```
Hilton Washington DC Capitol Hill   class='hotel'         lodging=True
Disneyland                          class='theme_park'    lodging=False
Scranton                            class='administrative' lodging=False
Cape Cod National Seashore          class='nature_reserve' lodging=False
```

When `destination_is_lodging` is true the LLM's `hotel_suggestions` are
**dropped**, not annotated — going *to* a hotel and being offered a different
one answers a question nobody asked. The prompt is given the same fact so it
does not have to be argued out of it.

#### The rule I removed, and why ⚠️

The first version also suppressed hotels whenever `has_overnight` was false —
"a one-day trip has no night away". That was **wrong, in the same way the
fabrication was wrong**, and live testing is the only thing that showed it:

```
destination: Philadelphia, PA   (124.8 mi, 2h 28m)
   has_overnight: False
   is_lodging:   False
   hotels offered: []      <- suppressed a hotel for a trip that needs one
```

This plan covers the **driving legs**, not the **visit**. A 2h28m drive to
Philadelphia is one day of driving and can easily be the first leg of a week
away. Reading a night away out of the leg count suppressed hotels for exactly
the trips that need them.

`has_overnight` is still reported — it is honest, useful data about the drive.
It simply no longer gates the hotel. The test that asserted the old rule was
**replaced, not deleted**, and its docstring records what the rule got wrong;
`test_a_short_drive_does_not_suppress_a_needed_hotel` now asserts the opposite.

#### The stops are now visible, not merely counted

A follow-on from task 1: the row said `08:00 → 16:45` with 45 minutes of
breaks inside it and gave **no way to see what they were**. The dwell time is
in the Finish column whether or not the reader can see its cause, so the row
was arithmetically fine and practically unreadable — the same trap that let the
missing-rest-stop bug survive. `_stop_summary()` now puts the stops in the
Notes column, ordered by position (not insertion order), with dwell and exit
reference, and `test_the_notes_everywhere_total_equals_the_row_arithmetic`
asserts the cross-field invariant `leave + driving + stops == finish`.

### Testing it by hand

**`notes/road_trip_human_test_guide.md`** — five stages, ~12 minutes, no
taxing. Stage 1 short hop, Stage 2 the state-line crossing (the Richmond
regression), Stage 3 two-day split, Stage 4 the exit import (optional, slow,
third-party). Each stage says what to look at and why.

---

## 2. Vacation planner (orchestrator) — status

This layer is essentially **unchanged** by the road-trip work. It is the
state machine described in §2 above, and it still works as described — but it
delegates road-trip planning to a skill that is still LLM-authored prose.

### Complete ✅ (~126 tests: 96 planner + 30 config)

- Phase machine (`_determine_phase()`) as a pure function of persisted data
- SQLite persistence (`data/trips.db`), one active trip by design
- Config plumbing, incl. the deliberate empty-vs-junk offset distinction
- LLM trip extraction, itinerary generation, booking-completion classifier
  (conservatively biased toward NO — *"a false YES hides remaining work"*)
- Email-search path, calendar + todo artifact creation
- Check-in scheduling and firing (`main.py:2201-2248`)
- Tool-safety invariant: orchestrator LLM calls run with `tools=[]`, pinned by
  tests
- Source-backed excursion discovery for named ports/destinations, persisted
  keep/discard/defer/reinstate decisions, port-window feasibility, and
  Leaflet map pins

### Not done ❌

- **ACTIVE and POST_TRIP phases** — no handlers; `status` is never set to
  anything but `"active"`, so a trip never retires.
- **BOOKING does no booking** — a single-wait state. `Trip.bookings` is never
  populated.
- **PREPARATION routing is substring matching** (`planner.py:1082-1116`), not
  semantic: *"let's pack the car"* hits packing; *"what's left in the route"*
  hits road-trip.
- **Vendor booking remains missing** — excursion discovery can search and rank
  sourced candidates, but cruise-line, resort, Viator, taxi, rental, and
  independent transport offers are not integrated or compared automatically.
- **Flights do not exist.** `flight_planner` is a separate skill the
  orchestrator never calls; it too invents flights via LLM or a template with
  fake "Major Carrier" fares.
- **`docs/ORCHESTRATOR-DESIGN.md` §7 overstates reality** — trust this file.

### The real external data paths

⚠️ *(updated 2026-10-03 — this list was currency + weather only, written when
routing was not yet called.)*

1. **Routing** — OSRM `/route`, live, no key. Every distance and driving time in
   a road trip comes from here.
2. **Geocoding** — Nominatim (+Open-Meteo failover), 1 req/s, month-long cache.
3. **Highway exits** — pit-stop-app.com, imported once into `data/exits.db` and
   read locally thereafter.
4. **Currency** — `road_trip_planner._localise_costs` makes a direct, non-LLM
   call, recording rate/date/age and skipping conversion when the rate is
   unknown, so *"price unknown"* never becomes a confident `0.00`.
5. **Weather** — Open-Meteo.

Only the LLM's *judgement* (hotels, taste, phrasing) is ungrounded, and it is
explicitly barred from contributing distance or time.

---

## TL;DR

- **Road trip planner:** routing, geocoding, exit import, exit→place matching,
  the timing model (`day_window`), day splitting, and table rendering are all
  **built, wired, and tested** (3435 passing). Distances and times are measured;
  the LLM's numbers are discarded; every table cell is derived from the route.
- **Still missing:** **persistence** (nothing calls `TripPlanStore` — a plan
  dies with the process), **stop ordering** (days are cut at a fixed cap, no
  TSP), and **exits→places not yet attached to a day's stops** in the planner.
  Flights do not exist at all.
- **Vacation planner:** state machine, storage, and conversation flow are
  **solid and well-tested**, and unchanged.
- **ORS:** never called; OSRM does everything needed. A key buys isochrones and
  POIs, not better routes.
- **The next step** is calling `TripPlanStore` from the planner (so a plan
  survives a restart and the cursor can be advanced mid-trip) — step 7 above.
- **Full suite: 3435 passing.** Fixtures are committed and replay offline, so a
  provider drifting upstream shows up as a fixture diff rather than a surprise
  in production.

<!-- Legacy raw notes retained below for reference; see section above for the
     evaluated comparison. Delete when no longer needed.

GasBuddy API
1
2
3
GasBuddy · GitHub
https://github.com/gas-buddy/
I scraped GasBuddy so I know how much my neighborhood gas prices …
https://www.reddit.com/r/homeassistant/comments/xaairs/i_scraped_gasbuddy_so_i_know_how_much_my/
GitHub - hasilon88/GasBuddy-Gas-Price-API: A gas prices API.
https://github.com/hasilon88/GasBuddy-Gas-Price-API
GasBuddy is a popular platform that provides real-time gas prices and other related information. Although GasBuddy does not officially offer a public API, there are ways to access its data through web scraping or using its GraphQL endpoint.

Using GraphQL Endpoint

GasBuddy's GraphQL endpoint is not protected and can be used to fetch gas price information. Here is an example of how to use the GraphQL endpoint to get gas prices for a specific location:

import requests

url = "https://www.gasbuddy.com/graphql"
headers = {
"Content-Type": "application/json"
}
payload = {
"operationName": "LocationBySearchTerm",
"variables": {
"fuel": 1, # 1 for regular, 2 for midgrade, 3 for premium, 4 for diesel
"maxAge": 0,
"search": "YOUR_ZIP_CODE"
},
"query": """
query LocationBySearchTerm($search: String) {
locationBySearchTerm(search: $search) {
trends {
areaName
country
today
todayLow
}
}
}
"""
}

response = requests.post(url, json=payload, headers=headers)
data = response.json()

print("Lowest Gas Price:", data["data"]["locationBySearchTerm"]["trends"][0]["todayLow"])
print("Average Gas Price:", data["data"]["locationBySearchTerm"]["trends"][0]["today"])

-->

















