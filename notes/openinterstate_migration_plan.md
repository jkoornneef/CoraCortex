# OpenInterstate migration — implementation plan

Status: **IMPLEMENTED — all rollout steps 1–8 done (2026-10-20/23); this
plan is the record.** Decisions D1–D6 in §11; build notes in §13–§20.
Open follow-ups (flagged, not blocking): day-budget detour charging (§18),
geoBoundaries exact licence line confirmation (D2), historical notes that
mention now-deleted components (`vacation_planner_overview`,
`road_trip_llm_handoff_flow`, `docs/routing/RECON.md`) — left as-is
deliberately; they read as history. The 10-exit field verification against
Google Maps / Street View (results below and in project memory) remains
the ground truth for both data sources.

Companions: `notes/trip_plan_data_model.md` (what a plan stores),
`notes/road_trip_llm_handoff_flow.md` (how plans are discussed). This note says
*where the exit/place facts come from* after the switch.

---

## Goal

Replace the pit-stop-app.com **corridor crawl** as the primary exit/place corpus
with the OpenInterstate static releases; keep OSRM/ORS for point-to-point
routing and Nominatim/open-meteo for endpoint geocoding; add **lazy per-exit
pit-stop enrichment** (cached, drive-distance-filtered) for the handful of exits
an itinerary actually touches.

Two problems this solves, both documented in the current code:

1. The crawl itself — 19.5k pages at 1 req/s, with all the politeness,
   checkpoint and 404-drift machinery in `scripts/import_exits.py` that exists
   only because the source is HTML. Only I-95 is imported today
   (`data/exits.db`, 883 exits / 41k places); every other corridor plans with
   **no exit advice at all**.
2. The coordinate-less join — `road_trip_planner.py:2773` states "neither side
   of this join has coordinates" and documents a prior silent total failure of
   a haversine attempt. Exit matching is a 423-line state-inference heuristic
   (`exit_match.py`) papering over pit-stop publishing distance-from-ramp
   instead of latitude/longitude.

## Non-goals

- Replacing OSRM/ORS. OpenInterstate ships data, not a router; nothing in it
  answers origin→destination with alternatives, via points or a step timeline.
- Replacing Nominatim/open-meteo endpoint geocoding ("Baltimore" → coords).
  There is no gazetteer in the release.
- Reverse geocoding (currently dead code in production anyway —
  `GeoService.reverse()` has no production caller).
- `osrm_snap_hints.csv` (build machinery, 39.6 MB — skip).
- Parquet/GeoParquet (schema page says it will follow later; CSV is fine).

## Ground truth that shapes every decision here

Field-verified 2026-10-20 (user, Maps + Street View, 10 I-95 exits):

| Finding | Consequence for this plan |
|---|---|
| pit-stop attractions were 4–16 mi from the named exit in 4 of 5 checks (Sebastian Inlet 16 mi, Canaveral Seashore 16 mi, Staten Island museums 8–15 mi across water, Rowley MA cluster 4–5 mi the wrong way) | pit-stop "attraction" category must never surface unfiltered; enrichment gets a hard drive-distance filter |
| pit-stop padded across cloverleaves (Florence SC: places only reachable via I-20; Chesterfield VA: InTown 2 mi via exit 288) | OpenInterstate `reachability.route_duration_s` (real OSRM time *from the ramp node*) is the closeness price; flat "distance from exit" cannot express interchange topology |
| OpenInterstate zeros were honest (Rowley correctly empty) | "Nothing at this exit" is a trustworthy planner answer; no fallback needed to pad zeros |
| OpenInterstate real gaps: missed BP at FL 244, 4 fuel stations near NJ 70 | enrichment still worth it for fuel/food/lodging completeness |
| OpenInterstate duplicate-link inflation at urban exits (JAX: "Chipotle" ×8, cluster itself real) | import-time dedup rule required (§2) |
| Border exit ambiguity (SC exit 1A vs NC Rowland) | coordinates, not exit numbers or state, disambiguate; state is still needed for the pit-stop enrichment URL and is derived once at import (§2) |
| Both sources agree where data is real (Houlton ME: Irving, Tim Hortons, Ivey's) | core food/fuel/lodging is trustworthy in both; the switch is safe |

## Data on disk (already downloaded)

```
L:\CoraCortex\InterstateData\
├── download_source_location.txt
├── openinterstate-release-2026-07-13-gha-33.tar\release-2026-07-13-gha-33\
│   ├── csv\{corridors,corridor_exits,places,exit_place_links,...}.csv
│   ├── manifest.json, checksums.txt, source_lineage.json
│   └── gpx\, examples\            (not needed at runtime)
└── openinterstate-reachability-score-20260715-1351876\
    ├── reachability.csv           (23 MB, 285,402 exit↔place OSRM pairs)
    └── osrm_snap_hints.csv        (skip)
```

Release IDs: `release-2026-07-13-gha-33` (core), `score-20260715-1351876`
(reachability). Both ODbL, derived from the same Geofabrik US PBF as
pit-stop's data — same provenance, cleaner pipe.

Scale: 643 directional corridors / 219 interstates, 95,422 exits, 133,613
places, 708,711 links, 285,402 reachability rows.

---

## Architecture overview

```
  OpenInterstate CSVs                 pit-stop (lazy, per exit only)
  ┌─────────────────────┐             ┌──────────────────────────────┐
  │ corridor_exits      │             │ /guide/i-95-va-exit-62      │
  │ places              │  enrichment │  (URL from state+number)    │
  │ exit_place_links    │◀──filter────│  1 req/s, cached, itinerary │
  │ reachability        │  (~8 min)   │  exits only, never crawl    │
  └─────────┬───────────┘             └──────────────┬───────────────┘
            │  scripts/import_openinterstate.py      │ enrich_exits()
            ▼                                        ▼
        ┌────────────────────────────────────────────────┐
        │  data/interstates.db  (SQLite, single store)   │
        │  exits (coords, direction, state, seq)         │
        │  places (coords, source=openinterstate|pitstop)│
        │  links (distance_m, rank)  reachability        │
        │  corpus (per-interstate status + enrichment)   │
        └────────────────────┬───────────────────────────┘
                             │  ExitStore API (evolved, same call sites)
                             ▼
        OSRM route (unchanged) ──projection──▶ exits the route passes
                             │
                             ▼
        places ranked by reachability score / link rank / enrichment ♥
                             │
                             ▼
        PlanStop.detour_s finally populated (dormant field, trip_plan.py:177)
```

Routing (OSRM/ORS) and endpoint geocoding (Nominatim) are untouched: they feed
the route; the store answers "what is beside it".

---

## 1. Storage — `data/interstates.db` (new file)

A **new database**, not a migration of `data/exits.db`. Rationale: the old file
is a pit-stop crawl artifact (I-95 only, no coordinates, different identity
model); keeping it until the cutover keeps enrichment caches and test fixtures
alive, then it goes. The existing `ExitStore` class in `src/llm/exits.py` is
evolved in place (same module, same singleton pattern) so call sites in
`road_trip_planner.py`, `place_ranking.py`, `place_quality.py`,
`stay_proposals.py`, `route_places.py` keep their import paths.

### Tables

```sql
-- One row per (physical ramp node × directional corridor membership).
-- ⚠️ Corrected during implementation: exit_id alone is NOT unique — the
-- release carries 95,422 membership rows over only 42,797 unique nodes
-- (ramps shared by both carriageways, I-10/I-405 concurrencies). The
-- primary key is (exit_id, corridor_id); a stale single-column-PK build
-- file is refused at open (ExitDataError "stale interstate schema").
CREATE TABLE exits (
    exit_id         TEXT NOT NULL,       -- 'node/338162665' (OSM id)
    corridor_id     INTEGER NOT NULL,
    highway         TEXT NOT NULL,       -- canonical 'i-95'
    direction_code  TEXT NOT NULL,       -- 'north'|'south'|'east'|'west'
    sequence_index  INTEGER NOT NULL,
    exit_number     TEXT NOT NULL,       -- '' allowed (schema says may be empty)
    exit_name       TEXT NOT NULL DEFAULT '',
    lat             REAL NOT NULL,
    lon             REAL NOT NULL,
    state           TEXT NOT NULL DEFAULT '',   -- derived once at import (§2)
    -- Synthetic milepost: cumulative metres along the directional corridor
    -- from its first exit, / 1609.34. Keeps exits_between_mileposts() and the
    -- planner's range queries working; NOT an official state milepost.
    milepost        REAL,
    imported_at     TEXT NOT NULL,
    PRIMARY KEY (exit_id, corridor_id)
);
CREATE INDEX IF NOT EXISTS idx_exits_node ON exits (exit_id);  -- places join

CREATE TABLE places (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    exit_id       TEXT NOT NULL,           -- FK exits.exit_id
    place_id      TEXT NOT NULL DEFAULT '',-- OpenI 'node/…' or pit-stop ''
    source        TEXT NOT NULL,           -- 'openinterstate' | 'pitstop'
    name          TEXT NOT NULL,
    category      TEXT NOT NULL,           -- canonical (§7 mapping)
    raw_category  TEXT NOT NULL DEFAULT '',
    subtype       TEXT NOT NULL DEFAULT '',
    brand         TEXT NOT NULL DEFAULT '',
    lat           REAL,                    -- NULL for pit-stop rows pre-filter
    lon           REAL,
    distance_m    REAL,                    -- from exit (link table) / NULL pit-stop
    rank          INTEGER,                 -- OpenI proximity rank / NULL pit-stop
    at_exit       INTEGER NOT NULL DEFAULT 0,
    editorial     INTEGER NOT NULL DEFAULT 0,   -- pit-stop ♥ only
    has_phone     INTEGER NOT NULL DEFAULT 0,
    osm_id        TEXT NOT NULL DEFAULT '',
    url           TEXT NOT NULL DEFAULT ''
);
CREATE INDEX idx_places_exit ON places (exit_id);
CREATE INDEX idx_places_cat  ON places (category, exit_id);

CREATE TABLE reachability (
    exit_id      TEXT NOT NULL,
    place_id     TEXT NOT NULL,
    route_distance_m INTEGER,
    route_duration_s INTEGER,
    reachable    INTEGER NOT NULL,
    score        REAL,
    confidence   REAL,
    PRIMARY KEY (exit_id, place_id)
);

CREATE TABLE corpus (
    highway       TEXT PRIMARY KEY,        -- 'i-95'
    status        TEXT NOT NULL,           -- pending | complete | failed
    corridors     INTEGER NOT NULL DEFAULT 0,
    exits         INTEGER NOT NULL DEFAULT 0,
    places        INTEGER NOT NULL DEFAULT 0,
    release_id    TEXT NOT NULL DEFAULT '',-- 'release-2026-07-13-gha-33'
    score_id      TEXT NOT NULL DEFAULT '',-- 'score-20260715-1351876'
    updated_at    TEXT NOT NULL
);

CREATE TABLE enrichment (                  -- pit-stop lazy fetch state
    exit_id     TEXT NOT NULL,
    highway     TEXT NOT NULL,             -- one node can have two pit URLs
    status      TEXT NOT NULL,             -- 'pending'|'fetched'|'absent'|'failed'
    fetched_at  TEXT,
    page_url    TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (exit_id, highway)
);
```

### Identity and key changes

- `exit_key` as `highway|state|number` dies as the primary identity; `exit_id`
  (OSM node id) is stable and unique. The old `Exit` dataclass gains
  `exit_id`, `direction_code`, `lat`, `lon`; `state` stays (derived).
- `Exit.key` becomes the `exit_id`. Places carry `exit_id` directly.
- Dedup across directions is **not** done at storage (both ramps are real);
  the route projection filters to the carriageway the route actually travels
  via `direction_code` vs route heading (§4).

### Config knob

`exits.data_file` in `ExitsConfig` (`src/config.py`) changes default to
`./data/interstates.db`. The old path stays configurable during transition.

## 2. Importer — `scripts/import_openinterstate.py` (new)

Replaces the crawl for the bulk corpus. One run loads everything; no rate
limit (local files), no resumability needed (bulk load is seconds-to-a-minute).

Steps, in order:

1. **Verify** — read `manifest.json` + `checksums.txt`; refuse to import a
   directory whose CSV sha256s do not match. Record `release_id`/`score_id`
   into `corpus`.
2. **Corridors** — load `corridors.csv`, keep `interstate_name` matching
   `^I-` (interstates only; US/CA routes are out of scope by user decision —
   `normalise_highway` still parses them, but the store will simply not have
   them; callers already treat a missing corridor as normal).
3. **Exits** — load `corridor_exits.csv` for those corridors.
   - `direction_code` from the parent corridor.
   - **State derivation (once, at import):** point-in-polygon against a
     bundled low-resolution US states boundary (D2). Source:
     **geoBoundaries gbOpen USA ADM1 simplified**
     ([wmgeolab/geoBoundaries](https://www.geoboundaries.org/),
     `geoBoundaries-USA-ADM1_simplified.geojson`, small enough to live under
     `data/geo/`). Also bundle the CAN ADM1 sibling (same project, same
     licence family) so a trip that *starts* in Canada still gets provinces
     for endpoint labelling — US interstate exits never fall in it.
     Pure-Python ray casting; no runtime network. Fallback for a point that
     misses every polygon (coastal snapping): nearest polygon centroid.
     This is the only state source — there is no state column in the
     release. Needed for (a) human-readable labels, (b) the pit-stop
     enrichment URL slug (§6).
   - **Attribution (D2):** geoBoundaries is CC-BY-4.0 — attribution is
     required. Bundle `data/geo/ATTRIBUTION.md` listing geoBoundaries
     (cc-by-4.0, wmgeolab.org), OpenStreetMap/ODbL (OpenInterstate), and —
     for the CAN file — the Statistics Canada / Open Government Licence
     Canada notice. Surface the combined string in one code constant
     (`src/llm/attribution.py` or a constant in `exits.py`) consumed by
     `stay_proposals` / plan footer, same place the ODbL posture already
     lives (`exits.py` docstring). Confirm the exact licence line on the
     geoBoundaries release page before first ship.
   - **Synthetic milepost:** for each corridor, walk exits in
     `sequence_index` order, accumulate haversine distance between consecutive
     exits (the true corridor polyline is in `corridor_edges`/`corridors`
     geometry if exactness is ever needed; consecutive-exit haversine is
     within a few percent and monotonic, which is what the planner's range
     queries actually require). Divide metres by 1609.34 → milepost. Document
     in the column comment that this is not a state milepost.
4. **Places + links** — stream `exit_place_links.csv` then `places.csv`.
   - **Dedup rule (required — field-verified inflation):** within one exit,
     collapse rows where `display_name` casefolded + whitespace-normalized is
     equal **and the canonical category matches** AND the two places are
     within 150 m of each other; keep the best (lowest) `rank`. This removes
     the JAX "Chipotle ×8" pattern while preserving genuinely distinct
     same-brand locations and a park + restaurant that happen to share a
     name. Real-run impact: 708,711 links → 291,028 place rows (417,579
     collapsed, 104 over-cap) — most source links are duplicate OSM tagging
     of the same POI; spot checks confirm the collapse is correct (JAX 363:
     378 raw → 42 kept, Chipotle 8 → 2 vs field truth 1).
   - Category mapping per §7. Geometry parsed from `geometry_geojson` → lat/lon
     columns.
   - `max_places_per_exit` (existing config, default 120) applied after dedup
     by rank order.
5. **Reachability** — bulk-load `reachability.csv` (285k rows; ~30 MB in
   SQLite, fine). Load the whole file, not per-highway: joins are by exit_id
   and the table is small.
6. **Corpus** — mark each interstate `complete` only when both its directional
   corridors fully imported.

CLI:

```powershell
.\.venv\Scripts\python.exe scripts\import_openinterstate.py `
    --core-dir "L:\CoraCortex\InterstateData\openinterstate-release-2026-07-13-gha-33.tar\release-2026-07-13-gha-33" `
    --reachability-dir "L:\CoraCortex\InterstateData\openinterstate-reachability-score-20260715-1351876" `
    [--highway i-95 i-80]   # default: all interstates in the release
```

Idempotent: re-running with a newer release replaces rows per highway
transactionally (same replace-not-merge semantics `add_exit` uses today, so a
closed restaurant disappears).

## 3. Read path — `src/llm/exits.py` (evolved in place)

`ExitStore` keeps its class, lock pattern, and the "missing corridor is not an
error" discipline. API changes:

| Method | Fate |
|---|---|
| `exits_between_mileposts(highway, low, high, state=)` | **kept**, now direction-aware (new optional `direction_code=` kwarg; synthetic milepost) |
| `exits_by_number` | kept for number-based UI questions; callers must pass direction or accept both |
| `find_corridor(highway)` | kept, gains `direction_code=` filter |
| `search_places` | kept for name lookups |
| `exits_along_route(route, **, corridors=None)` | **new** — the planner's real query (§4) |
| `places_for_exit(exit_id, **, category=, source=, max_detour_s=None)` | **new** — merged sources + drive-distance filter (§5, §6) |
| `detour_s_for(exit_id, place_id)` | **new** — reachability lookup; `None` = unscored, never `0` |
| `record_status` / `have_corridor` / `missing_corridors` | kept (corpus semantics unchanged) |

`get_store()`/`set_store()` singletons stay. `corridors_for_route()` stays
as-is (OSRM step refs → canonical highways — it never depended on pit-stop).

`ExitPlace` dataclass gains `lat`, `lon`, `distance_m`, `rank`, `source`,
`reachability_s` (all optional; pit-stop rows may have NULL coords until we
choose to geocode — we do **not** geocode them; the distance filter uses
pit-stop's `distance_mi` when coords are absent, with a wider threshold —
see §6).

## 4. Route → exit join — retire `exit_match.py` state inference

The join the planner needs becomes:

```python
exits = store.exits_along_route(route, corridors=corridors_for_route(route.steps))
```

Implementation inside `exits_along_route`:

1. Resolve each highway to its directional corridor whose `direction_code`
   matches the route's travel heading at the steps carrying that `ref`
   (heading from consecutive step positions — already available on
   `RouteStep.lat/lon`). One-way interstates and unsigned carriageways: if
   heading is ambiguous, take both directions and let the projection drop
   the wrong-side ramps (they sit farther from the route centreline).
2. For each exit on those corridors, `route.offset_of(exit.lat, exit.lon,
   max_detour_m=150.0)` (ramp nodes sit just off the carriageway; 150 m
   absorbs ramp geometry without pulling in the parallel frontage road).
   `None` → the route does not pass this exit; drop.
3. Return `[Exit]` sorted by `offset_s`, each also carrying the projected
   `(offset_s, detour_m)` so the planner can place it in the day timeline
   without re-projecting.

`exit_match.py`'s `MatchExits` / state-inference scoring is **deleted**, not
flagged — per house rules no backwards-compat shim. Its remaining helpers worth
keeping (`_lead_number`) move into `exits.py` if still used by number lookups.
The overnight-boundary labelling at `road_trip_planner.py:2773` switches from
"nearest exit *number*" to "nearest projected exit" — strictly stronger, and
the docstring there (which documents the coordinate-less failure) gets
rewritten to describe the projection.

Tests `tests/test_exit_match.py` (if present) and any fixtures asserting
state-inference behaviour are replaced by projection fixtures.

## 5. Detour costing — activate the dormant field

This is the payoff feature that was built and never wired (`PlanStop.detour_s`,
`GeoService.detour()` — both production-dead).

Cost ladder for a candidate place at exit E on route R (cheapest first):

1. **Reachability row** (`detour_s_for`): `route_duration_s` is the OSRM time
   E→place. Treat it as the detour cost. Honest caveat to document on
   `PlanStop.detour_s`: this is ramp→place, not the full off-and-back split
   leg; it is still the number a driver means by "how far off the highway".
2. **No reachability row** (~60% of links — coverage is 285k/708k): fall back
   to place coordinates + existing `Route.offset_of` detour_m converted with
   an assumed 50 km/h surface speed, or plain `distance_m * 2 / speed` — coarse
   but honest; mark `detour_s` with a confidence flag or leave the
   `None`/`0`/value semantics intact.
3. **Enrichment rows without coords** (pit-stop): pit-stop's `distance_mi`
   × 2 / 40 mph. Widest error bars; only ever applied *after* the §6 filter.

Never call `GeoService.detour()` at plan time (the live via-route OSRM call)
except — optionally — for the single place the traveller actually picks, to
upgrade the shown number from estimate to measurement.

Where it surfaces:

- `_rank_places_near_day` / `route_places.rank()` candidates carry
  `detour_s`; the LLM ranking prompt shows it ("6 min off the highway") but
  `apply_ranking` continues to drop any pick not in the candidate list —
  code-first, LLM second, per AGENTS.md.
- Day-budget checks (`min_slack_hours`, meal windows) treat a stop as
  `stop_duration + detour_s`; a stop that no longer fits says so instead of
  silently over-packing the day.
- "Leave 30 minutes earlier" phrasing: with meal durations (`MealTimes`
  config) and `detour_s` both known, `plan_render` can state the trade
  explicitly — this is a render change, not new planning logic.

## 6. Lazy pit-stop enrichment

Purpose: recover fuel/food/lodging completeness and the curated signals
(♥ editorial, phone, subtype, source URL) that OpenInterstate lacks —
**without** the crawl and **without** trusting pit-stop's radius.

### Trigger

Not on the hot path as a blocking call. Two supported entry points:

1. **Itinerary batch** (primary): after a plan exists, for each exit that
   actually has a stop or was shortlisted, fetch. 20–40 exits × 1 req/s ≈
   under a minute, once per trip, cached thereafter.
2. **On-demand single exit**: `suggest_stay` / "what's at exit N" actions may
   request enrichment for one exit, bounded by `enrich.max_wait_s` (default
   3 s); on timeout the reply uses OpenInterstate-only data and says nothing
   was missed — advice is never load-bearing on the fetch.

### Mechanics

- URL is constructible from what the store already has:
  `https://www.pit-stop-app.com/guide/{highway}-exit-{number}` needs the
  **state slug** — that is why §2 derives state. If state is missing, skip
  enrichment for that exit (`enrichment.status='absent'`).
- Reuse the existing politeness contract: same `SourceClient` idea —
  `min_interval_s=1.0` floor, identifying User-Agent, 404 → `absent` (the
  site 404s exits it has dropped; `exit_parse.py` already handles shapes).
- Parse with existing `src/llm/exit_parse.py` (unchanged — it knows the HTML).
- Write rows with `source='pitstop'` alongside the OpenInterstate rows for the
  same `exit_id`; mark `enrichment.status='fetched'`, stamp `fetched_at`.
  Replace-not-merge per exit (a closed venue disappears on re-fetch), same
  semantics as today's `add_exit`.
- **The enrichment cache is `data/interstates.db` itself** (D5) — the
  `places`/`enrichment` tables above. The old `data/exits.db` is the *crawl*
  cache (I-95 only, no coordinates); enrichment never reads or writes it.
  It survives only as a comparison/fixture reference until cutover, then
  goes (§10 step 6).

### The distance filter (mandatory — field-verified)

Before an enrichment place is **shown** (enforced in
`ExitStore.places_for_exit`, not in the LLM layer):

- If the pit-stop place has no coordinates (normal — pit-stop publishes
  none): keep only if `distance_mi` ≤ 3 mi (~5 min at 40 mph) **and** the
  place's name does not appear to be a park/museum-class attraction beyond
  that radius. Simplest enforceable version: keep `distance_mi ≤ 3` for
  food/gas/lodging; **drop pit-stop `attraction` rows entirely** at this
  stage. The Sebastian Inlets and Canaveral Seashores die here, in code.
- If a pit-stop row ever does get coordinates (future), replace the radius
  rule with `reachability`/haversine against the exit node.

This filter is the single lesson of the field verification and gets its own
test fixtures (a 16-mi state park row must not survive).

## 7. Categories and ranking

Decided (D1): **restArea is a first-class planner category** (bathroom breaks
are the most common real request). **Park is stored but not planned** — most
playgrounds/parks have no restrooms and a park detour is rarely what a driver
means; surface `park` only when the trip carries a children/family signal in
its preferences, otherwise it stays queryable but never suggested.
**Attractions are upon-request only** — never in the anchor-based route
shortlist (they clutter route planning and wreck timing); available via an
explicit "attractions near exit N" style query, still subject to the §6
distance filter.

Canonical categories after migration:

| OpenInterstate raw | Canonical | Planner-facing |
|---|---|---|
| `food` | `food` | yes — anchor category |
| `gas` | `gas` | yes — on-request + plan context |
| `lodging` | `lodging` | yes — anchor category |
| `restArea` | `restArea` | **yes — anchor category (D1)** |
| `park` | `park` | stored; suggested only with children signal (D1) |
| `dogPark` | `dogPark` | stored; not planned (dog + children niche) |
| `evCharging` | `evCharging` | stored; on-request (EV drivers) |
| — | `attraction` | **on-request only**, pit-stop enrichment, post-filter (D1) |

Changes:

- `CATEGORIES` / `normalise_category` in `exits.py` extended; `CATEGORY_ORDER`
  becomes `("food", "gas", "lodging", "restArea", "park", "evCharging",
  "attraction")`.
- `route_places.CATEGORIES` becomes `("food", "restArea", "lodging")` —
  restArea joins the anchor flow; `attraction` and `park` are **not** in the
  anchor list. On-request paths query them directly by category.
- `place_ranking.py` static attraction-subtype filters keep working on
  enrichment rows; they simply never see OpenInterstate rows (no attraction
  category).
- `place_quality.py` bookability: `has_phone`/`editorial` still 1st-tier sort
  but only enrichment rows carry them; OpenInterstate rows sort by
  `reachability.score` DESC then `rank` ASC.
- `stay_proposals.py` `url`: OpenInterstate rows have no exit page; falls
  back to empty (already `getattr`-safe). Attribution text becomes the
  combined constant from §2 (OpenStreetMap/ODbL + geoBoundaries CC-BY-4.0).

## 8. Config surface

`ExitsConfig` (`src/config.py`) — additive, defaults chosen so a fresh clone
pointed at a downloaded release works with no edits:

```yaml
exits:
  enabled: true
  data_file: "./data/interstates.db"
  # Drop folder watched by the first-run bootstrap (D6). Relative to project root.
  openinterstate_home: "./InterstateData"
  # Optional overrides; default = the one release folder found under openinterstate_home.
  # openinterstate_core_dir: "..."
  # openinterstate_score_dir: "..."
  max_places_per_exit: 120          # existing, applied after dedup
  stale_after_days: 365             # D6: prompt to freshen beyond this age
  enrich:
    enabled: true                   # lazy pit-stop enrichment
    max_wait_s: 3.0                 # D4: inline on-demand wait; batch ignores
  # Politeness contract for enrichment only (was: whole-corpus crawl):
  min_interval_s: 1.0
  timeout: 20
  base_url: "https://www.pit-stop-app.com"
  user_agent: "CoraCortex/1.0 (road-trip planner; +https://github.com/coracortex)"
```

`corridors:` seed list drops its "pre-warm the crawl" meaning (everything is
imported); repurposed as optional **display preference** or removed. Sample
file `config/road_trip_planner.yaml.sample` and `ExitsConfig` docstring
rewritten to match. `min_interval_s` docstring loses the 1,400-URLs-overnight
crawl story and keeps the floor for enrichment fetches.

`./InterstateData` as the default home matches where the releases were
downloaded during review (project root is `L:\CoraCortex`, so it resolves to
`L:\CoraCortex\InterstateData`). Machine-specific absolute paths stay out of
committed defaults.

### 8.1 First-run bootstrap and freshness (D6)

New small module (e.g. `src/llm/openinterstate_bootstrap.py`), invoked from
app startup when — and **only when** — the road trip planner is enabled
(`enabled: true` in its config). Never prompts a user who does not use the
feature.

States and behaviour (all non-blocking; the planner degrades exactly as today
when the corpus is absent):

1. **Missing** — no usable release under `openinterstate_home`. Emit a setup
   message (INFO at boot; and the first road-trip action of the session
   returns it verbatim instead of a fake-empty plan) containing the two
   artifact instructions from openinterstate.org:
   - core `openinterstate-release-…tar.gz` (curl line from the releases page)
   - reachability `reachability.csv` (curl line)
   Ask the user to drop them (or the extracted folder) into
   `openinterstate_home`. **The app untars for them** (Python `tarfile`,
   stdlib). Verified layout of the real tarball
   (`openinterstate-release-2026-07-13-gha-33.tar.gz`):

   - **Outer layer:** one gzip over the whole tar —
     `tarfile.open(path, "r:gz")` handles it; no external tools, no second
     manual step.
   - **Inside:** the runtime CSVs (`csv/corridors.csv`,
     `csv/corridor_exits.csv`, `csv/places.csv`, `csv/exit_place_links.csv`,
     `csv/corridor_edges.csv`, `csv/reference_routes.csv`,
     `csv/exit_aliases.csv`) are **plain, uncompressed** — they extract
     ready-to-read; the importer opens them directly.
   - **One nested archive:** `gpx/reference_routes.gpx.zip` (a zip inside the
     tar.gz, ~20 MB) — GPX is not needed at runtime. The bootstrap
     **skips this member** during extraction (don't write it to disk).
     Nothing else in the tarball is compressed.
   - Everything sits under a single top-level `release-<id>/` folder;
     `manifest.json` + `checksums.txt` + `source_lineage.json` are at its
     root. Extract, run the §2 checksum verification against `checksums.txt`,
     run the importer, done.

   Detection accepts either shape the user may leave in the watch folder: a
   dropped `.tar.gz` (extract first) or an already-extracted `release-*/`
   directory (the latter is what exists today at
   `L:\CoraCortex\InterstateData\openinterstate-release-2026-07-13-gha-33.tar\`
   — a folder *named* `.tar` holding the extracted tree; treat by contents
   (`manifest.json` present), not by name suffix). Reachability CSVs are
   loose files: importer accepts the file directly where the releases page
   says it lives.
2. **Present, importing** — `corpus` rows `pending`: normal first-run lag;
   boot log says so.
3. **Present, release older than `stale_after_days`** — parse
   `manifest.json` `release_date` (and the reachability score tag date).
   If either is > 365 days old: `logger.warning` at boot **and** a one-line
   advisory surfaced on the next road-trip interaction
   ("exit data is from 2026-07-13; a newer OpenInterstate release may be
   available"). Offline check only — no GitHub API call, no auto-download;
   the user fetches when they choose, then the bootstrap above takes over.
4. **Present, fresh** — silent.

No auto-download from the app: the user fetches (their bandwidth, their
choice of mirror); we only extract, verify, import.

## 9. Tests

New:

- `tests/test_import_openinterstate.py` — tiny fixture CSVs (2 corridors, ~10
  exits, dup names, a 16-mi-out attraction row, empty exit_number); asserts
  checksum refusal, dedup rule, synthetic-milepost monotonicity per corridor,
  state point-in-polygon on known border coords (the SC/NC Rowland case),
  corpus completeness.
- `tests/test_exits_store_projection.py` — `exits_along_route` against a fake
  `Route` (stub `offset_of`), wrong-direction filtering, `max_detour_m`
  behaviour, reachability `detour_s_for` None-vs-0 semantics.
- `tests/test_enrichment_filter.py` — the Sebastian/Rowley fixtures: pit-stop
  rows beyond threshold or category=attraction must not appear from
  `places_for_exit`; within-threshold food must.
- Detour wiring: extend an existing road-trip plan test to assert a shown stop
  now carries `detour_s` from a reachability fixture (the dormant field).

Updated / rewritten:

- `tests/test_import_exits.py` → split: sitemap/crawl tests that only covered
  the bulk path are retired; `SourceClient`-level politeness tests move to the
  enrichment tests.
- `tests/test_stay_proposals.py`, `test_stay_wiring.py` — fixtures stop
  assuming pit-stop URLs exist for every exit; `url=""` path asserted.
- `place_ranking` / `route_places` tests for the new category order (D1).
- `tests/test_road_trip_wiring.py` — overnight boundary now labels from a
  projected exit, not an exit number.

Baseline discipline: 42 of 43 pre-existing failures already fixed; the one
remaining (`test_execution_plan_synthesis_uses_stronger_configured_route`) is
unrelated — do not let it mask migration regressions; compare against a
stash-baseline as before.

## 10. Rollout order

Each step lands green on its own; the planner keeps working throughout because
the store module boundary is stable.

1. **Importer + schema + `ExitStore` read path.** Config default *off*
   (`openinterstate_home` empty or no release → store reports no corridors,
   identical to today's missing-corridor behaviour). Ship the import script,
   run it manually for all interstates, eyeball
   `sqlite3 data/interstates.db "select …"`.
2. **First-run bootstrap (D6).** Detect missing/stale release under
   `openinterstate_home` only when the road trip planner is enabled; setup
   message with download URLs; untar + checksum + import on appearance;
   >365-day advisory. Depends on step 1 (it *calls* the importer).
3. **Projection join.** Implement `exits_along_route`; switch
   `road_trip_planner`'s join (line ~2773 area) and the shortlist path off
   `exit_match`; delete state inference; update tests.
4. **Reachability + detour activation.** `detour_s_for`, cost ladder (§5),
   wire into shortlist/day-budget/render. First user-visible win: stops say
   how far off the highway they are.
5. **Enrichment fetcher.** `enrich_exits.py` (or method on the store),
   itinerary-batch + on-demand paths, distance filter, `enrichment` table;
   cache lives in `interstates.db` (D5).
6. **Categories/ranking.** §7 vocabulary (restArea anchor, park children-only,
   attraction on-request), `route_places` anchors, `place_quality` sort, stay
   proposal fallbacks, attribution constant.
7. **Cutover.** `data_file` default flips to `interstates.db`; crawl CLI
   (`scripts/import_exits.py` bulk mode) deleted; sitemap cache logic removed;
   `data/exits.db` and `data/pit_stop_sitemap.xml` **deleted** (D5: superseded
   by the interstates.db enrichment cache); config samples + this note's
   status line updated to "implemented".
8. **Docs.** `notes/road_trip_human_test_guide.md` stage 5 (exit-data limits)
   rewritten; `docs/` touched only if it mentions the crawl.

Steps 3–5 are each a plausible stopping point — after step 4 the feature is
already better than today even with zero enrichment.

## 11. Decisions — resolved 2026-10-20

| # | Decision | Resolution |
|---|---|---|
| D1 | Attraction / park / rest-area vocabulary | **restArea: yes**, planner-facing anchor category. **Park: stored, not planned** — only surfaced when the trip carries a children/family signal (playgrounds often lack restrooms). **Attractions: on-request only** — never in the route shortlist (clutters planning and timing); explicit query path, still distance-filtered. |
| D2 | State boundary source | **Bundle geoBoundaries** gbOpen `USA-ADM1_simplified` (+ `CAN-ADM1_simplified` for Canadian endpoints). CC-BY-4.0 attribution required → `data/geo/ATTRIBUTION.md` + one attribution constant in code, merged with the existing ODbL notice. Confirm the exact licence line on the geoBoundaries release page before first ship. User-provided links: geoBoundaries via quickmaptools; StatCan licence reference for the CAN file. |
| D3 | Reachability: load whole CSV or per-highway? | **Load the whole CSV.** Plain version of the question: `reachability.csv` covers every state (~285k rows, ~30 MB in SQLite). Do we import all of it once, or only the rows for interstates we happen to use? Whole file — one pass at import, trivially small, joins stay a simple key lookup; nothing to lazily load later. |
| D4 | On-demand enrichment latency | **Wait up to 3 s inline** (`enrich.max_wait_s: 3.0`); on timeout answer from OpenInterstate data without the enriched layer — advice is never load-bearing on the fetch. |
| D5 | Fate of `data/exits.db` | That file **is** the old pit-stop *crawl* cache (I-95 only, no coordinates). Enrichment does not use it: the lazy fetch cache is the new `data/interstates.db` (`places` with `source='pitstop'` + `enrichment` table). Keep `exits.db` only as a comparison/fixture reference through rollout steps 4–6; **delete at cutover** (step 7). |
| D6 | First-run download + freshness | **New bootstrap** (§8.1): prompt only when the road trip planner is enabled; user downloads the two artifacts (core `.tar.gz` + `reachability.csv`); the app **extracts, checksums and imports** them from `openinterstate_home` (default `./InterstateData`). No auto-download. If release date > `stale_after_days` (365): boot warning + one-line advisory on next road-trip interaction. |

## 12. Open questions — none blocking

The only pre-implementation verification left: open the geoBoundaries release
page and copy the exact attribution line into `data/geo/ATTRIBUTION.md`
(D2). Everything else has an owner and a default.

## 13. Implementation notes — step 1 (2026-10-20)

Shipped:

- `scripts/import_openinterstate.py` — checksum verification, state
  point-in-polygon, synthetic mileposts, staging + dedup + cap, wholesale
  reachability, per-highway idempotent replace, corpus stamps. Discovery
  mode finds the release + score dirs under `exits.openinterstate_home`.
- `src/llm/exits.py` — `InterstateStore` (+ `get_interstate_store` /
  `set_interstate_store`), extended `Exit`/`ExitPlace` dataclasses
  (`exit_id`, `direction_code`, `corridor_id`, `lat`/`lon`; place coords,
  `rank`, `source`, `reachability_s`), category map extended (D1),
  schema guards (crawl DB and stale-PK builds refused with actionable
  `ExitDataError`). Legacy `ExitStore` untouched — planner still reads it
  until step 3.
- `src/config.py` — `ExitConfig.interstate_data_file` /
  `openinterstate_home` / `stale_after_days` (+ parse).
- `data/geo/` — geoBoundaries USA+CAN simplified + `ATTRIBUTION.md`.
- `tests/openinterstate_fixture.py`, `tests/test_import_openinterstate.py`,
  `tests/test_interstate_store.py` — **35 tests, all green**; focused
  regression batch over exit-dependent suites: **320 passed**.

Corrections this build forced into the plan (already applied above):

1. **PK is `(exit_id, corridor_id)`** — 95,422 rows / 42,797 nodes; exit_id
   alone raised UNIQUE violations on the first real run. Enrichment key
   became `(exit_id, highway)` for the same reason.
2. **Dedup key includes category** — name-only merging could collapse a
   park + restaurant sharing a name.
3. **`score_id` comes from the folder name, not datapackage.json** — the
   shipped datapackage carries a stale `version` (score-20260326-…) vs the
   actual score-20260715-1351876 release. Regex
   `(score-\d{8}-\w+)` on the folder name wins.
4. **pit-stop mileposts restart per state** (discovery while validating:
   mp 1 exists in every state in `exits.db`) — so the old
   `exits_between_mileposts` docstring ("the planner's core query") never
   matched production usage (no production caller; joins run through
   `exits_by_number`/`find_corridor`). Synthetic corridor-wide mileposts
   therefore break nobody.
5. **DB size ≈ 147 MB**, not "tens of MB" as §1 estimated — 291k place
   rows + 285k reachability rows + indexes. Acceptable for a local file.

Built database (`data/interstates.db`, import verified 2026-10-20):

| | |
|---|---|
| interstates complete | 219 |
| exit rows / unique nodes | 95,422 / 42,797 |
| place rows (post-dedup) | 291,028 |
| reachability rows | 285,402 |
| I-95 | 2,485 exit rows, 19,340 places, 18,787 scored pairs |
| states assigned | 49 |
| release stamps | release-2026-07-13-gha-33 / score-20260715-1351876 |

Spot checks against field truth (via `InterstateData/_verify_import.py`,
kept as the manual verification tool for later steps): JAX 363 → 42 places,
Chipotle 2 (field: 1), brand cluster matches; Houlton 302 → Irving/Ivey's/
Tim Hortons/Pizza Hut all present; Rowland → North Carolina, Dillon →
South Carolina; Sebastian 156 carries no 16-mi park.

Test-suite state: full run shows exactly two failures —
`test_vacation_config::test_does_not_override_skill_defaults` and
`test_vacation_planner::test_only_the_first_day_names_the_origin` — both
**pre-existing and stash-proven** (they fail with this work stashed; local
`config/*.yaml` drift, same class as the documented baseline issue).
`tests/test_model_routing` remains excluded per baseline practice.

## 14. Implementation notes — step 2, first-run bootstrap (2026-10-20)

Shipped per §8.1/D6:

- `src/llm/openinterstate_bootstrap.py` — four states (`ready` /
  `importing` / `stale` / `missing`), all non-blocking:
  - `ensure_extracted(home)` — accepts a dropped `.tar.gz` (any
    `*.tar.gz` containing a `manifest.json` member) or an extracted tree
    detected by contents, not name; **skips the nested GPX zip**; Python
    3.12 `filter="data"` refuses path-traversal members (evil archive →
    logged + skipped, nothing written outside `home`).
  - `check_status(...)` — observes corpus (read-only SQLite) vs manifest;
    a **newer release id** than the stored one triggers re-import, so
    dropping the next release replaces the corpus instead of sitting stale
    on the old one. Freshness from `manifest.release_date` via
    `src.clock` (frozen in tests → 62-day fixture age).
  - Background import thread (daemon) — extraction + checksum-verified
    import never block boot or a chat turn; failures land in a captured
    error surfaced in the blocked message; `wait_for_import()` for tests.
  - `boot_check()` — startup hook; **wired into
    `create_road_trip_planner`** so it runs only when the road trip
    planner is enabled (D6). Logs missing/stale/importing; ready is
    silent.
  - `execute_gate(action)` — per-skill-action gate: **only `plan` is
    blocked** (setup instructions verbatim when missing; "still
    importing" while the background job runs). `estimate_eta` and the
    persisted-plan actions are deliberately ungated — they never needed
    the corpus (vacation orchestrator ETA keeps working with no data).
    Stale advisory attaches to the first successful output, once per
    process. Exits-disabled config → gate entirely off.
- `src/plugins/skills/road_trip_planner.py` — `execute()` consults the
  gate before dispatch; a gate exception fails open (logged, never
  blocks) — observed working during integration smoke.
- `src/plugins/builtins.py` — boot hook call (logged on failure).
- `tests/conftest.py` — `CORA_SKIP_OPENINTERSTATE_BOOTSTRAP=1` at import
  time (same rationale as `CORA_CONFIG`): the suite must never block a
  `plan` action on a machine without the corpus.
- `tests/test_openinterstate_bootstrap.py` — **14 tests**: missing
  message content, tarball extraction + GPX skip, path-traversal refusal,
  ready/stale states, advisory-once, importing→ready transition,
  newer-release re-import (with `rechecksum` helper), boot gating
  (skip-env / exits-disabled), and skill-level integration (blocker
  passthrough, `estimate_eta` bypass, advisory prepend, clear path).

Regression: road-trip + vacation + plugin-host batch = **350 passed**,
the only failures the same two pre-existing stash-proven ones from §13.

Setup message pins the two validated release URLs (core tarball +
reachability CSV) and points at openinterstate.org/releases for the
evergreen list — update `CORE_URL`/`SCORE_URL` in the bootstrap module
when bumping the validated release pair.

## 15. Implementation notes — step 3, projection join (2026-10-23)

- **`exit_match.py` deleted outright** (with `test_exit_match.py`) —
  discovered to have **zero production importers**: the state-inference
  machinery was already dead code; the planner's real joins were two
  number-lookup sites. `test_exit_match` was its only caller.
- `InterstateStore.exits_along_route(route, corridors=, max_detour_m=2500)`
  + `ProjectedExit(exit, offset_s, detour_m)` (plan §4): every imported
  exit on the route's corridors is projected with the routing module's
  shared `_project_onto_route` primitive (so this join cannot disagree
  with `offset_of` place matching), radius-filtered, then
  **direction-filtered** — route heading sampled via `point_at` ±90 s
  (widening to ±600 s when the first pair lands on one vertex), arc
  ±45° per corridor direction. Radius alone cannot separate opposite
  carriageways (they sit within a few hundred metres); heading can.
  `max_detour_m=2500` is deliberately generous because the polyline is
  the step timeline and long mainline steps cut chords across curves.
- Planner (`road_trip_planner.py`): `_exits()` now returns
  `get_interstate_store()` (fail-open to “no corpus”); new memoised
  `_projected_exits(trip_plan)` (keyed `(id(route), corridors)`, cached
  on the plan object); **`_exit_near` and `_exits_forward_from`
  rewritten** onto the projection — same contracts (nearest-within-window;
  forward-first window walk), geometric source. The “neither side has
  coordinates” docstring at the overnight join is gone with the code it
  described.
- **Test hermeticity (lesson earned by a failure):** `get_interstate_store`
  resolves `CORA_INTERSTATE_DB` env before config — conftest points it at
  an empty `data/test_interstates.db`. Without it every planning test
  read the real machine's 219-interstate corpus, found meal venues the
  test never wrote, and shifted schedules (observed as
  `test_road_trip_calendar_offer` touching the calendar store on a
  same-time replan; stash-proven as step-3-caused, then fixed by the
  env switch).
- `test_stay_wiring.FakeExitStore` gained a duck-typed
  `exits_along_route` that mirrors the old number join (the fake has no
  coordinates; these tests exercise planner plumbing, not projection).
- New `tests/test_exit_projection.py`: direction-of-travel filter (both
  headings), detour cutoff, corridor filter, offset ordering, bearing
  helpers, planner nearest/forward/memo wiring — **9 tests**.
- Regression: the 20-suite affected batch = **653 passed, 0 failed**
  (road trip, stays, stop lattice, trip plan, vacations, plugin host,
  all OpenInterstate suites, legacy exit tests).

## 16. Implementation notes — step 4, detour activation (2026-10-23)

The cost ladder (§5) and the plumbing that makes `PlanStop.detour_s` stop
being a permanently-`None` field:

- `route_places.estimate_detour_s(place, *, route=None)` — the ladder in
  one function: **(1)** `ExitPlace.reachability_s` (store LEFT JOIN, real
  OSRM ramp→place seconds) used as *the* detour cost, **(2)** lateral
  projection metres ×2 at 13.9 m/s (~50 km/h) when a route is supplied,
  **(3)** place `distance_m`/`distance_mi` ×2 at the same surface speed.
  `None` = not costed, **never 0** (`0` means measurably on the way).
  Projection failures fall through to the next rung.
- Wired at every candidate-production point:
  - meal venues: `_find_venue_for_meal` → `ProposedStop.detour_s`
    (new optional field) → **`PlanStop.detour_s`** at lattice stop
    creation — the dormant field is now populated for every derived meal
    stop;
  - overnight suggestions: `_rank_places_near_day` writes `detour_s` into
    each `suggested_places` entry (route-aware rung 2);
  - on-demand ranking: `route_places.rank()` corpus and ranked dicts;
  - stay offers: `stay_proposals._option_from` gains `detour_s` (rungs 1
    and 3 — no route in scope there by design).
- `GeoService.detour()` remains uncalled at plan time, exactly as §5
  prescribes (reachability replaces the live via-route call for scored
  pairs; the ladder covers the rest).
- Tests: `tests/test_detour_activation.py` — **9 tests** (all three rungs,
  None-vs-0, projection-failure fallback, lattice plumbing both ways,
  stay option, PlanStop roundtrip). Affected-suite regression = **399
  passed, 0 failed**.
- **Not yet done from §5:** day-budget arithmetic that *charges* a stop
  `dwell + detour_s` (`min_slack_hours` / leave-earlier phrasing) and the
  render surfacing ("6 min off the highway"). The data now reaches
  `PlanStop.to_dict()` and every suggestion/offer dict, so the render and
  budget layers can consume it without further plumbing — taken next
  either here or with step 6 (render work shares the categories step).

## 17. Implementation notes — step 5, lazy enrichment (2026-10-23)

- `src/llm/exit_enrichment.py` — URL built from the store's own
  `(highway, state, exit_number)` (no sitemap): slug rules lowercase,
  spaces→hyphens, hyphens inside numbers survive (`35B-C` → `35b-c`);
  404 → `absent`, `ParseError` → `failed`, both recorded and cached.
- **The Sebastian filter runs at WRITE time** (`filter_pit_places`):
  `attraction` rows dropped entirely; `distance_mi > 3` dropped; `NULL`
  distance (= "at the exit") kept. Only vetted rows enter the DB, so
  every reader (`Exit.places`, `candidates_for`, stay offers) is covered
  with no second filter to forget.
- Store: `enrichment_status` / `record_enrichment` /
  `replace_enrichment_places` — replace-not-merge per exit, pit rows only
  (`source='pitstop'`), upsert keyed on the composite `(exit_id,
  highway)` (a shared ramp has one page per highway).
- Triggers, per D6/§6:
  - **Background batch** (`start_background_batch`): fired from the
    projection memo-miss (the moment a trip's exits are known); daemon
    thread, shared 1 req/s client, ≤40 exits strided across the route;
    plan never waits; later renders see cached rows.
  - **On-demand ≤3 s** (`enrich_on_demand`, D4): only in
    `_propose_overnight` when OpenInterstate has **no lodging** at the
    boundary exit — gap-fill to unblock a silent stay list; any miss
    answers from OpenI exactly as before. `_maybe_enrich_for_overnight`
    refreshes the Exit row after a successful fetch.
- Config: `exits.enrich_enabled` (default true) + parse.
- Kill-switch: same `CORA_SKIP_OPENINTERSTATE_BOOTSTRAP` env gates
  `allowed()` — the suite never fetches.
- Known limit (documented, accepted): `enrichment_status(exit_id)` reads
  any highway row for a shared-ramp node, so a second highway's status
  can mask the first in the `cached` check — rare (only I-x/I-y
  concurrencies) and self-heals on `force`.
- Tests: `tests/test_exit_enrichment.py` — **9 tests** (URL shapes,
  filter rules incl. attraction-by-category, fetch+write+cache with fake
  client on the real HTML fixture, 404→absent, replace-not-merge, zero
  attraction rows in DB, kill-switch, skill wiring). Affected batch =
  **318 passed, 0 failed**.
- Deferred to step 6+: attractions-on-request path (the filtered category
  returns only via an explicit request); day-budget/render surfacing from
  step 4's note.

## 18. Implementation notes — step 6, categories + render (2026-10-23)

Plan §7 executed, plus step 4's deferred render surfacing:

- **D1 vocabulary live**: `route_places.CATEGORIES = ("food", "restArea",
  "lodging")` — restArea anchors, attraction/park absent from defaults;
  headings + `CATEGORY_LABELS` gained restArea/gas/park.
- **Overnight shortlist = food + lodging only** — new class constant
  `RoadTripPlannerSkill._OVERNIGHT_SUGGEST_CATEGORIES`; the old inline
  `("attraction", "food", "lodging")` loop is gone (attractions never
  auto-suggested; D1).
- **On-request views extended**: `_VIEW_CATEGORIES` gained `restArea` and
  `gas` entries; `_VIEW_CUES` gained restroom/bathroom/rest-area/gas/fuel
  words so those requests hold plugin mode open. Attractions stay
  view-only + slack-gated (pre-existing), and the view path now gap-fills
  through `_maybe_enrich_category` (renamed/generalised from the
  overnight-only helper): an empty OpenI exit for the requested category
  fetches pit-stop once, ≤3 s, distance-filtered, cached — so
  attraction-on-request works (only ≤3 mi attractions can ever arrive,
  per §6).
- **Detour render (step 4 deferral, partially closed)**: stay offer
  labels append `— N min off the highway` when `detour_s ≥ 60`
  (sub-minute = noise); meal-stop labels append `(N min off highway)`.
  Suggestion dicts already carried `detour_s` for the narrative layer.
- **Candidate quality (§7)**: `candidates_for` sorts nearest-first, then
  **reachability score as tiebreak** (unscored last).
- **`ATTRIBUTION_TEXT`** constant in `exits.py` (ODbL + geoBoundaries
  CC-BY-4.0 + pit-stop) — D2's deliverable; consumers (plan footer,
  stay offers) read it when the cutover docs land.
- Tests: `tests/test_category_policy.py` — **8 tests**. Wide regression
  = **930 passed, 2 failed** (the two pre-existing stash-proven
  vacation-config failures from §13), plus post-tiebreak spot batch 204/0.
- **Still deferred (explicitly, twice now):** day-budget *charging*
  (`dwell + detour_s` against `min_slack_hours` / leave-earlier
  arithmetic) — the budget checks run inside day derivation where a
  mistake desyncs the schedule table; data is in place
  (`PlanStop.detour_s` populated, dict surfaces carry it), so this is a
  contained follow-up for the cutover pass (step 7/8), not missing
  plumbing.

## 19. Implementation notes — step 7, cutover (2026-10-23)

- **Deleted**: `scripts/import_exits.py` (crawl CLI, sitemap machinery),
  `tests/test_import_exits.py`, the legacy `ExitStore` class + `_SCHEMA`
  + `get_store`/`set_store`/`exits_db_path` (spliced out of
  `src/llm/exits.py` / `src/config.py`; `Exit`/`ExitPlace`/`exit_key`/
  `normalise_*`/`corridors_for_route`/`_escape_like` all kept — shared),
  `tests/test_exits.py`'s `TestExitStore`+`TestStateFilter` classes (the
  normalise/corridor/ExitConfig tests stayed), and the physical
  `data/exits.db` + `data/pit_stop_sitemap.xml`.
- **`RateLimiter` + `SourceClient` + `_RETRY_STATUS` moved verbatim** into
  `src/llm/exit_enrichment.py` (the enrichment fetcher was their last
  consumer — deletion would otherwise have broken step 5).
- **Config collapse (plan §1's transitional key)**: `exits.data_file`
  default is now `./data/interstates.db`; `interstate_data_file` removed
  everywhere (config, `get_interstate_store`, bootstrap, importer CLI);
  `capabilities_plugins.yaml` exits block updated (data_file +
  openinterstate_home + stale_after_days + enrich_enabled, crawl
  comments rewritten to enrichment wording).
- `exit_parse` docstring now credits the enrichment fetcher; importer
  docstring no longer references the deleted script. Stale `ExitStore`
  mentions remain only as historical comparisons in comments (grep-bait
  for step 8).
- Tests: core batch **160/0**; wide regression **995 passed, 2 failed**
  (same two pre-existing vacation failures as §13).

## 20. Implementation notes — step 8, docs (2026-10-23)

- `notes/road_trip_human_test_guide.md` **Stage 5 rewritten**: no longer
  "883 I-95 exits / run the crawl / OSRM-sparsity apology" — now
  "219 interstates / `get_interstate_store` check / re-import via
  `import_openinterstate.py` (local, checksummed) / enrichment explained
  with its distance filter and `enrich_enabled` switch / projection +
  detour honest-status paragraph". The guide's "What is NOT built yet"
  table dropped the two rows the migration shipped (venue offers, detour
  cost) and now leads with the day-budget charging follow-up.
- Stale-reference sweep across `src/` (comments/docstrings only — no
  behavior): crawl-era `ExitStore` mentions reworded to historical
  phrasing, the crawl-schema error message now says "delete it and run
  import_openinterstate.py" (it no longer points at a deleted class),
  the "why a second class" comment rewritten to describe the shipped
  cutover, `data/exits.db` mentions in the planner →
  `data/interstates.db`, `trip_plan.py` docstring → `InterstateStore`.
  Sweep verified: 84-test post-sweep smoke green.
- `docs/` needed **no changes** (zero crawl references there).
- Historical notes and `docs/routing/RECON.md` still describe the deleted
  crawl/exit_match — deliberately left (they are dated records; the
  status header above points here for current truth).
- Plan status header: **IMPLEMENTED, all steps 1–8.**
- **Post-8 fix (user-found gap, same day):** the state-boundary geojson
  had NO user notification — D2 said "bundle", step 1 downloaded it into
  `data/geo/`, but `/data/` is gitignored so a fresh machine got the
  importer's raw "no usable features" error and no link. Bootstrap now
  has `GEO_USA_URL`/`GEO_CAN_URL` constants (commit-pinned geoBoundaries
  links), `geo_missing_message()` (curl lines + exact target paths +
  CC-BY-4.0/ATTRIBUTION pointer), appended to `setup_message()` when the
  file is absent, and the `needs_import` path now refuses to start a
  doomed import thread — `plan` is blocked with the download links
  instead (`status.detail="state boundary files missing"`). The
  OpenInterstate notification the user expected was already live
  (`CORE_URL`/`SCORE_URL` in `setup_message`; boot warning + plan
  blocker). Two new tests cover both geo paths (41/41 bootstrap batch).
  **User decision, same day: do NOT redistribute the geojson — no
  git-LFS, no committing `data/geo/`; user download via the
  notification is the permanent design.**

## Appendix — field verification log (2026-10-20)

Ten I-95 exits, checked on Google Maps + Street View against both datasets:

1. SC 1A Dillon — South of the Border + motels exist; exit numbering ambiguous
   at the NC border (1A vs 193/5) → coordinate disambiguation required.
2. SC 160A Florence — real services, but reachable only via I-20, 2–3 mi
   (cloverleaf); pit-stop "at exit" is false; OpenInterstate thinness honest.
3. VA 62 Chesterfield — InTown Suites 2 mi via exit 288 → pit-stop radius pad.
4. FL 156 Sebastian — Sebastian Inlet State Park 16 mi / 25 min → pit-stop
   attraction fabrication.
5. FL 244 Edgewater — Canaveral Seashore 16.2 mi (pit-stop wrong); BP at the
   exit (pit-stop right, OpenInterstate gap); Pizza Hut absent (pit-stop wrong).
6. FL 363 JAX Airport — one Chipotle, not eight (OpenInterstate dupe
   inflation); cluster otherwise real (Texas Roadhouse, Olive Garden, Hyatt…).
7. NJ 70 Leonia — Marriott + Supercharger real (both right); 4 fuel nearby
   (OpenInterstate gas=0 gap); Overpeck parks real.
8. NJ 13A Elizabeth — all "attractions" 4–15 mi / 10–20 min, several across
   water; pit-stop radius pad, milder than FL.
9. MA 78A Rowley — nothing at the exit; real services 4–5 mi away; Honey Dew
   nonexistent → OpenInterstate's zero is the correct answer.
10. ME 302 Houlton — both sources agree (Irving, Tim Hortons, Ivey's);
    OpenInterstate's restArea tag not found on the ground.

Full verdict and design consequences are also in project memory
(`MEMORY.md` → Discovered durable knowledge, entry dated 2026-10-20).
