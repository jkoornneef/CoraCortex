# Cuisine & Venue Suggestions — What We Built

_A record of the venue-preference work (Phases 0–3), 2026-10. Written so a
future session can find what exists, how it works, what was deliberately not
built, and — most importantly — **what is written but not wired**._

**Status at writing:** full suite 3851 passed / 6 failed — the 6 are the
known pre-existing baseline (statement routing ×2, stay-in-plan ×2, vacation
config/planner), verified against a clean tree. 142 tests across five
dedicated files.

---

## Architecture at a glance

```
                        ┌──────────────────────────────────────────────┐
                        │ STORES (wiki, code-written, never LLM-drafted)│
                        ├──────────────────────────────────────────────┤
                        │ travel/trip-preferences.md   STATED          │
                        │   venue_preferences[]  {name, polarity,      │
                        │     kind: chain|venue, meal, regions[]}      │
                        │   cuisine_preferences[] {cuisine, polarity,  │
                        │     meal, regions[]}                         │
                        │   prose lines (+ "(in REGION)" suffix)       │
                        │   → drives ranking (filters + bonuses)       │
                        │                                              │
                        │ travel/venue-observations.md  EVIDENCE       │
                        │   venue_observations[] {name, category,      │
                        │     evidence: mentioned|planned|visited,     │
                        │     sources[], count, polarity, graduation}  │
                        │   cuisine_graduations {cuisine: state}       │
                        │   → drives NOTHING by itself; prompts only,  │
                        │     plus graduation candidates               │
                        │                                              │
                        │ data/extract_queue.db  SHADOW QUEUE          │
                        │   text of new/changed docs, cleared on drain │
                        │                                              │
                        │ config/*.yaml  HAND-EDITED                   │
                        │   excluded/preferred_meal_chains, cuisines,  │
                        │   preferred_meal_bonus_s                     │
                        └───────────────┬──────────────────────────────┘
                                        │ read by
        ┌───────────────────────────────┼────────────────────────────────┐
        ▼                               ▼                                ▼
  ROAD-TRIP SCORER              GRADUATION (ask)                 PROMPT CONTEXT
  _find_venue_for_meal          plan reply → picker [Yes|No]      _synthesis_context_block
  _suggest_meal_venues          venue → remember_venue_like       (general queries)
  _rank_places_near_day         cuisine → remember_cuisine         preference lines (region-
  cost = detour + time_slip   _CHOICE_ACTIONS["graduation"]        filtered) + observation
        + repeat − bonus          + typed intercept                lines (separate, framed
                                                                   as presence, not taste)
```

### The invariants everything obeys

1. **Code-first, LLM-second** (AGENTS.md). Code owns candidates, costs,
   filters, and renders the question text. The LLM only ever *orders and
   explains* a shortlist the corpus already validated (`place_ranking`), or
   phrases prose from code-owned facts.
2. **Evidence ≠ preference.** A visit/receipt/plan proves *presence*.
   Observations never become filters or bonuses — they feed prompts as
   guidance and graduation candidates only. Preferences come from humans
   (stated), config, or a graduation the human answered Yes to.
3. **Two tiers, kept in lockstep.** Structured records = filters/bonuses;
   prose lines = prompt guidance. A structured record with `regions` gets a
   `(in …)` suffix on its prose line so the two tiers apply the same scope.
4. **Bounded nudges, never mandates.** `preferred_meal_bonus_s = 600` s
   decides close contests; it never drags the car for a franchise.
5. **Repeat avoidance is soft** — graded penalties, no hard exclusion
   (user directive: a rural exit with one option still gets it).
6. **Profiles, never direct models** (user directive): the one LLM in the
   pipeline binds `route_name="sensitive"`, never a model name.
7. **Travel wiki is non-promotable** — the LLM cannot auto-write travel
   pages (`main.py::_NON_PROMOTABLE_PAGE_TYPES`); code writes, user-confirmed
   graduation promotes.

---

## What we did, by phase

### Phase 0 + 1 — correctness, then scoring

- **0.1 Soft repeat avoidance.** Repeat of the last meal +1800 s, earlier
  meal +900 s, in the window cost; same-day meals see each other via a
  ledger threaded through the lattice closure. Never a filter.
- **0.2 Chain vs venue scope.** `apply_exclusions(exclude=…, exact_exclude=…)`
  — substring for brands, whole-name for a single location, so rejecting
  one McDonald's can't blacklist the chain.
- **0.3 `remember_venue_like`.** Records carry `polarity`/`kind`; like is
  written as positive prose that the exclusion reader structurally cannot
  treat as a rejection (needs a negation cue).
- **1.1 `preferred_meal_chains` + `preferred_meal_bonus_s`** config.
- **1.2 Window-wide scoring** replaced first-exit-wins:
  `cost = detour + time_slip + repeat_penalty − preference_bonus` over the
  whole `MEAL_SLIDE_S` window — this is also what delivers look-ahead/behind.
- **1.3 `main.py::_synthesis_context_block`** — general queries now see
  preference lines for the first time.

### Phase 2 — observation pipeline (Tier 0/1) + graduation (venues)

- **Shadow queue** (`src/stores/extract_queue.py`): content-hash INSERT at
  the one point ingest already decided new/changed
  (`generic_processor._store_document`); rows deleted as drained; stale
  `processing` rows reclaimed; `release()` for budget deferral (deferral does
  not burn a retry strike); attempts count failures only.
- **Tier 1** (`src/ingestion/venue_extract.py`, pure code): address pattern
  (`Name, 123 St, City, ST ZIP` — US+CA) + meal-verb pattern
  (`meet/eat/lunch at X`), lead-in stripping, word-cap, food/place
  classification. No LLM.
- **Tier 0** (`trip_memory.harvest_plan_observations`): our own TripPlans
  harvested at `_record_trip_page` time — zero cost, structured source;
  `evidence = visited` if the plan's dates are past, else `planned`.
- **Drain**: daily `venue-extract` task (04:30, `max_docs: 50`), plus
  one-pass plan backfill of stored TripPlans (`limit=500`, idempotent via
  `source = plan:<id>`).
- **Observations store**: `travel/venue-observations.md` — evidence classes
  `mentioned` (documents; may be a future itinerary, so never "visited") /
  `planned` / `visited`; `first non-empty wins` on polarity; guidance-only
  read side (`_observed_guidance`, prompt join ONLY — structurally never fed
  to the exclusion reader).
- **Graduation (venues)**: ≥3 distinct sources, food-only, unstated,
  unasked → question on the plan reply (calendar-question pattern: text +
  `[Yes|No]` picker, typed intercept before the change detector, mark
  `offered` at ask time). Yes → `remember_venue_like`; failed save re-opens
  the candidate. "I don't like X" during the question falls through to the
  rejection path (deliberately NOT read as No).

### Phase 2b — Tier 2 sentiment + `sensitive` profile

- **Flag**: Tier-1 mention AND an opinion cue within 160 chars of it.
  Plain addresses never flag.
- **Extract**: one narrow LLM call per flagged doc, budgeted
  (`max_llm_calls: 10`/run); output **span-verified** — a returned name must
  exist verbatim in the source (case-tolerant, document's spelling wins).
  Hallucinations structurally cannot survive. Budget exhausted → row
  released to the front of the next run; no model wired → row finishes on
  Tier 1 alone.
- **`sensitive` profile**: registered in all three `config.py` sites +
  `test_profile_vocabulary.py::PROFILES`; `route("sensitive", "analysis")`
  makes analysis its default source (local model, tools off when
  unconfigured). Wired via `_orchestrator_llm_call(route_name="sensitive")`.
- **Polarity on observations**: `like`/`dislike` from opinions; blocks
  graduation of a documented dislike (the only graduation writes a LIKE);
  phrased into prompts as `positive/negative mention` (no negation cues).

### Phase 3 — region scoping + cuisine (hotels skipped)

- **`src/llm/regions.py`** (moved out of the road-trip skill): abbrev table
  (US states + CA provinces + countries), `regions_expand`,
  `regions_apply`, `locale_home_regions`. The **`ca` guard**: when both
  sides spelled their region out, they must share a spelling — a
  `["California"]` tag cannot match a Canadian home context, while code-only
  tags fall back to inclusion (missing preference beats lost preference).
- **Records carry `regions[]`**; prose gets `(in Ontario)` suffix; BOTH
  tiers region-filtered in lockstep (scorer/picker/ranker pass
  `exit.state`; synthesis context filters against the locale). Latest
  statement wins on re-remember (old suffix rewritten too).
- **Cuisine**: corpus `subtype` is EMPTY (116,013 rows, one value) — the
  documented subtype gate failed, so cuisine matches **name+brand** via a
  20-class lexicon (`place_ranking.CUISINE_TOKENS`); unknown words degrade
  to name match; short tokens use `word ± s` boundaries (pins: `sub` matches
  `Joe's Subs`, not `Suburban`; `pho` matches `Pho 88`, not `Photo Lab`).
- **Config** `excluded_cuisines` (hard filter, food only) +
  `preferred_cuisines` (same bounded bonus as chains). Un-preferred is
  never filtered.
- **`remember_cuisine` action** + auto-routing: a bare cuisine word through
  the venue actions (`"I don't like seafood"`) is detected by exact-word
  match and stored as a cuisine; `"Joe's Seafood"` stays a venue.
- **`write_preferences` preserves both structured lists** (venue writes can
  no longer wipe cuisine records, and vice versa — metadata is rewritten
  wholesale on every write).

### Cuisine graduation (final increment)

- **Derived candidates** (no cuisine observations exist): a class qualifies
  when **≥2 distinct observed food venues** match it (lexicon) with
  **≥3 combined sightings**. The venue-first rule: one chain habit graduates
  the venue, not the class — asking "save mexican?" right after "save Taco
  Bell?" is the same evidence twice.
- **Gates**: no documented dislike among matches, no already-stated cuisine
  in the same token family (`"no barbecue"` blocks `bbq`), no terminal
  state.
- **State** on the observations page (`cuisine_graduations` map),
  read-back-preserved on every venue-record write (same trap as
  `write_preferences`).
- **Same question slot/answers/interception** as venues — pending request
  carries `cuisine` instead of `name`; `_choose_graduation` branches.
  Yes → `remember_cuisine(polarity=like)`; failed save re-opens.

---

## File map

| File | Responsibility |
|---|---|
| `src/llm/regions.py` | Region table, expand/apply, spelled-guard, `locale_home_regions` |
| `src/llm/place_ranking.py` | `apply_exclusions(exact…)`, `preference_bonus(+cuisine)`, cuisine lexicon + match, `candidates_for(cuisine_exclude)`, ranking prompt |
| `src/plugins/skills/trip_memory.py` | Preferences page (venue + cuisine records, prose, region suffix), observations page (sources/evidence/polarity/graduation + `cuisine_graduations`), graduation candidates (venue + cuisine), all writers |
| `src/plugins/skills/road_trip_planner.py` | Window scorer + repeat ledger, meal picker, graduation offer/choose, `remember_*` actions (+ cuisine auto-routing), tool schema/catalog |
| `src/stores/extract_queue.py` | Shadow queue (enqueue/claim/release/fail/reclaim) |
| `src/ingestion/venue_extract.py` | Tier-1 regex, sentiment flagger, span-verified opinion parse, two-tier `drain` |
| `src/ingestion/generic_processor.py` | Enqueue hook in `_store_document` (guarded, one INSERT) |
| `src/main.py` | `_synthesis_context_block` (preference + observation sections, region-filtered), `venue-extract` task + `_venue_opinion_llm` (profile `sensitive`), `_CHOICE_ACTIONS["graduation"]` |
| `src/config.py` + 4 yamls | `preferred_meal_chains`, `preferred_meal_bonus_s`, `excluded/preferred_cuisines`, `sensitive` profile |
| `tests/test_venue_preferences.py` (21) | Phase 0+1: match modes, polarity, window scoring, repeat softness |
| `tests/test_venue_observation_extract.py` (22) | Queue, Tier-1 patterns, observation store, never-excludes invariant |
| `tests/test_venue_graduation.py` (37) | Venue + cuisine question: candidates, answers, interception, orchestrator route |
| `tests/test_venue_sentiment.py` (24) | Flagging, span verification, budget/deferral, `sensitive` binding |
| `tests/test_region_and_cuisine.py` (38) | Region primitives + `ca` guard, both-tier lockstep, lexicon traps, config, scorer e2e |

Run the lot:
`.venv\Scripts\python.exe -m pytest tests/test_venue_preferences.py tests/test_venue_observation_extract.py tests/test_venue_graduation.py tests/test_venue_sentiment.py tests/test_region_and_cuisine.py -q`

---

## What we did NOT do (deliberate, with reason)

| Skipped | Reason |
|---|---|
| **Hotels/lodging preferences** | Explicitly out of scope ("skip hotels for now"). Preferences page consumers are meal-scoring only; hotel decision structure differs (booking, price, availability). |
| **Places API for near-home queries** | Parked by decision — a provider/policy choice (Google vs OSM vs Foursquare, keys, billing), not a code gap. The general path still has only `web_search`. |
| **Cuisine sentiment from Tier 2** | Opinions stay venue-level ("we loved X"); a class-level inference ("hated every seafood place → dislike seafood") would need a second aggregation pass. Not written at all. |
| **Region-tagged observations** | A document sighting carries no reliable location; only stated records are region-scoped. |
| **Graduation region scoping** | Graduated preferences are written global (evidence has no region). Fine-grained graduation scoping needs region-tagged evidence first. |
| **Recency/decay on observations** | `last_seen` is stored but nothing decays old evidence yet. |
| **Prose-only cuisine facts (Tier 2)** | "We never order fish" is class-level sentiment — would ride the existing prose guidance tier, but the flagger/extractor only asks about *venues*. |
| **A `sensitive:` block in live `app.yaml`** | Only the commented sample block exists; the fallback (`route("sensitive", "analysis")`) makes the block optional. |

---

## Written but NOT wired yet

Code exists and is tested in isolation (or wired for one path) but does not
reach every consumer. In rough priority order:

1. **Break venues ignore preferences.** `_break_venue_matches` (coffee/rest
   stops) still honors only `excluded_meal_chains` — no preference bonus,
   no cuisine filter, no region scope. All the Phase 1/3 machinery sits one
   function call away but is not passed in.
2. **Graduation asks only on plan replies.** `_offer_graduation` is called
   solely from `_plan_trip`. The general synthesis path can *mention*
   observation lines but has no ask channel (no pending-question state on
   that path) — same boundary for venues and cuisines. `suggest_meal_venues`
   replies can't offer either (their picker slot is occupied by the venue
   list).
3. **`regions` extraction on the orchestrator's keyword router.** The LLM
   schema path can pass `regions` (param declared), but
   `vacation/planner._maybe_handle_rejection` hardcodes
   `remember_meal_dislike(name=…, meal=…)` — no region, always global.
   Code-keyword routing has no way to infer one; needs either an LLM pass or
   a convention ("in Ontario" regex) if ever wanted.
4. **Observation `kind` field is informational only.** Records store
   `kind: chain|venue` but no reader consumes it (documented as provisional
   at write time).
5. **Cuisine graduation never sees regional evidence** — candidates are
   computed with `region=None` (observations untagged); a cuisine stated
   with `regions` still blocks candidacy (stated check is region-free), but
   the *ask* itself is unsynced with region. Consistent with the deliberate
   choice above, listed for completeness.
6. **`food_preferences` (pre-existing schema param, e.g. "vegetarian")**
   never reaches the cuisine machinery — it goes to the LLM plan prompt
   only. Adjacent but unwired; predates this work.
7. **Tier-2 opinion `polarity` does not block graduation via cuisines** —
   a `dislike` observation blocks *its venue's* graduation and prevents the
   *class* candidate only when that venue is one of the ≥2 matches (this IS
   wired); what is not wired is propagating a class-wide pattern of
   negative opinions (needs item "Cuisine sentiment from Tier 2" above).

---

## Known test quirks

- **6 pre-existing failures** (never introduced by this work; proven by
  stash-baseline): `test_statement_routing` Gradio ×2, `test_stay_in_plan_reply`
  ×2, `test_vacation_config::test_does_not_override_skill_defaults`,
  `test_vacation_planner::test_only_the_first_day_names_the_origin`.
- **Flaky under full-suite load only**: `test_scope_and_routing`
  todo-routing tests (passes standalone, fails occasionally in full runs —
  pre-existing, also observed on clean trees).
- **Stubs**: any test monkeypatching `_meal_preference_exclusions` /
  `_meal_preference_likes` must accept kwargs: `lambda *a, **k: (set(), set())`.
