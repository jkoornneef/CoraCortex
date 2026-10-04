# Trip-Plan data model — sketch

Companion to `notes/vacation_planner_overview.md`. That note says *where* the
road trip feature is; this one says *what it should be storing*.

Status: **the persistence layer is implemented** (step 5, 2026-10-03) in
`src/llm/trip_plan.py` — `TripPlan`, `RouteCursor`, `PlanDay`, `PlanStop`,
`Constraint`, `DayBudget`, and `TripPlanStore`, with 69 tests. `advance_cursor()`
and `rebase_after_origin_change()` implement the two operations this note argues
for. **Rendering and day derivation are implemented too** (step 6,
`src/llm/plan_render.py`, 45 tests), and the planner builds a `TripPlan` and
renders it via the new `get_table` action.

What is *still* unbuilt: nothing calls `TripPlanStore`, so plans are not written
to `data/trip_plans.db` yet; and no exits/places are attached to the stops.

---

## ⭐ The one idea that changes the shape of everything

**The plan is a document. The table, the map and the paragraph are renderings
of that document.**

Today `_handle_road_trip` produces `plan_data` from an LLM, stuffs it into
`trip.model_extra["road_trip_plan"]`, and later re-renders it with
`_format_road_trip_plan`. The JSON is both the storage *and* the output *and*
the thing a human edits by re-typing it. That is the loop that produced the
fabricated data in the first place.

The split:

```
                    ┌──────────────────────────┐
   verify against ──▶│      TripPlan            │◀── never parsed from text
   real APIs        │  (the persisted truth)   │
                    └────────────┬─────────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
        render_table()    render_paragraph()   render_map()   ← Gradio
```

**Never parse the table back to recover state.** If a human can correct a plan,
the correction has to be a structured edit ("move the Friday stop to Saturday",
"we're starting from Norfolk now"), not a re-typed block of Markdown. A round
trip through text is how the current code loses information silently.

---

## Why "resumable document" and not "generate once"

The trip this is for is *already happening* in part. Real cases that break a
generate-once design:

| Event | What a static plan says | What must happen |
|---|---|---|
| Storm closes I-95 | drive 6h40 to the port | re-route from tomorrow's start |
| Ship re-docks in Norfolk not Baltimore | drive to Baltimore | **origin shifts, route does not refetch** |
| We slept late in Atlanta | left 07:00 | left 09:15, everything downstream slides |
| Kids need a bathroom at exit 6 | nothing | insert a stop at that exit |

All four are *the same operation*: move a cursor along a route that already
exists. None of them justify a new route fetch.

So the model is built around **a route that is stable and a cursor that moves.**

---

## The core: `Route` is the spine, `PlanDay` is a view over it

`src/llm/routing.py` already gives us everything needed:

- `RouteService.route()` → a `Route` with `total_miles`, `total_hours`
- `Route.point_at(offset_s, from_s=0.0)` → position *and* point at any distance
- `Route.exits()`, `RouteService.exits_between()`, `exit_density()`
- `RouteService.suggest_breaks()`, `break_before()`, `break_interval_s()`
- `RouteService.route_options()` → alternatives, for "is the other one better?"
- `RouteService.compare_crossings()` → pick which alternative crosses when

**A day is not stored as a list of segments. A day is `(start_offset_s,
end_offset_s)` and everything inside it is derived.** That is what makes the
storm case cheap: move `start_offset_s`, re-derive, done.

### Replanning, concretely

```python
route = route_service.route(origin, destination)          # fetched ONCE

# Tuesday morning, actual:
cursor = RouteCursor(
    offset_s      = route_point_at_start_of_tuesday,       # 1_284_000
    arrived_at    = "2026-06-16T09:15:00-04:00",
    driver_note   = "kids slept late",
)

# Ask the only question that matters: where are we now?
now = route.point_at(cursor.offset_s)                      # no refetch

# What does the rest of the trip look like from here?
remaining = route.point_at(route.total_seconds - cursor.offset_s)
```

Crucially, **origin shift ≠ route refetch.** If the cruise docks in Norfolk
instead of Baltimore, the *drive we have already completed* is still the drive
we completed. Only the forward projection changes. Re-deriving the whole route
from the new origin would discard the past and re-fetch for nothing.

---

## Proposed shapes

Plain dataclasses, matching `src/core/contracts.py` and
`src/plugins/orchestrators/vacation/models.py`. Frozen where immutable,
`to_dict`/`from_dict` for JSON, `field(default_factory=list)` for collections —
same convention already in `vacation/models.py`.

### `TripPlan` — the document

```python
@dataclass
class TripPlan:
    plan_id: str
    trip_id: str                     # FK -> vacation Trip
    name: str

    # -- the stable spine -----------------------------------------------
    route: Route                     # cached by RouteService; not duplicated
    route_origin: str                # what we *asked* for, for provenance
    route_provider: str              # "osrm" | "ors" — provenance, shown in UI

    # -- the moving parts -----------------------------------------------
    cursor: RouteCursor

    # -- the days (derived, persisted for stability) ---------------------
    days: list[PlanDay]

    # -- intent, stated once, evaluated continuously --------------------
    #     NOT route preferences (see "what we deliberately don't store")
    constraints: list[Constraint]
    dislikes: list[str]              # durable, e.g. "we stopped at a Chili's"

    # -- provenance ------------------------------------------------------
    created_at: str
    updated_at: str
    revision: int = 1
```

`revision` exists so a stale re-render is detectable — and so we can log what
changed between revisions when a replan surprises the user.

### `RouteCursor` — where we actually are

```python
@dataclass
class RouteCursor:
    """Position along the route. The ONLY thing that moves during a trip."""

    offset_s: float                  # metres along route from the original origin
    arrived_at: str | None           # ISO8601 with tz — when we got here
    current_day_index: int = 0
    note: str = ""                   # "storm on I-95, started late"

    # Derived, never stored:
    #   position  = route.point_at(offset_s)
    #   remaining = route.point_at(route.total - offset_s)
```

`offset_s` — not lat/lon, not a day index — is the source of truth. A day index
is a *label* over a range of offsets, and labels get re-cut when the day
boundaries move.

### `PlanDay` — a window onto the route

```python
@dataclass
class PlanDay:
    day_index: int
    date: str                        # ISO date

    start_offset_s: float            # where the day begins on the route
    end_offset_s: float              # where it ends

    # Timing.  Left as None, the config defaults (earliest_on_road,
    # latest_end_drive, max_drive_hours_per_day) derive these.  A user's
    # correction writes here and leaves every other day on the defaults.
    #
    # Only TWO of {start_at, wheel_s, end_at} are ever stored — the third is
    # derived by DayWindow.  Storing all three would create a second source of
    # truth that can disagree with the first.
    start_at: str | None = None      # "HH:MM" local override
    end_at: str | None = None        # "HH:MM" local override
    max_drive_s: float | None = None # WHEEL time, excludes stops

    depart_at: str | None = None     # ISO datetime + tz (derived, not asked)
    arrive_at: str | None = None

    stops: list[PlanStop]
    notes: str = ""

    # Derived: drive_seconds, drive_miles, depart_at, arrive_at.
    # The whole day can be reconstructed by handing {start_at, wheel_s,
    # end_at, stops} back to DayWindow.derive().
```

Day boundaries are **derived from a constraint**, not chosen arbitrarily. The
classic rule — "stop before Atlanta because it's Friday" — is a `timing`
constraint, and it is the reason `end_offset_s` exists as a field rather than
being computed from "8 hours of driving".

### `PlanStop` — a thing we chose to do

```python
@dataclass
class PlanStop:
    stop_id: str
    kind: StopKind

    offset_s: float                  # position on the route
    lat: float
    lon: float

    label: str                       # "Chili's, exit 6"
    place: Place | None              # from geocoding, when we looked it up
    exit_ref: str | None             # "I-80 exit 6" — needs its own parser

    dwell_s: int = 0                 # planned dwell
    status: StopStatus = StopStatus.PLANNED
    source: str = ""                 # "user" | "suggested" | "derived"

    # Only for MEAL stops:
    meal: str = ""                   # "lunch" | "dinner" | "breakfast"

    # For any geocoded stop:
    detour_s: float | None           # from GeoService.detour()
    candidates: list[Place] = field(default_factory=list)
```

`offset_s` is what makes a stop resolvable without a network call. `Place` is
reused directly from `src/llm/geocoding.py`; `detour_s` comes from
`GeoService.detour()`, which already computes it.

### Enumerations

```python
class StopKind(str, Enum):
    MEAL        = "meal"       # lunch / dinner — budget-limited
    GAS         = "gas"
    REST        = "rest"       # derived from suggest_breaks()
    OVERNIGHT   = "overnight"
    SHOPPING    = "shopping"
    TIMING      = "timing"     # advisory only — see below

class StopStatus(str, Enum):
    PLANNED  = "planned"
    DONE     = "done"
    SKIPPED  = "skipped"
    MISSED   = "missed"

class MealSlot(str, Enum):
    BREAKFAST = "breakfast"
    LUNCH     = "lunch"
    DINNER    = "dinner"
```

**`TIMING` is advisory and never forces a stop.** "Stop before Atlanta because
it's Friday" is a *reason to consider* a stop, not a stop. If we put it in the
table as a row, we've invented a stop the user didn't ask for. It belongs in
`Constraint` and shows up in the rendering as prose in the Notes column.

### `Constraint` — intent, not preference

```python
@dataclass
class Constraint:
    kind: str        # "arrive_by" | "max_drive_hours" | "must_stop_before" | "meal_by"
    target: str      # "baltimore", "2026-06-19T11:30", …
    value: str       # the bound itself
    hard: bool = True     # False => advisory, may be violated with a warning
    note: str = ""
```

### Rendered table columns

```
Date | Leave | From | Status | To | Drive | Finish | Notes
```

- **From / To** are `route.point_at()` results at the day's start/end offsets
- **Drive** is `format_hours()` / `format_miles()` from the offsets
- **Status** derives from `StopStatus`, not stored
- **Notes** carries the constraint prose ("Friday — don't push past Atlanta")

---

## What we deliberately do NOT store

**Route preferences.** No "prefers highways", no "avoid tolls", no stored
profile. Two reasons:

1. Every leg has different variables — a ski-chalet run in winter is not the
   same problem as a Friday-afternoon interstate crawl.
2. Storing them means the *first* answer silently constrains every replan after
   a storm, which is exactly when you most want fresh judgement.

`route_options()` + `compare_crossings()` answer "which way should we go?" *at
the moment of asking*. That's the right time; there is no other.

**A rejection list that hides things forever.** See the meal budget below.

---

## The day's meal budget

Earlier instinct was a session-wide "don't show me Chili's again". That's wrong:
a heavy lunch is not evidence that Chili's is wrong *tomorrow*.

So each day carries a consumed budget, not a ban list:

```python
@dataclass
class DayBudget:
    day_index: int
    meals_planned: dict[str, str] = field(default_factory=dict)  # slot -> label
    meals_used: int = 0
```

- `dislikes` (durable, on the plan) — "we don't do X at all"
- `DayBudget` (per day) — "we already ate once today, so propose the other one"

That distinction is what lets the exit-window enumeration work: scan exits for
N candidates, filter by `dislikes`, then let the day's budget decide how many
survive. A rejection list that's global would starve the search.

---

## Storage

Follows the existing vacation pattern: `store.save_trip` / `save_road_trip`,
SQLite, JSON blob per plan, `model_extra` for forward compat. `Trip.road_trip_id`
already exists in `vacation/models.py:93` and is currently unused — that's the
intended FK target.

`TripPlan.to_dict()` / `from_dict()` round-trip exactly like `Trip` does.
Version the envelope (`{"version": 1, "plan": {...}}`) so a shape change is
detectable rather than a silent misparse — the same rule the route and geocode
caches already follow.

---

## Settling the day: propose, then correct

**Decided 2026-10-03.** Implemented in `src/llm/day_window.py` (53 tests).

### A day has three unknowns, and any two determine the third

| Slot | Where it comes from |
|---|---|
| `start_at` | derived, or asked |
| `wheel_s` | derived from the route, or stated |
| `end_at` | derived, or asked |

So the system must never ask three questions. It counts what is known and asks
only for the highest-value gap.

**Naming a place collapses two of them at once**, because geography supplies
the duration for free:

```
"Stopping at Disney World"
  → geocoding.resolve()       → (lat, lon)
  → route.offset_of(lat,lon)  → wheel_s          ← the INVERSE of point_at
  → wheel_s is now known, so only `start_at` remains
```

This is why the Disney World answer needs one follow-up while a *time* answer
needs two. A place is worth more than a time.

### ⭐ `wheel_s` is wheel time, NOT elapsed time

`max_drive_hours_per_day` is **actual driving, excluding every stop**. Breaks,
meals and fuel are *on top of it*::

    elapsed = wheel_s + stop_s

So "start at 8:00 and drive 9.5 hours" does **not** end at 17:30. With a 15m
break and a 45m lunch it ends at **18:30**. Conflating the two is the easiest
way to build a schedule that is quietly an hour short.

Verified: `derive(start_at="08:00", wheel_s=9.5h, stops=[break 15m, lunch 45m])`
→ `08:00–18:30, 9.5h driving with 2 stops`.

### ⭐ Guidelines are SOFT

`latest_end_drive` is a **guideline, not a hard stop**. Every input comes from
a static road graph with no live traffic, so finishing at **17:15 against a
17:00 guideline is fine** and must never be reported as a problem.

`end_time_tolerance_min` (default **30**) is the slack. Past it the day
genuinely does not fit. Zero would be *pedantic, not strict* — it manufactures
false failures out of estimation noise.

**A guideline is an absolute time-of-day, not a span.** This produced a real
bug: the check initially reused the wrapping day-span helper, so a 12:00 finish
against a 17:00 guideline computed as *19 hours late* and flagged every
early-finishing day as infeasible. Deadline comparison must be a plain
subtraction, with a midnight-crossing special case.

### The two-of-three table

| User constrains | Derived | Still worth asking |
|---|---|---|
| start + wheel | `end_at` | *nothing* |
| start + end | `wheel_s` | *nothing — may not fit* |
| wheel + end | `start_at` | *nothing* |
| *(nothing)* | whole day from config | *nothing — this is the offer* |

When all three are given and inconsistent, the arithmetic wins for `end_at`
but the conflict is stated — "08:00 + 9.5h ends at 17:30, not 17:00" — because
that is a real thing to type and deserves an answer, not a guess about which
one mattered. Differences under a minute are rounding, not contradictions.

**Omitted ≠ defaulted.** With `wheel + end` and no `start_at`, the start is
*derived*; it must NOT silently fall back to `earliest_on_road`. That config
value is a *proposal* default (used by `propose()`), not a `derive()` fallback.
Falling back silently once made `derive(wheel_s=1h, end_at="17:00")` return
`08:00` instead of the correct `16:00`.

### The single question

> **"Do you want to adjust the driving times for this day?"**

One question, and only ever offered. A correction then narrows to whichever
slot is ambiguous:

| User says | Known | Ask next |
|---|---|---|
| "stop by 3pm" | `end_at` | *what time do you want to get started?* |
| "only 6h of driving" | `wheel_s` | *what time will you get on the road?* |
| "leave at 7, done by 5" | all three | *nothing — just render* |
| "stopping at Disney World" | `wheel_s` **derived from geography** | *then you leave by 9am — does that work?* |
| *(nothing)* | base defaults | *propose, offer the adjustment* |

### Why propose-then-correct rather than interrogate

Three questions × 10 days is 30 exchanges. The user already rejected that shape
by describing a *single* question. An offer is not an interrogation:

> "Here's Tuesday — 6h50 to Atlanta, want to change it?"

Zero exchanges in the happy path; the same questions only when the user
actually wants to change something. The correction becomes a stored per-day
override (`PlanDay.start_at` / `end_at` / explicit duration), leaving the
config defaults untouched for every other day.

### Infeasible days get options, not a refusal

Cheapest-first, because the user can always drive less but may not want to:

```
That day doesn't fit as specified.
  - Make lunch a fast-food stop instead — saves about 25 minutes.
  - Drive about 8.0h instead and reach the stop tomorrow.
  - Leave at 05:00 instead — 3.0h earlier on the road.
```

The "leave earlier" option is suppressed below 05:00: shifting a 07:00 start
to 03:00 is arithmetically valid and practically useless advice, and it buries
the better options beneath it.

### The config defaults make the day fully derivable

`config/capabilities_plugins.yaml` → `road_trip_planner`:

```yaml
earliest_on_road: "08:00"
latest_end_drive: "21:00"
end_time_tolerance_min: 30
max_drive_hours_per_day: 9      # WHEEL time — excludes stops
```

With no user input at all, `DayWindow.propose()` returns a complete day from
these alone. **That arithmetic is the proposal**, and the happy path asks
nothing.

### ⭐ One window, one degree of freedom — `push` vs `ease`

```
window = end_at − start_at        (fixed once start and end are known)
window = wheel_s + stop_s         ← one equation, two unknowns
```

So specifying **either** settles the other, and the two adjustments are the
same operation in opposite directions:

| | `wheel_s` | `stop_s` | Effect |
|---|---|---|---|
| **"push it"** | ↑ | ↓ | drive further, same end time |
| **"take it easy"** | ↓ or = | ↑ | longer breaks, same end time |

Verified: 08:00, 8h driving, 2h stops → 18:00. Push to 9h → **9h driving,
1h stops, still 18:00**. Ease to 3h of stops → **8h driving, 3h stops, 19:00**,
which still fits the 13h window.

**Neither moves the end time on its own** — that was a correction. An earlier
`PaceSettings` had `slow_end_drift_min`, which invented a later finish that
nothing warranted. Easing spends slack that is already there.

**`ease()` with no slack drives less.** When the window is already full the
only way to take it easy is a shorter day — per the decision that a short day
beats a day with no room to spare.

**`ease()` fills to the guideline by default, which is rarely wanted.** Pass
`target_stop_s` to keep the end time where it was.

### ⭐ Effort is REPORTED, not enforced

> "8 hours of driving I feel comfortable with, 9 is OK, 10 I can do but I don't
> like to too often, 11 no. My wife can take an hour or so of driving on a long
> day, hence we can exceed the driving cap."

That is a **preference ordering, not a validation rule.** A planner that
refuses the 10-hour day loses the user's trust on the days it is *right* to
push. So three separate numbers, never conflated:

```yaml
max_drive_hours_per_day: 8    # comfortable      — GUIDANCE, exceeded freely
drive_hours_hard_max: 11     # "11 no"          — the only thing that refuses
extra_driver_hours: 1.0      # per additional driver
min_slack_hours: 1.5         # floor on stop time
```

Conflating "I would rather not" with "impossible" is how a planner talks
someone into a drive they cannot safely make.

`assess_effort()` returns four bands — `comfortable` / `long` / `very_long` /
`beyond_limit` — matching that stated ordering exactly:

| Solo | 8h | 9h | 10h | 11h | 12h |
|---|---|---|---|---|---|
| band | comfortable | long | very_long | very_long | **beyond_limit** |

| Two drivers | 8h | 9h | 10h | 11h | 12h |
|---|---|---|---|---|---|
| band | comfortable | long | **long** | very_long | **very_long** |

`hard_max` is **inclusive**: `11` means eleven hours *is* the limit, not the
first hour past it.

### ⚠️ `min_slack_hours` is a FLOOR, not a ceiling

> "taking away too many stops is tiring, not adding extra stops."

Fatigue comes from *skipping* breaks. So pushing may shorten stops but never
below the floor, and the shortfall is explained rather than silently accepted:

> "Can only reach 8.5h driving — that leaves 1.5h stopped, and going below
> that is worse than stopping short."

### ⚠️ Two bugs this design produced (both traps)

**Band collapse.** Deriving the LONG ceiling from `extra_driver_hours` made it
equal to `comfortable` for a solo driver, so 9h — described as simply "OK" —
reported as `very_long`. Interpolating the middle band proportionally fixed it.

**Unreachable band.** The next attempt computed `very_long_ceiling = 18h`
against an 11h hard ceiling, so `beyond_limit` could never fire and a 12-hour
day reported as merely "very long". Proportional interpolation, with the hard
ceiling checked last, is the only ordering that keeps all four bands reachable.

### A second driver is not just a bigger number

They need their own breaks, or the relief is worthless:

```python
DayWindow.driver_change_stops(config, drivers=2, interval_s=7200)
```

Below ~3 intervals (6h) no swaps are planned — a two-hour day has no fatigue
problem worth solving, and planning a swap would inflate stop time for a stop
nobody would take.

### ⭐ "Push past Atlanta" is NOT pace

It is a **positional** constraint, orthogonal to duration — a **floor** on
where the day must reach, where "stop at Disney World" is a **ceiling**:

```python
# FLOOR — "push past Atlanta so we're not in morning rush hour"
day.push_past(config=, route=, lat=, lon=, beyond_s=0, drivers=2)
#   → wheel_s = offset_of(Atlanta) + beyond_s + stop_s

# CEILING — "stopping at Disney World"
DayWindow.from_place_stop(config=, start_at=, place_offset_s=)
#   → wheel_s = offset_of(Disney World)
```

Both need the inverse primitive. Implemented 2026-10-03:

| Method | Direction | Answers |
|---|---|---|
| `Route.point_at(offset_s)` | offset → place | "where are we?" |
| `Route.offset_of(lat, lon)` | place → offset | "where is Disney World?" ⭐ |
| `Route.distance_of(lat, lon)` | place → metres | ditto, in distance |
| `Route.point_at_distance(m)` | metres → place | "where are we?" by odometer |
| `Route.distance_at(offset_s)` | offset → metres | round-trip companion |
| `RouteService.match_place(route, lat, lon)` | → full dict | what the planner wants |

**Round trip is exact** — `point_at` → `offset_of` → seconds back to within
1s across a uniform route.

### ⚠️ Three bugs the inverse cursor produced

**Vertex snapping.** Matching the nearest *vertex* returned 0s for a point 600s
along, because the projection was clamped into the wrong bracketing segment.
Fixed by projecting onto each *segment* (true polyline projection). 0.0000s
worst-case error afterwards.

**Out-of-range clamped to the ORIGIN.** A coordinate 500 km past the
destination returned `0.0` — which would place a stop at the very start of the
trip while looking like a valid answer. Now clamped to the correct *end*.

**`push_past` snapped a wrong place to the route end.** Latitude 45.0 on a
Florida route returned a confident 0.7h instead of "not found". Fixed by
passing `max_detour_m` (default 25 km) through, so a bad geocode returns
`None`. This is the same trap as the guideline-vs-span bug: a plausible number
is worse than an honest failure.

**Silent clamping.** `push()` reported "Can only reach 8.0h" without saying
what was asked for, so a clamped push looked honoured. Now: *"Asked for 9.0h
driving but can only reach 8.0h."*

## Timing constants (config)

```yaml
drive_time_inflation_pct: 100   # personal speed correction
break_duration_min: 15          # 15 = comfort stop, 5 = fuel/coffee
meals:
  breakfast_sitdown_min: 30     breakfast_fast_min: 15
  lunch_sitdown_min: 45         lunch_fast_min: 20
  dinner_sitdown_min: 60        dinner_fast_min: 25
```

Meals are split by **venue** because the planning-relevant number is wheel
time stopped, and a drive-through (20 min) is a genuinely different commitment
from sitting down (45 min). Assuming sit-down everywhere over-promises on short
days.

### ⭐ Inflation reduces reach — it does not extend the day

`max_drive_hours_per_day` is *wheel* time, so a 150% factor means you cover
**less** route per day, not more. Verified by execution:

| Case | Wheel time | Route reachable |
|---|---|---|
| 9.5h wheel @150% | 9.5h real driving | **6.33h of map time** |
| 4h wheel @200% | 4h | 2.0h |
| 4h wheel @50% | 4h | 8.0h |

```
route_reachable = wheel_s / (inflation_pct / 100)
```

Note the end time is **unaffected** by inflation — 4h of wheel time ends 4h
later at 50% or 200%. Only how far you get changes.

This is the most counter-intuitive consequence and the easiest to get
backwards: a driver who sets 150% to reflect that they are *slower* than the map
will be planned a **shorter** day, which is correct.

### ⚠️ Inflation must be applied at READ time, never at parse time

The route cache is keyed on `origin|destination|profile|via|alternatives` and
is **shared across plans**. Baking the factor into a parsed route would:

1. poison every other plan that reads the same cached route, and
2. **double-apply** on the second read of an already-inflated route.

So `Route` stays canonical and inflation is applied when the planner derives a
duration. Any implementation that multiplies inside `_parse_one` is wrong.

### The actual formula (implemented in `day_window.py`)

```
elapsed      = wheel_s + stop_s
end_at       = start_at + elapsed
route_reach  = wheel_s / (inflation_pct / 100)
overshoot    = end_at − latest_end_drive          # plain subtraction, NOT a span
fits         = overshoot <= end_time_tolerance_min
```

Note what is **absent**: there is no `min(cap, window − stops)`. That formula
was wrong — it treated `max_drive_hours_per_day` as elapsed time and silently
swallowed the user's stated drive duration. The cap is now simply the value
proposed for `wheel_s`, and the *end* time is derived from it.

---

## Open questions before implementing

1. **Exit coordinates.** Exit pages gave no lat/lon, and `exits_between()`
   returns steps whose position may be missing. Without `/nearest` (or Overpass
   for `highway=motorway_junction`) we can't reliably place a stop *at* an exit.
   This blocks the whole "what's near exit 6" story.
2. **Do we store `days` at all?** They're derivable from offsets + constraints.
   Persisting them keeps renderings stable and lets a human reorder a day, but
   it creates two sources of truth. Lean: persist, but treat offsets as primary
   and regenerate on constraint change.
3. **Multi-day driving splits** — who decides a day ends? Currently
   `break_every_hours`. Real answer involves the meal budget, the arrival
   constraint and the hotel. That's `PlanDayBuilder`, and it's the first real
   piece of logic to write.
4. **Timezone handling.** `arrive_at` needs tz-aware datetimes; a route crossing
   zones changes the answer mid-drive. Not modelled at all yet.
5. **What happens to the LLM?** It's good at phrasing ("we'll stop for lunch
   around 11:30 because the kids will need a break") and bad at arithmetic. Keep
   it for prose + candidate ranking; take every number from `routing`/`geocoding`.

---

## Suggested build order

1. `PlanStop` / `RouteCursor` / `PlanDay` as dataclasses + `to_dict`/`from_dict`
2. `PlanStore` (SQLite, per the vacation store pattern)
3. `render_table()` — **proves the data model before any planning logic exists**
4. ~~`DayWindow`~~ ✅ **DONE** — `src/llm/day_window.py`, 105 tests
5. ~~`Route.offset_of()` + `point_at_distance()`~~ ✅ **DONE** —
   `src/llm/routing.py`, including `match_place()` and `push_past()`
6. `PlanDayBuilder` — offsets → days, using `suggest_breaks()` + `break_interval_s()`
5. Exit-window search: `exits_between()` → `geocoding.search()` per exit
   (warn the user with `estimate_lookup_seconds()` first — 1 req/sec is slow)
6. Candidate filter: `dislikes` + day budget
7. Map rendering via Gradio's `gr.Map` (already a dependency)
8. Replan operations: `advance_cursor()`, `shift_origin()`, `insert_stop()`
9. The single "adjust this day?" exchange, with per-day overrides
