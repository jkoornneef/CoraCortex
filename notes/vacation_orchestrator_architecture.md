# Vacation Orchestrator — target architecture

**Status: design note, not implemented.** Written 2026-10-03 so that the
road-trip work already in progress lands in the right shape, and so the
orchestrator gaps are written down before they get discovered the hard way.

This is deliberately high level. It records *what the end state is* and *why*,
plus the handful of decisions that are expensive to reverse. Implementation
detail belongs in the code.

---

## 1. The scenario this is designed for

The reference case, used throughout as the test of whether a design fits:

> **A cruise leaving from Miami.**
>
> 1. Trip preparation — travel insurance, passport expiry, vaccines, packing
> 2. Road trip **to** Miami
> 3. The cruise itself
> 4. Excursions, per island
> 5. Road trip **home** from Miami

This is not a contrived example. It is the shape that breaks naive designs,
because it is **one request containing several independent sub-plans, in
sequence, with a hard dependency between them** — and the sub-plans are of
different kinds (a drive, a sailing, a day at a port) that share almost no
data.

### Why the cruise case forces the design

| Feature the scenario demands | Why it is awkward |
|---|---|
| **Two** road trips, not one | Outbound and return are separate plans with separate dates. `Trip.road_trip_id: str \| None` cannot hold two. |
| A drive that **ends** at a cruise port | The port is a terminal, not a hotel. A lodging heuristic that fires on "Miami" must not conclude the user needs a hotel in Miami. |
| A drive that **starts** at a cruise port | Same problem mirrored: disembarkation day, then drive home. |
| Days with **no driving at all** | Sea days. The drive planner's "one day per leg" assumption has nothing to say about them. |
| Sub-plans with **different vocabularies** | A drive has exits and drives; a cruise day has a port, a tender, and a shore excursion. |
| Work that must **finish before** other work starts | Insurance must be bought *before* the drive, not after. |

---

## 2. Shape of the end state

```
                       ┌─────────────────────────────┐
                       │      Vacation Trip          │
                       │  (one request, one entity)  │
                       └──────────────┬──────────────┘
                                      │
                     ┌────────────────┼────────────────┐
                     │                │                │
              ┌──────▼──────┐  ┌──────▼──────┐  ┌──────▼──────┐
              │  Leg[]      │  │  Leg[]      │  │  Leg[]      │
              │  Preparation│  │  Outbound   │  │  Sail       │  …
              │             │  │  drive      │  │             │
              └──────┬──────┘  └──────┬──────┘  └──────┬──────┘
                     │                │                │
              ┌──────▼──────┐  ┌──────▼──────┐  ┌──────▼──────┐
              │ own renderer│  │ ROAD TRIP    │  │ own renderer│
              │ own prompts │  │ PLANNER      │  │ own prompts │
              │             │  │ (component)  │  │             │
              └─────────────┘  └─────────────┘  └─────────────┘
                                     │
                              ┌──────▼──────┐
                              │ plan_render │  ← ONE renderer,
                              │ (canonical) │    used by everyone
                              └─────────────┘
```

### The one architectural rule

> **A sub-plan owns its data and borrows its rendering.**

`road_trip_planner` is a **component**, not a special case. It is called two
ways, and must behave identically in both:

- **Standalone** — the user asks for a drive and nothing else. *(this is how it
  is being developed and tested today)*
- **As a leg of a larger trip** — the cruise orchestrator asks for the Miami
  drive, and the rest of the trip continues around it.

The second use must not be a special branch. If composing a drive into a
cruise needs different behaviour than asking for a drive alone, that is a bug in
`road_trip_planner`, not a feature of the orchestrator.

### The second rule

> **One renderer, many callers.**

There are currently **two independent renderers** for a road-trip plan:

- `src/llm/plan_render.py::render_markdown_table` — pure function of the plan
- `src/plugins/orchestrators/vacation/planner.py::_format_road_trip_plan` — a
  separate, weaker implementation

They are written separately and **will drift**. The second drops times entirely,
has no stop provenance, and renders every stop with the same generic icon. The
orchestrator must call the canonical renderer, not reimplement it.

This is why the render work belongs in `plan_render.py` and not in a reply
formatter: a component that renders its own output cannot be embedded without
its opinions leaking into the host's reply.

---

## 3. What is already correct

Do not rebuild these — they are the reason the component is worth embedding.

- **`TripPlan` is persisted, revisioned and restorable.** A drive survives a
  restart, and an archived revision survives a later edit.
- **`derive_days()` computes the clock from the route.** Leave/Finish are
  derived, not asserted.
- **`render_markdown_table()` is a pure function of the plan.** It cannot
  disagree with the route, because it reads the same offsets the route does.
- **The schedule is code-owned.** LLM-named places live in `suggested_places`
  and never enter the timeline. *(Fixed 2026-10-03 — see
  [[schedule-is-code-owned]]; before that a 1-hour drive acquired a 3-hour
  museum stop.)*
- **Trips have stable identity.** `_trip_id_for()` derives the trip from its
  endpoints, so re-planning updates one trip rather than forking a new one.

---

## 4. Gaps, roughly in priority order

### 4.1 One canonical renderer *(in progress — do this first)*

- Collapse the two renderers into one.
- The chat reply becomes the **table**, not prose about the table.
- **Progressive disclosure**, decided 2026-10-03: the summary and the detail are
  **the same table with two columns removed**, never two renderers.

  | View | Columns |
  |---|---|
  | Summary (default) | `Date \| Leave \| From \| To \| Drive \| Arrive` |
  | Detail (on request) | `+ Status \| Notes` — Notes carries the exact stops |

- No LLM polish pass. A model asked to "make it nicer" can round "1 hour 1
  minute" to "about an hour" — which reintroduces exactly the class of bug we
  just removed. Prose quality is bought with template design, not with a model.
- **Rationale:** the user reads only facts code produced.

### 4.1a Choosing an overnight — a UI-agnostic *choice request* *(new)*

The planner **proposes** overnights from the exit store; the user picks. The
picked hotel then becomes a **named day boundary**, which is what fixes the
blank `From`/`To` cells — OSRM names only the route endpoints, so an interior
point has no name to show unless the traveller supplies one.

> ⚠️ Exit number is **not** a selector. Measured: **583 of 829** exits with
> lodging carry **7 or more** properties. An exit number narrows nothing on two
> thirds of the corridor. It survives only as a locating hint when the user names
> a hotel we cannot match.

**Provisional boundaries are correct and re-splitting is the feature.**
This is what people already do with a map — *"I'm thinking of a stop somewhere
around here"* — then "the other side of Atlanta", "day 2 should be an easy day".
So a provisional boundary is shown, visibly marked, and moving it re-splits every
later day. Budget for that to be fast and obviously correct rather than alarming.

**The contract is data, not widgets.** The skill must not import Gradio, or the
vacation orchestrator cannot embed it:

```python
{
  "success": True,
  "needs_choice": {
     "kind": "overnight",
     "question": "Where do you want to stop tonight?",
     "options": [
        {"ref": "1", "guid": "…", "name": "…", "location": "…",
         "exit_ref": "I-95 exit 133", "distance_mi": 0.4,
         "url": "…", "imported_at": "2026-10-03"},
     ],
     "allow_free_text": True,
     "free_text_hint": "Or name a hotel you have booked",
  },
  "output": "<same content as a text table, for hosts that render only text>",
  "data": <plan, unchanged>,
}
```

- Standalone Gradio app → `gr.Radio(buttons=True)` + a Textbox for "other"
- Vacation orchestrator (chat-only) → prints the options; the user replies "1"
- **Both use the same `ref`/`guid`**, so a token means the same thing in either
  presentation

**Ordering is part of the contract.** Options must be ordered
**deterministically** (`distance_mi`, then name) and the selection token
**carried on the option** — never derived from a list index at parse time.
Otherwise the list re-sorts between turns, "1" names a different hotel, and the
plan silently books the wrong one. This is the same failure class as the
National Mall stop: a plausible-looking specific answer that is wrong.

**Raw OSM lodging data is dirty** and must be filtered before it is shown as
bookable — measured on `data/exits.db`: 7,636 lodging rows across 829 exits, but
including `hotel bar` and `hotel supply service` subtypes, a Masonic lodge, an
Italian American club, an art gallery, and marketing phrases such as
`Discover luxury`. Every proposal carries its source `url` so the user can check
it. Per the staleness decision, age is **labelled**, not used to hide data.

### 4.2 `Trip` is flat; the cruise is a sequence

`Trip` has `ports_of_call: list[str]` and `excursions: list[dict]` as flat
lists, and `road_trip_id: str | None` as a single string.

Needed instead:

```
Trip
  legs: list[Leg]        # ordered, each with its own kind and dates

Leg
  kind:        "prepare" | "drive" | "sail" | "excursion" | "return"
  dates:       start / end
  sub_plan_id: str | None      # → TripPlan.plan_id, when kind == "drive"
  depends_on:  list[str]       # leg ids that must complete first
```

Why:

- **Two road trips** need two `sub_plan_id`s. One string cannot hold them.
- **Ordering is data.** "Insurance before the drive" is a fact about the trip,
  not a control-flow detail buried in a Python `if`.
- **Sea days** are legs too. A cruise day with no driving is a real, plannable
  unit, and modelling it as "a gap in the drive" makes it unplannable.

`model_extra` already provides a forward-compatible escape hatch, so this can
land without a migration — but the flat fields should not be *relied* on.

### 4.3 Ports are strings; excursions are untyped

`ports_of_call: list[str]` cannot answer *"which island are we at on the 4th,
and what did we book there?"*

Needs at minimum: port name, country, arrival/departure dates, and whether the
ship **tenders** (small boats) or docks — which changes what "getting ashore at
8am" means.

Excursions need: port, date, name, whether booked, and cancellation deadline.
The deadline is the whole point; an excursion that must be cancelled by
"tomorrow 6pm" is a *task*, and today it is a dict in a list with no reminder.

### 4.4 The drive's endpoints are not trips

The lodging gate (`destination_is_lodging`) correctly suppresses a hotel when
the destination is already a bed. That is exactly right for *"drive to the
hotel"*.

A cruise adds a case it does not handle: **the destination is a ship.** "Drive
to Miami" and "drive to PortMiami cruise terminal" are the same drive, but the
second must not attract a hotel suggestion, and neither should it be treated as
a multi-day trip needing accommodation.

The general form: **a leg's terminal kind** — `lodging` / `transport_hub` /
`arrival_point` / `nowhere` — instead of the current boolean.

### 4.5 No composition contract

Nothing states what `road_trip_planner` may assume about its caller, or what
it promises in return. Without it, the standalone path and the cruise path
drift apart within a few months.

Proposed, minimal:

**The planner requires:** origin, destination, a date, and (for a clock) a
departure time. Nothing about the surrounding trip.
**The planner promises:** a `TripPlan`, a `plan_id`, and a rendering. It does
**not** touch the caller's `Trip`, create todos, or decide what happens next.
**The caller owns:** ordering, dependencies, and what the user is told next.

> ⚠️ Note the current behaviour violates this. `_handle_road_trip` calls
> `create_todos()` and saves onto the caller's `Trip`. That coupling is exactly
> what makes the component hard to embed; see 4.2.

### 4.6 Phase inference is unstated

`VacationPhase` documents "phase transitions are driven by data completeness,
not rigid rules" — which is a principle, not a specification. Nothing says which
fields imply which phase, so the behaviour is whatever the code happens to do.

Worth writing down explicitly, especially the cruise case: a trip is *booked*
when the cruise exists and the drive legs are planned — not when a checkbox is
ticked.

---

## 5. Deliberately out of scope

Naming these so they are not re-litigated:

- **Multi-modal routing** (flights + drives + transfers as one graph). The
  cruise's sails are a schedule, not a road network. Do not force it into
  `routing.py`.
- **Excursion recommendations from the LLM.** Same failure mode as road-trip
  stops: a small local model will confidently invent an island tour. Advice
  belongs in a clearly-marked field, never in the booked list.
- **Booking anything.** The orchestrator records decisions; it does not
  transact. *(The tool policy already disallows writes for most skills — worth
  keeping that way.)*

---

## 6. How to tell this is working

A single request — *"help me plan a cruise leaving from Miami"* — should
eventually produce, all from code:

1. A preparation checklist with real deadlines derived from the sail date
2. A drive plan to the port, as a table, with times that add up
3. The sailing itself, with ports and dates
4. Excursions per island, with cancellation deadlines surfaced as tasks
5. A return drive plan

…with the road-trip portions produced by **the same component, the same
renderer, and the same guarantees** as when a drive is requested on its own.

If composing the drive requires a different code path than requesting one
directly, we have not built a component. We have built a special case.