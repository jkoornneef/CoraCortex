# Road trip: what is handed to the LLM, and when

Traced from the running system on 2026-10-03, reading the code and one live log
("Plan me a drive from Baltimore MD to Washington DC on 2026-10-15"), which
made **six** LLM calls for one query.

**The short version:** five of those six are defensible or removable. The
problem is not that the LLM is involved — it is that the *provenance of every
fact is flattened into one string* before anything downstream can tell
measured from invented. Details under the diagram.

---

## The flow

> Rendered version: `notes/images/road-trip-llm-handoff.png` — regenerate with
> `mmdc -i diagram.mmd -o out.png -b white` (validated against mermaid v11).

```mermaid
flowchart TD
    U(["User: 'plan a drive from Baltimore MD<br/>to Washington DC'"])

    subgraph ROUTE["ROUTING — who even handles this?"]
        AC["<b>① Action classifier</b><br/><i>src/query/action_classifier.py</i><br/>LLM · mistral · tools=[]"]
    end

    subgraph DISPATCH["DISPATCH — which skill, which params"]
        EXQ["<b>② Param extraction</b><br/><i>skills/base.py::execute_from_query</i><br/>LLM · mistral"]
    end

    subgraph SKILL["ROAD TRIP SKILL — road_trip_planner.py"]
        direction TB
        GEO["<b>③ Geocode</b><br/>Nominatim search(limit=8)<br/><i>+ plausibility guard + region retry</i><br/><b>→ place_class / is_lodging</b>"]
        ROUTE["<b>④ Route</b><br/>OSRM /route<br/><i>distance, duration, steps</i>"]
        SPLIT["<b>⑤ Split days</b><br/>_split_route_into_days<br/><i>builds TripPlan</i>"]
        STOPS["<b>⑥ Compute breaks</b><br/>_plan_stops_for_leg<br/><i>real PlanStop objects<br/>source=derived</i>"]
        CLOCK["<b>⑦ Derive clock</b><br/>DayWindow.derive<br/><i>depart + wheel + <b>stops</b></i>"]
        TBL["<b>⑧ Render table</b><br/>render_markdown_table<br/><i>stops visible in Notes</i>"]
    end

    subgraph NARRATE["NARRATIVE — what to recommend"]
        NAR["<b>⑨ Narrative</b><br/>_generate_plan_with_llm<br/><i>given measured facts;<br/>must not re-estimate</i><br/>LLM · qwen3.5 · NO tools"]
        RECON["<b>⑩ Reconcile</b><br/>_reconcile_with_narrative<br/><b>measured wins on numbers</b><br/><b>hotels dropped if</b><br/><b>destination_is_lodging</b>"]
    end

    subgraph ANSWER["ANSWER — phrasing"]
        RAG["RAG search<br/><i>0 personal docs found</i>"]
        SYN["<b>⑪ Synthesis</b><br/>response_generator.generate<br/>LLM · qwen3.5 · calculate tool"]
    end

    subgraph MEM["MEMORY — make it durable"]
        WIKI["<b>⑫ Wiki proposal</b><br/>propose_wiki_write<br/>LLM rates its OWN confidence"]
        GATE{"should_auto_promote<br/><i>confidence ≥ threshold?</i>"}
        WROTE[("wiki/travel/<br/>…-road-trip.md<br/><b>WRITTEN</b>")]
    end

    U --> AC
    AC -->|"ActionPlan:<br/>skills=('road_trip_planner',)"| EXQ
    EXQ -->|"{'action':'plan',<br/>'origin':'Baltimore MD',…}"| GEO
    GEO --> ROUTE --> SPLIT --> STOPS --> CLOCK --> TBL
    TBL -.->|"table (currently<br/>NOT in the chat answer)"| NAR
    NAR --> RECON
    RECON -->|"skill result:<br/><b>measured</b> + <b>invented</b><br/>merged as one JSON"| SYN
    RAG --> SYN
    SYN -->|"prose answer"| WIKI
    WIKI -->|"content + confidence=0.95"| GATE
    GATE -->|yes| WROTE
    GATE -->|no| SKIP["discarded"]

    style AC fill:#ffe0b2,stroke:#e65100
    style EXQ fill:#ffe0b2,stroke:#e65100
    style NAR fill:#ffe0b2,stroke:#e65100
    style SYN fill:#ffe0b2,stroke:#e65100
    style WIKI fill:#ffe0b2,stroke:#e65100
    style GEO fill:#c8e6c9,stroke:#2e7d32
    style ROUTE fill:#c8e6c9,stroke:#2e7d32
    style SPLIT fill:#c8e6c9,stroke:#2e7d32
    style STOPS fill:#c8e6c9,stroke:#2e7d32
    style CLOCK fill:#c8e6c9,stroke:#2e7d32
    style TBL fill:#c8e6c9,stroke:#2e7d32
    style RECON fill:#fff9c4,stroke:#f9a825
    style GATE fill:#fff9c4,stroke:#f9a825
    style WROTE fill:#ffcdd2,stroke:#b71c1c
```

🟠 **LLM** · 🟢 **deterministic, verifiable** · 🟡 **the seam** · 🔴 **persisted**

---

## The six LLM calls, and whether they earn their place

| # | Call | Model | Verifiable? | Verdict |
|---|---|---|---|---|
| ① | Action classifier | mistral | Routing choice | **Keep.** Cheap, and a bad route is worse than a bad phrasing. |
| ② | Param extraction | mistral | "Baltimore MD" → field | **Keep, but see below** — it's a real parser wearing an LLM coat. |
| ⑨ | Narrative | qwen3.5 | Hotels, meals, taste | **Improved.** Now *handed the measured facts* and forbidden to re-estimate them. Still invents *existence* for stops — see Tier 3. |
| ⑪ | Synthesis | qwen3.5 | Phrasing only | **Keep.** Pure language work. |
| ⑫ | Wiki proposal | qwen3.5 | Grades itself 0.95 | **The worse problem.** Unchanged. |
| — | `format-response` | qwen3.5 | (skilldoc) | Unrelated extra call. |

**Fully deterministic: ③④⑤⑥⑦⑧.** Nominatim, OSRM, day-splitting, break
computation, the clock, the table. No model involved. That is the part worth
protecting.

> The two task fixes moved work *into* this green band: computing breaks
> (⑥) and deciding that the destination is already lodging (③) are now CODE,
> where they can be verified, instead of LLM output that had to be argued with.

---

## Three things the diagram makes obvious

### 1. The table never reaches the user

`TBL` renders the verified table, and it is **correct** — depart + drive = finish
is pinned by tests. But look at the dotted edge: it goes to `NAR`, and from
there the answer is re-derived from prose. So the thing we carefully computed is
handed to a language model and then *replaced* by the model's phrasing.

The measured plan survives only because `_reconcile_with_narrative` overwrites
the numbers. Its stops and hotels do not.

### 2. Provenance is flattened at `RECON`

This is the load-bearing problem. One JSON blob leaves the skill:

```jsonc
{
  "total_distance_miles": 39.5,        // MEASURED by OSRM
  "days": [{ "stops": [
      { "name": "National Mall" },     // INVENTED
      { "name": "Rest stop MD-155" }   // INVENTED
  ]}],
  "hotel_suggestions": [
      { "name": "The Liaison Capitol Hill" }  // INVENTED — and the trip is 1 day
  ]
}
```

Downstream there is no field that says which is which. `PlanStop` **already has
a `source` field** (`"user" | "suggested" | "derived"`, documented as *"so an
automatic stop is never presented as something the traveller chose"*) — the
planner now **does** set it (Tier 2 done): computed breaks are `source:
"derived"`, narrative additions `source: "suggested"`. What remains is that the
chat answer does not yet *render* that distinction for the reader.

### 3. The confidence that gates memory is self-assessed

`WIKI` asks the model to rate its own output. `GATE` compares that number to a
threshold. **Nothing checks whether the content was verified.**

The prompt requires `sources` to be exact evidence IDs, and the model returned
`["skill:road_trip_planner"]` — a *real* ID, so the rule passed. That single ID
covers 2 measured facts and 2 invented ones. So "Rest stop: MD-155" and "Hotel:
The Liaison Capitol Hill" are now permanent at confidence 0.95, attributed to a
component that verified neither.

---

## The hotel idea — you're right, and it's the right cut

> *if the end location is not a hotel or campground, we can offer to find one*

This works because it separates two things the current design conflates:

- **Searchable** — "is there a hotel near the destination?" has an answer, and we
  can look it up. Nominatim already resolves names; the route already knows the
  destination coordinate.
- **Taste** — "which hotel?" is a judgement call. That's legitimately the LLM's.

Right now both are answered by the same invention. The proposed change makes the
model **rank** hotels we found rather than **name** hotels it recalls — which is
the same fix already applied successfully to routing and geocoding.

Three tiers, in increasing order of what I'd build:

**Tier 1 — sanity gates (small, obviously correct).** ✅ **DONE**
- ~~A 1-day trip has no overnight, so `hotel_suggestions` must be empty.~~
  **This rule was wrong and has been removed.** The plan covers the *driving
  legs*, not the *visit*: a 2h28m drive to Philadelphia is one day of driving
  and can be the first leg of a week-long stay. Enforcing it suppressed hotels
  for exactly the trips that need one — the same category of error as
  inventing one for the trips that don't. Live evidence:

  ```
  destination: Philadelphia, PA  (124.8 mi, 2h 28m)
     has_overnight: False   is_lodging: False   hotels offered: []
  ```

  `has_overnight` is still *reported*; it just no longer *gates* anything.
- ✅ **The destination's own nature gates the hotel, and it is knowable.**
  `Place.is_lodging` reads the captured OSM `element`
  (`hotel`/`motel`/`camp_site`/`guest_house`/…), because `_classify()`
  deliberately collapses all of those into `"poi"`. `Place.place_class`
  preserves the original; geocode cache bumped v2 → v3 so stale entries can't
  report a real hotel as not-lodging. When `destination_is_lodging` is true,
  the model's hotels are **dropped, not annotated**. This is precisely the
  user's rule, implemented in code.

**Tier 2 — provenance (the field already exists).** ✅ **DONE**
- ✅ `source` is now set on every merged stop: `"derived"` for computed breaks,
  `"suggested"` for LLM additions, `"user"` for explicit choices.
- Narrative stops are tagged at reconcile time and cannot relabel a computed
  break.
- Still open: rendering a *suggested* stop as "suggested, not verified" in the
  chat answer (the data model has it; the prose does not use it yet).

**Tier 3 — search instead of invent.** ⬜ **not started**
- When the plan needs lodging, **look it up** — Nominatim for the destination
  area, `geocoding.detour()` (already built and tested, still uncalled) for the
  cost of the detour.
- The LLM then *ranks real candidates* and says why.
- Same shape as `exit_match.py`: the URL/page is the guardrail. A hotel that
  can't be linked to a real listing can't be shown.

### The 8–12 GB constraint — why tiers 1–3 are not optional

The target is the user's own machine, and the model must fit in **8–12 GB**. A
model that size has no reliable knowledge of individual hotels, campgrounds or
restaurants, and nothing up to date. It will emit a *confident, specific,
invented* hotel name — which is worse than no answer at all, because it looks
checkable to the reader.

So the division is forced rather than preferred:

| Layer | Owns | Reason |
|---|---|---|
| **CODE** | distance, duration, departure/arrival, rest stops, day boundaries, whether the destination is already lodging | verifiable against a road network; either exactly right or visibly wrong |
| **LLM** | prose, narrative, taste, ranking real candidates | judgement is what it is actually good at |

**If CODE can know a fact, CODE supplies it and the LLM is not asked.**

---

## What I'd change first

1. **Tier 1** — one-day hotels. Small, unambiguous, visibly correct to a reader.
2. **Tier 2** — `source` on stops. The field is already there and unused.
3. **Show the table** the skill already rendered, instead of letting synthesis
   re-derive it. Cheapest possible win: the verified numbers stop being a
   round-trip through a language model.
4. **Then** Tier 3, and the wiki gate — with travel itineraries excluded from
   auto-promote, since a trip plan is a transient artifact, not durable
   knowledge.

⚠️ Worth noting the existing `wiki/travel/baltimore-to-washington-dc-road-trip.md`
already contains the invented hotel. Other travel pages came through the same
path and may too — worth auditing before trusting any of them.
