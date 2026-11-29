# Vacation Planner Plan

Follows the "code first, LLM second" rule in [AGENTS.md](../AGENTS.md). Code owns
facts, structure, distances, schedules and state. The LLM only proposes ideas,
parses free text, and writes prose that is verified against code-held facts.

## Layering

"Road trip is the destination" sits on top of the road-trip plugin plan. The
coordinator (vacation orchestrator) owns discovery: where to go, which stops,
which route shape. It then calls the road-trip planner once per leg/segment.
The road-trip planner keeps owning lodging, day splits, timing and rendering
within a segment.

## 1. Current status

Implemented (`src/plugins/orchestrators/vacation/planner.py`):

- Persisted trip state (`TripStore`), phase machine, check-ins.
- Itinerary / email handling.
- Calendar and todo side effects.
- Preparation handlers (road trip, packing list, final checklist).

Not done for the coordinator role:

- [ ] Reservation data has no dedicated capture / manage workflow.
- [ ] The final checklist is generic. It does not reliably check schedule
      dependencies (hotel before an early flight, long-term parking, home
      shutdown tasks).
- [x] Excursion discovery shortlist is implemented for named destinations and
  cruise ports. It persists ranked places, status decisions, source URLs,
  resolved coordinates, and return-time feasibility. Vendor booking is not part
  of this discovery workflow.
- [ ] No distance-budgeted route proposal for "road trip is the destination".

These stay open until implemented and tested. Do not check them off early.

## 2. Vacation types

Transport mode:

1. Road trip
2. Flight
3. Short road trip, then flight (drive to a gateway airport or port)

Destination level 1 (the trip's anchor):

- Resort
- All inclusive
- Theme park
- Cruise
- Resort + cruise
- Theme park + cruise
- The road trip is the destination

Destination level 2 (things inside the anchor):

- Ports during a cruise
- Multi-theme-park trips
- Excursions at a resort, all inclusive, or cruise port

Model this as `mode` x `anchor` x `sub_items[]`. Sub-items are optional and hang
off a specific anchor segment (a port, a park day, a resort day).

## 3. Road trip as the destination (discovery flow)

### 3.1 Intake: "what did you have in mind?"

Free-text answers might be:

- A direction: "drive west".
- A region or loop: "Florida and back", "Rocky Mountains", "Quebec".
- A landmark: "Mount Rushmore".
- A must-see: "I want to drive through Frankenmuth".

Code extracts and stores structured intake:

| Field | Example | Source |
|---|---|---|
| duration_days | 7 | user text |
| direction_or_region | west / Florida | LLM parse, then geocoded by code |
| must_visit[] | Frankenmuth | LLM parse, geocoded by code |
| origin | home | profile / memory |
| party, budget, pace | optional | questions, one at a time |

Ask follow-ups one at a time. Always ask "anything in particular you want to do
or see?" and treat answers as hard constraints (must_visit) that are placed
before any suggestions.

### 3.2 Distance budget (code)

For an N-day trip:

- Driving share about 75%, attraction share about 25% of total trip time.
- "1 week, drive west" means at most about 2.5 driving days each way.
- `max_one_way_distance = driving_days_each_way * max_drive_hours_per_day * avg_speed`,
  with the daily limit coming from `skills.road_trip_planner` config
  (the orchestrator must not override it; see memory note on Bug 3).
- This is a ceiling, not a target. Out-and-back is the default; loops
  (return by a different route) are an option that changes the math.

Open question: is the 75/25 split a default the user can change ("I love
driving", "I want to be at the destination 4 days")? Proposal: yes, a
`driving_share` parameter with 0.75 default.

### 3.2a Route shape: out-and-back vs. loop

- Out-and-back: same corridor both ways. Simple, and sometimes the only
  sensible choice (e.g. Trans-Canada Hwy 2 to the Canadian Rockies and back).
- Loop: different corridors out and back (e.g. through Canada out, northern
  US back). Doubles the attractions available, but:
  - distance is no longer symmetric, so budget per direction separately;
  - the far point must be reachable from both corridors;
  - border crossings change the document, currency, insurance, phone and
    fuel-cost checks (section 5);
  - the return corridor needs its own attraction search and fit check.
- Shape is a user choice shown with numbers (total miles, driving days per
  leg), not something the LLM picks. Present both when both are feasible.

### 3.3 Candidate routes (code)

1. Compute a target radius from the budget.
2. Pick 2-3 candidate far points in a bearing fan (straight west, WNW, WSW
   for "west"). For named regions, the far point is the geocoded region.
3. Route each with the existing routing module (cached).
4. Any must_visit that is off a candidate route is tested as a detour; routes
   that cannot absorb it within budget are dropped or flagged.

### 3.4 Attractions along each route (facts from data, not LLM)

- Pull "big attractions" within a corridor of each route from the existing
  geo / web-search / wiki sources, with the source recorded per item.
- The LLM may rank or describe, but must not invent stops. Add a verification
  round-trip (minimal LLM call, no tools, no history) that checks any prose
  against the code-held list, as in the road-trip plugin.
- Each attraction carries: location, detour minutes off route, typical visit
  duration, seasonal / day-of-week hours, cost, source.

### 3.4a Preference loop

Present routes with their attractions. User picks and ranks, for example:

- Route 1: items A, B, C
- Route 2: item D only
- Route 3: four lowest-ranked items

Code then runs a fit check per route and iterates:

- Drive time + visit time + overnight stops vs. available days.
- If the farthest item consumes the budget and leaves no time for anything
  else, say so explicitly with numbers and offer: drop the far item, add a
  day, or shorten the time spent elsewhere.
- Show the trade-off rendered by code (days, hours, miles), never rewritten by
  the LLM.

### 3.5 Hand-off: one road-trip plugin call per segment

The coordinator turns the chosen route into an ordered list of segments:

`origin -> stop 1`, `stop 1 -> stop 2`, ..., `last stop -> origin` (or the
return corridor's stops for a loop).

For each segment, code calls `road_trip_planner` with:

- start location and end location (the attraction or destination);
- start time, derived from the previous segment: previous arrival time plus the
  planned time spent at that attraction (visit duration, or the user's chosen
  time), so the departure lines up with leaving the attraction;
- day window and daily-driving limits from config (not overridden by the
  orchestrator);
- any rejections and preferences already stored for the trip.

Coordinator responsibilities between calls:

- Carry state forward: each segment's arrival (from the plugin result)
  determines the next segment's start. Recompute downstream segments if one
  changes.
- Overnights: the plugin already understands overnight times; a segment that
  crosses a day boundary produces lodging there, and the next segment starts
  the following morning, not right after the visit.
- Time spent at an attraction and opening hours are checked by the
  coordinator; the plugin does not know about them.
- Total check: sum of segments must still fit the section 3.2 budget; if not,
  go back to the preference loop with numbers.
- Persist the segment list and each segment's plugin result in the trip so
  edits (drop a stop, change time spent) re-run only the affected segments.

Start time: already supported by `road_trip_planner` (an existing test plans a
2-day trip starting 4pm on day one), so chaining segments needs no plugin
change for that.

Break, meal and overnight times: the plugin already understands these, so the
coordinator does not need to model them.

Time spent at a stop ("dwell"): not directly tested in the plugin. Plan: the
coordinator adds the time spent to the arrival time and passes the result as
the next segment's start time. Add a test for this chaining in step 6.

## 4. Problems and gaps to work through

Things not yet covered. Each needs a decision.

Road-trip discovery:

- Season and weather: mountain passes closed, hurricane season, heat, winter
  driving on a western route.
- Opening hours / days: attractions closed on certain weekdays or off-season.
- Timed entry or advance booking (national parks, shows) that constrains the
  day on which a stop falls.
- Ferries, tolls, border crossings (Quebec: passport, insurance, currency,
  phone plan).
- Vehicle: EV charging range, rental vs. own car, towing, one-way drop fees.
- Party: kids, pets, mobility; affects drive-hours per day and lodging.
- Budget: fuel, lodging, attraction costs; total vs. per-day.
- Dates flexible or fixed; holidays and school breaks shift prices.
- Overlap with the pace the user actually likes (drive hours per day, rest
  days).
- Return route: out-and-back vs. loop, and whether must-sees fit the return leg.
- Ambiguity: "west" from where; "Rocky Mountains" is a range, not a point.
  Ask or show alternatives, do not guess.
- Conflicting must-visits (Frankenmuth is not on the way west). Detour cost
  must be shown before it is accepted.
- User rejections already stored must be enforced (see rejection-flow notes).

Coordinator role (all trip types):

- Reservation capture: hotel, flight, car rental, cruise, park tickets,
  restaurants, excursions. Fields: type, provider, confirmation number, dates
  and times, location, cost, cancellation deadline, source (email / manual),
  status.
- Reservation management: edit, cancel, mark paid, flag conflicts, flag
  cancellation deadlines as todos.
- Dependency checks (code, not LLM) listed in section 5.
- Time zones and day boundaries (use the existing timezone and day-window
  modules).
- Documents: passports, visas, travel insurance, driver licence (existing
  `document_check_threshold_days`).
- Money: foreign currency, card travel notices, FX (existing FX skill).
- Weather and packing tied to the final itinerary.
- Changes after booking: flight time change in email must re-run dependency
  checks.
- Cruise specifics: embarkation-day arrival buffer, port-day excursions that
  must return before all-aboard time, pre-cruise hotel.
- Theme park specifics: park-day count, hotel location, ticket type, early
  entry, lightning-lane style add-ons.
- Fly + short drive: drive to the airport leaves a buffer; parking duration
  equals trip length.

## 5. Dependency checklist (code-owned rules)

Rules evaluate the stored reservations and produce explicit open items.
A rule is satisfied only by data (a reservation or a user-confirmed "not
needed"), never by the LLM saying it is done.

| Rule | Trigger | Required |
|---|---|---|
| Hotel before early flight | Flight departs before a configurable time, or a drive to the airport longer than a threshold | Hotel night before, or confirmed "not needed" |
| Hotel before cruise | Embarkation day, long drive or flight in same day | Hotel night before or arrival the day before |
| Long-term parking | Trip drives to an airport or port and lasts more than N days | Parking reservation or confirmed alternative |
| Airport transfer | Flight, no own-car arrangement | Ride / shuttle / rental |
| Car rental | Flight destination needs a car and no rental | Rental booked |
| Home shutdown | Trip longer than N days | Mail / package hold, thermostat, water, trash, lights, plants, pet care |
| Pet / person care | Profile has pets or dependents | Care booked |
| Document validity | International | Passport validity, visa, entry requirements |
| Travel insurance | Cruise, international, or high cost | Policy captured or "declined" |
| Cancellation deadlines | Any refundable booking | Todo before deadline |
| Check-in windows | Flight, cruise, hotel | Todo / calendar at check-in open |
| Gaps and overlaps | Any | No night without lodging, no overlapping reservations |

Thresholds live in `config/orchestrator_plugins.json` (`vacation_planner`).

## 6. Proposed phases

1. Discovery: type, anchor, intake (section 3.1).
2. Concept: routes or destinations proposed, ranked, fit-checked (3.2-3.4a).
3. Reservations: capture and manage (new, section 4).
4. Dependency check: rules from section 5; open items listed.
5. Preparation: packing, documents, home shutdown, check-ins (existing,
   extended).
6. In-trip and post-trip: out of scope for now.

The existing phase machine and `bookings_complete` classifier are reused; the
classifier must also be blocked while dependency items are open and surface
them to the user.

## 7. Implementation steps

1. Reservation model and store — implemented
   - Add `Reservation` dataclass and persistence in `TripStore`.
   - Capture from email ingestion and from manual entry.
   - Tests: roundtrip, edit, cancel, conflict detection.
2. Manual and email reservation capture — implemented
   - Email and pasted/manual facts create unconfirmed candidates.
   - User confirmation is required before status becomes `booked`.
3. Conflict and cancellation-deadline checks — implemented
   - Same-type overlapping reservations are detected.
   - Cancellation deadlines become open todo candidates.
4. Dependency rule engine — implemented
   - Pure-code module returning `OpenItem[]` from trip + reservations + config.
   - Replace the generic final checklist with rule output plus the generic
     items.
   - Tests: one per rule, including "satisfied by explicit not-needed".
5. Todo/calendar open-item creation — implemented
   - The final checklist creates todos for blocking dependency items.
6. Booking-completion gate — implemented
   - "Bookings complete" is blocked while dependency items remain open.
7. Replace the generic final checklist — implemented
   - Dependency open items are appended to the final preparation checklist.
8. Discovery intake
   - Structured intake model; LLM parses text, code validates and geocodes.
   - One-question-at-a-time follow-ups.
9. Distance-budget route proposal
   - Budget calculator, bearing fan, corridor attraction lookup, fit checker.
   - Tests with fixed fixtures: provider replay, no network, no browser.
10. Preference loop
   - Ranking input, per-route fit check, trade-off rendering in code.
11. Segment hand-off to `road_trip_planner` (start-time chaining from
   attraction departure, per-segment re-run), then `flight_planner` and
   mixed (drive then fly) composition.
12. Anchor types and sub-items (cruise ports, multi-park, excursions).
13. Config surface for thresholds and `driving_share`.

## 8. Decisions needed

- Is 75/25 a default with user override? (proposed: yes)
- Loop vs. out-and-back: show both when feasible; which is the default? Does
  a border-crossing loop need an explicit confirmation step?
- Is adding the time spent at a stop to the start time enough, or does the
  plugin need its own input for it? (untested)
- Where do attraction candidates come from: web search, wiki, curated list, or
  a combination, and how are they verified?
- How many routes to show (2-3)?
- Which dependency rules are blocking vs. advisory?
- Does "not needed" need a reason, and should it be remembered for future
  trips?
- Build order: reservations and dependency rules first (finishes the
  coordinator role), then discovery? (proposed: yes)

## 9. Testing notes

- No real browser or network in tests. Use injected fixtures and autouse
  fixtures that force them off.
- Tests must check magnitudes (hours, miles, days), not just shape.
- Never write to the real wiki or data directories from tests.



## 10. Summarized "What's Missing"
- Open-ended vacation discovery is now partially implemented with structured
  intake, duration parsing, named-region routing, and route concepts.
- Reservation management is implemented for capture, persistence, review,
  edit, confirm, and discard. It does not yet provide provider-specific booking
  execution or full conflict editing.
- Dependency checking is implemented for overlap, cancellation deadlines,
  early-flight lodging, cruise lodging, transfer, parking, insurance,
  documents, and lodging gaps. Broader pet/person-care and home-shutdown
  data entry remain incomplete.
- Booking execution remains an external-provider gap. Cora records and
  coordinates bookings but does not search or book flights, hotels, cars,
  or excursions.
- ACTIVE and POST_TRIP lifecycle: They exist in the model but have no meaningful active-trip or post-trip handlers.
- Mixed-trip composition: No coordinator-level chaining of cruise/flight/car/drive segments, although standalone road-trip and flight skills exist separately.
- Seasonal and constraint-aware planning: No systematic handling of weather, opening hours, timed entry, ferries, tolls, borders, EV charging, return-route needs, or conflict costs.
- Real time and reservation synchronization: Email itinerary extraction exists, but it does not continuously reconcile flight changes, booking updates, cancellations, or conflicts.

## 11. My assessment
The Vacation Planner is now a working travel-state, discovery, and
reservation-coordination assistant, with code-owned dependency checks.

- Reservation capture, review, edit, confirm, and discard are implemented.
- Code-owned overlap, cancellation, lodging, transfer, parking, insurance,
  document, and cruise/flight dependency items are implemented.
- "Bookings complete" is blocked while blocking dependency items remain open.
- External booking and provider search are still missing.
- ACTIVE and POST_TRIP lifecycle transitions are implemented from trip dates.
- ACTIVE trips can update confirmed flight/hotel date or time and re-run
  dependency evaluation.
- Post-trip review notes and archive status are persisted.
- Mixed-trip segment composition is implemented for ordered drive, flight,
  cruise, and return-leg chains.
- Flight-to-road and road-to-flight transfers use a configurable 0.5–1.0 hour
  buffer. The default is 0.75 hours.
- Specialist calls remain segment-scoped; the coordinator owns sequence,
  deadlines, buffers, and total-fit validation.

## 12. Standalone Road Trip capabilities completed
- Measured routes, geocoding, and route-day splitting.
- A `max_driving_days` constraint, including 3-day planning and infeasible-route rejection.
- Real lodging, meal, rest, and attraction candidates from the highway exit corpus.
- Attraction discovery on request, with ranking that excludes invented places.
- Preference, rejection, and follow-up handling.
- Persisted and editable standalone road-trip plans.

This is not the complete “plan a 3-day road trip out west” feature. It covers
the standalone Road Trip planner, but not the Vacation/Expert discovery and
multi-route coordinator workflow.

## 13. Vacation/Expert discovery workflow incomplete
- The port/destination excursion discovery workflow is implemented: typed
  shortlist persistence, source-backed web discovery, keep/discard/defer/
  reinstate controls, geocoded map pins, port-window feasibility, and a
  Gradio Discovery tab.
- Cruise-line, resort, Viator, taxi, rental, and independent transport options
  remain human choices rather than vendor comparisons.
- Open-ended "what did you have in mind?" intake is partially implemented.
- Structured interpretation of “out west.” is partially implemented.
- Distance-budgeted 2–3 candidate route concepts and numeric budget fit are implemented.
- Candidate route selection is persisted.
- Selected candidates can be handed off as outbound and return Road Trip segments.
- Out-and-back is the default; loops are offered only when routing provides a distinct measured return corridor.
- Distinct loop return corridors are persisted as bounded corridor waypoints and passed into return-segment planning.
- Border-crossing loops require explicit confirmation before handoff.
- Attraction ranking and rejection preferences are persisted and re-fitted against the available attraction-time budget.
- Attraction preference changes re-run the selected segment chain and recalculate dates, dwell, and departure clocks.
- Final trip fit checks compare measured driving totals and selected attraction dwell against the duration budget.
- The default 75/25 driving-versus-attraction calculation is implemented and configurable.
- Ranked attraction suggestions reuse the standalone Road Trip skill's real exit-corpus ranking.
- Attraction dwell fit is code-owned and configurable, with excess options marked deferred.
- Must-see stops are passed as route waypoints when a selected candidate is handed off.
- Multi-attraction outbound and return ordering is implemented as persisted segment chains.
- Dwell-adjusted departure clocks are derived between consecutive segments.
- Return travel starts on the day after outbound arrival at the configured 08:00 default.
- A Vacation-only workspace is visible in the Experts tab while `vacation_planner`
  is selected, with Overview, Itinerary, Reservations, and Checklist subpanels.
- The Reservations subpanel accepts pasted confirmations and file uploads,
  shows candidate reservation tables/cards, and provides save, confirm, and
  discard actions. Extracted source text remains attached to the candidate.

### Generality and known limits
- The discovery and segment-chain implementation is duration- and direction-agnostic.
  It uses the extracted `duration_days` and code-defined direction/bearing values,
  so it is not limited to 3 days or to a western destination.
- The 3-day/495-mile figures in tests and examples are test fixtures, not
  implementation constants.
- `"2 weeks"` is now parsed by the shared time/duration parser as 14 calendar
  days, but the Vacation flow asks whether weekends are included or whether
  "2 weeks" means workdays plus surrounding weekends.
- `"10 working days"` is parsed as 10 workdays and receives an estimated 14
  calendar-day span for planning. Exact start/end dates remain calendar-derived.
- Shared duration parsing now lives in `src/llm/time_duration.py` and is usable
  by Vacation and other trip planners.
- For `"2 weeks"`, the planner preserves an ambiguity and asks whether weekends
  are included as calendar days or the phrase means workdays plus weekends.
- Named regions such as `"Florida"` are resolved as grounded geocoded candidates.
  The planner searches primary, west-side, and east-side variants and refuses
  to route prose-only or unverified region guesses.
- When a name such as `"The Poconos"` or `"Kawarthas"` resolves only to a
  matching place, the planner asks the user to choose and offers a 50 km
  region around that place (center, west side, east side). The point is not
  presented as an exact destination; it is an inferred region candidate.
- Reservation capture, edit, confirm, discard, and source preview are implemented
  in the Vacation workspace.
- Dependency open items are code-owned and block booking completion until
  satisfied or explicitly marked not needed.
- A Map subtab is implemented with a code-owned route/stop payload and
  Leaflet/OpenStreetMap rendering. It includes destination and segment markers.
- Many-to-many candidate comparison is implemented for hotels, flights,
  cruises, rental cars, excursions, and restaurants. Candidates carry source
  URLs, review facts, price, rating, route detour, parking, meals,
  cancellation terms, and arbitrary notes. Ranking uses only supplied evidence
  and configurable traveler priorities.
- Cora and the Experts tab share a `+` attachment control beside the chat
  composer. Supported files use the common text/PDF/email/image/Office
  extraction pipeline. Cora answers generally; an active Expert routes the
  extracted text through that Expert's orchestrator.
- Mixed-trip composition is implemented as ordered road, flight, cruise, and
  return segments. Existing specialists plan each eligible segment; the
  orchestrator owns sequence, transfer buffers, deadlines, and fit alternatives.
- Flight transfer buffers use the configurable 0.5–1.0 hour range, defaulting
  to 0.75 hour. Insufficient chains surface explicit add-time, shorten, or
  replace-leg alternatives.
- Comparison candidates support source and review links. Provider-neutral
  Google Search and Maps research links are available without claiming a
  booking or provider result.
