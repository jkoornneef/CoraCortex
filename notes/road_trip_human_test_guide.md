# Road Trip Planner — human test guide

Written 2026-10-03; updated **2026-10-04** (rejection flow + generic picker).

**Six stages, about fifteen minutes total.** Stages 1–3 check the arithmetic,
Stage 4 checks that plans survive a restart, Stage 5 is the hotel picker,
Stage 6 is the exits (optional).

> ⚠️ **New since 2026-10-03 — please test Stage 7 especially.** Rejecting a
> place ("not Cici's") now asks *how long* to remember it, and a rejection can
> be permanent. That whole flow is new and untested in the real app.

---

## Before you start

```powershell
.\start_venv.bat          # activates .venv
```

Then launch the app however you normally do — `run_windows.bat`, or
`.\.venv\Scripts\python.exe -m src.main`. You get a Gradio chat window in your
browser.

> 🌐 **The planner talks to the internet.** Every plan calls Nominatim (to turn
> "Baltimore MD" into coordinates) and OSRM (for the road route). Both are free
> public services with no key. Roughly one second per lookup. This is normal and
> unavoidable — a road trip that invents its own distance is the thing this work
> set out to stop.

> ⚠️ **A turn can take 15–25 seconds.** Ranking hotels/attractions/restaurants
> is three separate model calls, and each one shows its own progress label.
> That is the app working, not hanging. If a turn sits on one label for more
> than ~60 seconds, that is a real problem — write down which label.

---

## The one thing to watch for

**Do the arithmetic on every row.** The `Drive` column plus the `Leave` time
should land on the `Finish` time.

> Leave 08:00, Drive 3.1h, Finish 11:06 ✓ — that's 3h06m. Correct.
>
> Leave 08:00, Drive 1.0h, Finish 16:00 ✗ — that would be eight hours for an
> hour's drive. **This exact bug existed and was fixed on 2026-10-03.** If you
> see it, something has regressed.

This is the single highest-value check you can do, because the failure mode is
*quiet*: every number is individually plausible, and the table looks completely
professional while being wrong. You are the only thing standing between that and
shipping.

### ⚠️ And check that nothing was added you didn't ask for

**The second thing to watch for is a stop nobody requested.** This is not
hypothetical — it happened, and it is the reason the rule exists.

> **2026-10-03.** *"Plan me a drive from Baltimore MD to Washington DC on
> 2026-10-15"* returned a 1h01m drive, an arrival of **9:00 AM**, a **30-minute
> Waffle House stop**, and a **3-hour stop at the National Mall & Memorial
> Parks** — with an *Accommodation Suggestion* for a Washington hotel. None of
> that was asked for. The arithmetic only added up to 12:31, so the 9:00 arrival
> was wrong twice over.

The cause was not a bad model. It was **code believing the model about something
code already knew**. The travel time is measured from the road network; the
schedule is built from it. The LLM's stops were then merged into that schedule
*after* the clock was computed, so they were stops the timeline did not contain.

Now:

- **The schedule is code-owned.** Stops in the itinerary come only from measured
  legs (rest breaks) or from you, via `add_stop`.
- A place the model names appears only under **`suggested_places`**, clearly
  marked *not part of the schedule*, and never with a duration.
- A leg with no stops says so in words — **"no stops on this leg"** — because a
  blank in an otherwise complete itinerary is an invitation for a small model to
  invent a landmark.

✅ **Check:** for a short drive, the answer should say it is driving straight
through. If you see a museum, a landmark, or a restaurant presented as something
the plan *stops at*, that is a regression.

> A 1-hour drive plans **no stops at all** — there is nothing to break for. A
> place you then want (Alexandria? the Pentagon? a museum?) is added by you, on
> purpose.

### Also watch the progress badge

Above the chat box there is now a **progress badge** — a small coloured pill that
appears the moment you send a message and changes as the app works:

> 🧭 Understanding your message → ⚙️ Working on it → 🛣️ Planning the route →
> 📡 Fetching details → ✍️ Writing a response → ✅ Done (then it disappears)

⚠️ **During ranking the badge deliberately changes label three times** —
"**Ranking hotels**", "**Ranking attractions**", "**Ranking restaurants**".
That is one real model call per category, not three stages of one call. If it
stays on one of those labels, it is still working. This is the "don't let the
llm go wild" change: one combined "rank hotels and restaurants and
attractions" call times out and returns a blended, partly-invented answer.

✅ **Check:** the stages should *change* while the answer is being built, and the
badge should go **empty** once the answer arrives. A badge stuck on one stage
means the app is genuinely stuck there; a badge that never appeared at all means
the wiring is broken.

You can watch the same thing without the browser:

```powershell
.\.venv\Scripts\python.exe scripts\check_progress_live.py
```

That starts a throwaway server, fires a real chat, and polls the status endpoint
while it runs. It prints each distinct stage as it appears.

> ⚠️ **One badge, one user.** The badge is keyed by conversation, and Gradio
> uses a single fixed id (`gradio-main`), so the local chat shows whatever the
> app is doing — including work started by the email or API channel. That is
> deliberate for a single-user local app, but if you ever run this for more
> than one person it would show another user's stage.

---

## Stage 1 — a short hop (2 min)

> **"Plan me a drive from Baltimore MD to Washington DC on 2026-10-15"**

Expected:

```
Distance: ~39.5 miles, ~1.01 hours driving
Duration: 1 day
Distances and times are measured from the road network, not estimated.
```

Then: **"show me the table"**

```
| Date | Leave | From | Status | To | Drive | Finish | Notes |
|---|---|---|---|---|---|---|---|
| 2026-10-15 | 08:00 | Baltimore | current | Washington | 1.0h (39 mi) | 09:00 |  |
```

✅ **Check:** 08:00 + 1.0h = **09:00**. This is the row that used to say 16:00.
✅ The "measured from the road network" sentence means routing worked. If you
see that line, real data came back.

---

## Stage 2 — crossing a state line (2 min)

> **"Plan me a drive from Baltimore MD to Richmond VA on 2026-10-15"**

Expected:

```
Distance: ~147.1 miles, ~3.1 hours driving
| 2026-10-15 | 08:00 | Baltimore | current | Richmond | 3.1h (147 mi) | 11:06 |  |
```

✅ **Check:** 08:00 + 3.1h = **11:06**. Correct.
✅ It says **Richmond, Virginia** — not Richmond, Australia.

⚠️ **This stage exists because of a real bug.** Nominatim's rank-1 answer for
"Richmond VA" was *"Richmond Vale, New South Wales, Australia"*. The safety
guard caught it, but the app then reported **0 miles** — technically safe,
practically useless. It's fixed by retrying without the state token and picking
the candidate that matches the state you asked for.

**If this stage shows 0 miles again, the retry ladder has regressed.** That's
the report I'd most want.

---

## Stage 3 — two days (3 min)

> **"Plan me a drive from Baltimore MD to Raleigh NC on 2026-10-15, max 6 hours
> driving per day"**

Expected:

```
Distance: ~300.2 miles, ~6.21 hours driving
Duration: 2 days

| 2026-10-15 | 08:00 | Baltimore | current | (blank)     | 6.0h (294 mi) | 14:00 |  |
| 2026-10-16 | 08:00 | (blank)    | planned | Raleigh     | 12m (7 mi)    | 08:12 |  |
```

✅ **Check both:** 294 + 7 = **301 ≈ 300** total miles. The days must add up.
✅ 08:00 + 6.0h = **14:00**, and 08:00 + 12m = **08:12**.
✅ Day 2 is short. That's correct — it takes whatever's left over. A planner
that spreads 6.2 hours evenly over two days is hiding the fact that day 2 is
nearly free.

**Note the blank cells.** The route knows *where* day 1 ends, but only as a road
name — so day 2's "From" is empty and day 1's "To" is empty. That's a known gap
(needs reverse-geocoding the boundary), not a bug.

---

## Stage 4 — persistence and editing (2 min) ✅ NEW

Plans now survive a restart, and your corrections stick.

> **"Plan me a drive from Baltimore MD to Richmond VA on 2027-01-15"**

Then: **"show me the table"**, then **"list my plans"**, then
**"add a stop called Cici's Pizza for 45 minutes on day 1"**, then
**"remove the Cici's stop"**.

✅ **Check:**
- **Stop the app. Start it again.** Then: **"show me the table"** — the plan
  should still be there, with Sunoco and the rest. This is the headline fix:
  before 2026-10-03 the plan vanished on restart.
- After removing Cici's, it should be gone from the table **and** remembered,
  so a later plan doesn't offer it again.
- **"list my plans"** shows the saved plans, newest first.

⚠️ **This stage exists because of a real bug found on 2026-10-03.** Adding a
stop used to change the plan in one place but not the other — so it appeared
when you asked for the plan and vanished from the table. And a removed place
came back on the next plan, because the rejection was never recorded.

---

## Stage 5 — where you'll sleep (3 min) ✅ NEW

The planner now *proposes* overnights from the exit corpus, and you pick.

> **"Plan me a drive from Washington DC to Miami FL on 2027-02-10"**
> Then: **"where should I stay the first night?"**

You should get a list of real hotels near where day 1 ends, each showing how
far from the exit it is and roughly how current the listing is.

✅ **Check:**
- **The list is real.** Names, distances, and links must match what the link
  says when you open it. A hotel that doesn't exist is worse than no list.
- **Say a number.** Reply **"2"** (or just click the second button). The hotel
  is added to day 1 as an overnight.
- ⚠️ **The arrival times must not move.** Adding a hotel names where the day
  *ends*; it does not spend time. If every row shifts, say so — that was a real
  bug where a 12-hour stay pushed the finish to 04:00 the next morning.
- **Name your own hotel.** Reply with something not on the list, e.g.
  *"The SpringHill Suites, 123 Main St"*. It should be added **exactly as you
  typed it**, not snapped to the nearest match. Being "helpful" by substituting
  a different property is the failure we're guarding against.
- **The offer changes nothing on its own.** After asking, look at the table —
  it must be byte-identical until you actually choose.

⚠️ **This stage exists because of a real bug found on 2026-10-03.** Two, in
fact. The reply was being resolved against a *recomputed* day 1 instead of the
day you were actually shown — so answering "2" added a hotel literally named
`2`. And the free-text guard was inverted, so naming your own hotel was always
refused while a strict list silently invented one.

**Note:** you can only be offered an overnight for a day that **isn't the
last** — the last day ends at your destination. On a short trip there is
correctly nothing to suggest, and it will say so rather than inventing a stop.

---

## Stage 7 — rejecting a place, and how long (3 min) ✅ NEW 2026-10-04

Turning a place down now works on the places the planner **suggests**, not just
on stops you added yourself. And it asks how long to remember the rejection —
but only when your own words don't already say.

> **"Plan me a drive from Washington DC to Miami FL on 2027-02-10"**
> Wait for it to finish (three ranking calls: hotels, attractions, restaurants).
> Then: **"not Cici's"**

✅ **Check the first case — you said why, so it must NOT ask:**

> **"not cici's, it's closed"**

Expected: removed, and a reply saying it won't suggest it **on any trip**. **No
buttons should appear.** Your sentence already said it's permanent.

⚠️ If buttons appear after you said "it's closed", that's a bug — it's asking a
question your own sentence answered.

✅ **Check the second case — no reason given, so it asks:**

> **"not cici's"**

Expected:

```
Removed 1 stop(s): Cici's Pizza. I won't suggest it again on this trip —
tell me if that should last longer.

How long should I remember that Cici's Pizza is out?
[Just today]  [This trip]  [All trips]
```

Then try **each** of the three:

| Click | Should happen |
|---|---|
| **Just today** | Removed, asked nothing since. It should appear **again** if you re-plan the same route. |
| **This trip** | Recorded for this trip only. Gone on a *new* trip. |
| **All trips** | Written to `travel/trip-preferences.md`. Gone **permanently**. |

✅ **Check the rejection actually takes effect.** After rejecting a restaurant,
plan **another** route through the same exit. It should not be offered again.

⚠️ This is the single most important check in this stage. The rejection was
recorded correctly but **never read back** for months — storage that looks like
a feature. If Cici's comes back, that's a regression.

✅ **Check "Just today" really means today.** Pick *Just today*, then re-plan
the same trip. The place should come back. If it stays gone, "just today" has
quietly become "forever" — a worse bug than not recording it at all, because
nothing on screen says so.

⚠️ **This stage exists because of two real bugs found on 2026-10-04.**

1. Rejecting a *suggested* place did nothing. `remove_stop` only looked at
   `stops`, and the places ranking produces are `suggested_places` — so the
   whole feature was unreachable in the case it exists for. Every test passed,
   because every test added the place with `add_stop`.
2. Rejections were stored and never consulted. Ranking built its candidate list
   without ever reading `dislikes`, so a rejected place was re-offered.

**Note:** this only works when the app is in the **preparation** phase (the trip
has a confirmed itinerary and bookings marked done). On a brand-new trip the
planner may route your message through the model instead — which reaches
`remove_stop` but **cannot ask the follow-up question**. If "not Cici's" draws
no buttons, check which phase you're in before calling it a bug.

> ⚠️ **How a rejection is recognised is deliberately simple.** Cora matches on
> keywords ("not", "skip", "avoid") plus a place-shaped word, rather than asking
> a model what you meant. That is a deliberate trade: it's free, but it means an
> **unusual phrasing is silently dropped** — you'd just get the default menu,
> with no message saying "I didn't catch that".
>
> So this stage doubles as a **phrasing test**. Try some ways you'd *actually*
> say it, and especially some awkward ones. If several reasonable phrasings get
> lost, tell me — the fix is a proper intent classifier, not a longer keyword
> list (a keyword list grows forever and still misses). That would add a model
> call to every turn, which is why it isn't the default.

---

## Stage 6 — the exits (optional, uses the internet)

**The exits are already imported** (2026-10-03): **883 exits / 41,213 places**
for I-95 — about 47 venues per exit. Check:

```powershell
.\.venv\Scripts\python.exe -c "from src.llm.exits import get_store; s=get_store(); print(len(s.find_corridor('i-95')), 'exits')"
```

You should see **883**. If you see 0, run the importer (below).

To re-import (only if needed — it hits a third-party site):

```powershell
.\.venv\Scripts\python.exe scripts\import_exits.py --dry-run i-95   # no network
.\.venv\Scripts\python.exe scripts\import_exits.py i-95            # ~15 min, 1 req/sec
```

⚠️ **This hits `pit-stop-app.com`**, a small third-party site run by one person.
They've documented being penalised by an over-eager crawler before, so the
importer is deliberately slow and resumable. **Run it once, then stop.**

**Re-importing is safe and does not duplicate.** `add_exit` upserts on the exit
key: a re-run refreshes that exit's timestamp and replaces its places in place.
So a venue confirmed this year never creates a second row, and a place that has
since closed disappears rather than lingering.

**What's still honest about this:** the exit data is real and imported, and the
matching pipeline is tested. The planner **does** now offer venues — ranked by
one narrow model call per category (hotels, attractions, restaurants), shown as
*suggestions* rather than stops. What it still cannot do is attach a venue to a
specific exit the traveller asked about ("what's at exit 27?").

---

## What is NOT built yet

So you don't go looking for it:

| Missing | Why it matters |
|---|---|
| **"What's at exit 27?"** | Venues are now ranked and suggested near where a day ends, but there is no way to ask about a *specific* exit by number. Blocked on sparse OSRM exit data, not on the store. |
| **Detour cost** | `geocoding.detour()` exists and is tested but nothing calls it, so we know *what* is near an exit but not *how far off* the highway. |
| **Stop ordering** | Days are cut at a fixed hour cap. It won't reorder your stops to save driving. |
| **Mid-trip updates** | "We lost 3 hours to traffic" — the machinery exists and is tested, but no UI reaches it. |
| **Maps** | No polyline on a map, just the table. |
| **Flights** | Genuinely doesn't exist. Don't ask. |
| **A general "I like / I dislike" editor** | Preferences are learned from rejections, but there's no screen to review or edit `travel/trip-preferences.md`. Edit the file directly for now. |
| **Category-wide dislikes** | "I don't like fish restaurants" can't be recorded — a rejection needs a *name*. Prose preferences are passed to the model as guidance, but nothing filters on them. |
| **Unusual rejection phrasings** | Rejection detection is keyword-based, not a model call. Free, but an unconventional phrasing is **silently dropped** to the default menu. Stage 7 is the phrasing test — report any that get lost. |
| **Cross-turn context** | A rejection made in one conversation can leak into the next via the durable preferences page. Being scoped by design, but not yet verified end-to-end. |

---

## If something looks wrong

Fastest check — does the arithmetic hold on every row?

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_plan_render.py tests\test_vacation_planner.py -q
```

For the rejection flow (Stage 7) specifically:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_rejection_scope.py tests\test_rejection_is_enforced.py tests\test_rejection_scope_question.py tests\test_vacation_rejection_routing.py -q
```

Then the whole suite (~2 min):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

**No test touches the network.** Routing and geocoding are injected as stubs,
and the real provider responses are replayed from fixtures in `tests/fixtures/`.
A session-wide fixture in `tests/conftest.py` also redirects the trip-plan store
to a temp database, so no test can write to `data/`. So a full run can't hit
OSRM, Nominatim, or pit-stop-app.com, and can't touch your real trip data — a
green suite means the logic is sound, and any problem you see in the app is
either a provider drifting upstream or something a test doesn't cover.

### ⚠️ If a skill reports `name 'X' is not defined`

**Restart the app.** `run_windows.bat` loads the source once at startup; edits
made after it launched are not picked up.

This exact message was a real bug on 2026-10-03 —
`Skill road_trip_planner failed: name 'logger' is not defined` — and it was
**not** in the road trip code. `src/plugins/skills/base.py` referenced a
`logger` it never defined, on the *success* path of `execute_from_query`, so
every skill using the default entry point failed while all 3441 tests passed.
Worth knowing because the message points at the wrong file: **suspect the base
class, not the skill.**

### ⚠️ If a test writes plans you didn't ask for

One full test run on 2026-10-03 left **40 plans** in your real
`data/trip_plans.db`, because the suite was saving through the module-global
store. Fixed with a session-wide fixture in `tests/conftest.py` that redirects
the store to a temp database.

If you ever see plans in that file that you didn't create, something is
bypassing the fixture — check `git status` for `data/trip_plans.db` before
deleting it, since it's your real trip history.

---

## What to tell me

Most useful, in order of value:

1. **A row where the arithmetic fails.** Depart + drive ≠ finish. Quote the row.
2. **A plan that vanished after a restart** — or reappeared when it shouldn't.
3. **A place resolved to the wrong city.** Especially "City ST" forms — those
   are the fragile ones.
4. **A removed stop that came back** on a later plan.
5. **Total miles ≠ sum of the days.** Always worth a glance.
6. **The exact text of any `name '...' is not defined`** — that's a missing
   import somewhere, and the traceback names the file.
7. Anything that just looks off, with no theory attached. Those are usually the
   interesting ones.
