---
name: coffee-brew
description: Turn a coffee dose into a pour-over recipe using the user's remembered brew ratio. Use when the user asks how to brew coffee, or asks to scale a brew recipe.
memory: true
---

<!--
  SAMPLE SKILL — a harmless demonstration of per-skill memory.

  This file is NOT active by default. It lives in /skills.sample, which is
  not a configured skill root, so CoraCortex will not discover it.

  To try it, copy this folder into an active root:

      cp -r skills.sample/coffee-brew skills/

  …then ask something that matches the description, e.g.

      "How do I brew 30 g of coffee?"

  What to watch for
  -----------------
  The FIRST run uses the default 1:16 ratio below, because there is no note
  yet. Tell CoraCortex you actually use a different ratio — "mine is 1:15" —
  and it records that in data/skill_memory/coffee-brew.md. The NEXT run uses
  YOUR ratio, not the 1:16 in this file. That override is the whole point:
  the local note beats the skill document.

  To reset the demo, delete data/skill_memory/coffee-brew.md.
  To remove the skill entirely, delete skills/coffee-brew/ (and the note).
-->

# Coffee Brew

Turn a coffee **dose** (grams of coffee) into a pour-over recipe. The dose
is the only input that affects the numbers; brew time is optional context
that gets reported back, never computed from.

The brew ratio (grams of water per gram of coffee) comes from the local note
below, or the default **1:16** if there is no note.

Steps:

1. Compute total water = dose × ratio. Call `calculate` with a single
   expression string; never do the arithmetic yourself.
2. Split the water into pours. Use three pours: 60% of the water first,
   then 20% each. Give the rounded grams for each pour.
3. Report dose, ratio, total water, and the three pours in a short table.
   State the ratio you used, since it may differ from the default.

Round grams to the nearest whole number. If the user also gives a target
brew time, include it in the table. If they give a time but no dose, ask for
the dose — a ratio alone cannot produce a recipe.
