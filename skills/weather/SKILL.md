---
name: weather
description: Get current conditions and forecast for any location instead of guessing what the weather will be.
---

# Weather

For any question about weather, call `get_weather` before answering. Do not
guess conditions, and do not rely on what you remember about a place.

```
get_weather(location="Reykjavik, IS", scope="daily")
```

- Pass `location` whenever the user names a place, as `City` or `City, CC`.
- Omit `location` to use the user's home location.
- `scope` picks how much to fetch:
  - `current` — right now
  - `hourly` — the next 48 hours, hour by hour
  - `daily` — a 7-day outlook
  - `full` — all of the above (default)

Pick the narrowest scope that answers the question: "is it raining now" needs
`current`, "will it rain tomorrow afternoon" needs `hourly`, and "what's the
week like" needs `daily`. Use `full` when the question is open-ended, such as
"what should I pack".

The result reports `fetched_at` and `age_hours`. When `stale` is true the
refresh failed and cached data is being used — say so rather than presenting
it as current.

For temperatures, do not convert units yourself — use `convert_units`.
