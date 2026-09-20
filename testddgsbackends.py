from ddgs import DDGS

backends = ["bing", "yahoo", "google", "duckduckgo", "brave"]

for backend in backends:
    try:
        result = DDGS(timeout=5).text("test", max_results=1, backend=backend)
        print(f"✓ {backend.upper()}: WORKS")
    except Exception as e:
        print(f"✗ {backend.upper()}: FAILS")

print(DDGS().text("what time is it in new york city?", max_results=5, backend="bing"))

"""

(.venv) L:/CoraCortex>python testddgsbackends.py
✓ BING: WORKS
✗ YAHOO: FAILS
✗ GOOGLE: FAILS
✗ DUCKDUCKGO: FAILS
✓ BRAVE: WORKS
[{'title': 'Time in New York, United States now', 'href': 'https://time.is/New_York', 'body': 'Exact time now, time zone, time difference, sunrise/sunset time and key facts for New York, United States.'}, {'title': 'Current Time in New York City, United States (EDT)', 'href': 'https://time.now/new-york-city/', 'body': 'Current time in New York City, United States (EDT, UTC-4). Live clock with seconds, sunrise/sunset, timezone info and daylight-saving status - updated every second.'}, {'title': 'Current Time in New York City - Live NYC Clock', 'href': 'https://global-time.zone/new-york-time.html', 'body': 'See the exact current time in New York right now. Live clock, EST/EDT time zone info, and converter tool.'}, {'title': 'Current Time in New York — Live Clock, Time Zone & UTC Offset', 'href': 'https://www.worldtimenow.net/time/new-york/', 'body': 'What time is it in New York right now? See the live clock, UTC-5 offset, time zone details, and Daylight Saving Time info for New York, USA.'}, {'title': 'What time is it in New York, United States right now?', 'href': 'https://24timezones.com/New-York/time', 'body': 'Exact time in New York time zone now. Official New York timezone and time change dates for year 2026.'}]

(.venv) L:/CoraCortex>

"""