# Dashboard (version 1: stop board + journey planner)

A small web dashboard on top of our own parts. Nothing in `explorer/` or `eta/` is changed.
Monitoring and analytics screens come later.

| Part | File | What it does |
|---|---|---|
| Engine | `core.py` | Uses the explorer (road shapes, history table, AI ETA, feed with fallback). Gives the stop board, the traffic number and the feed status as plain data, in the same JSON shapes as the hackathon API |
| Planner | `planner.py` | Journey search (walk, bus, transfer, walk): up to 3 options, fewest minutes first |
| Bus gaps | `build_headways.py` | Makes a small table `data/headways.csv.gz` (buses per hour per route) from our collected runs. Used for the wait when no live bus is known |
| API | `app.py` | FastAPI wrapper: `/live/stop`, `/stops`, `/stops/near`, `/route/pattern`, `/plan`, `/journeys`, `/live/status`, `/health`, docs at `/docs` |
| Page | `web/index.html` | The hackathon page (same look), Leaflet map, tabs: Plan a trip and Stop board |
| Start | `run.py` | `--demo`, `--no-ai`, `--using-otd`, `--no-shapes`, `--gtfs`, `--models`, `--eta-table`, `--headways`, `--refresh`, `--port` |
| Tests | `test_core.py`, `test_planner.py` | 39 and 41 checks in demo mode |

## How the planner works (short)

- Network: stops, route patterns (road shapes), and the typical stop-to-stop times of our history table.
- Search: one round per bus, so 0 transfers, then 1, then 2. Walking links of up to 400 m let you change between nearby stops.
  Start and end walks up to 1 km (if no stop is that near, the 3 nearest stops are used).
- Leave **now**: ride times are scaled by the live traffic number, and the wait is the time until the next live bus
  (at most 3 times the usual gap). Leave **at HH:MM**: ride times come from the time-of-day factor of the AI tables, and the wait
  is half the usual gap between buses of that route in that hour (15 min if the gap table is missing).
- Each option shows a confidence label from the share of stop pairs that have real data (high >= 80%, medium >= 50%).
- An option that is not at least 1 minute better than a simpler one is dropped.
- No lateness against the timetable is claimed anywhere.

## Traffic number

`traffic x1.534` in the page header = average of (observed / normal) stop-to-stop time of all buses in the last 10 minutes,
from `eta/live_eta.py`. 1 = normal, above 1 = slower. It appears after 100 measurements (about 5-10 minutes after start)
and only when the AI engine (`models/`) is loaded. It is the same idea as in the hackathon project, but calculated from our own model data.

## Run (from the project folder)

    uv add fastapi uvicorn                           # once
    uv run python dashboard/build_headways.py        # once, and again when new runs are collected (small output file)
    uv run python dashboard/test_core.py             # tests (no keys needed)
    uv run python dashboard/test_planner.py
    uv run python dashboard/run.py --demo            # fake buses, open http://127.0.0.1:8000/   (API docs: /docs)
    uv run python dashboard/run.py                   # live: needs .env keys, gtfs/, data/eta_table.csv.gz (models/ for the AI ETA)
    uv run uvicorn dashboard.app:app --reload        # live, the same command style as the hackathon project
    DASH_DEMO=1 uv run uvicorn dashboard.app:app --reload   # demo, same style

Example: `GET /journeys?from=28.6139,77.2090&to=stop:<stop_id>&depart=now` (places are `lat,lon` or `stop:<stop_id>`).

Rules kept: no "late by X min" against the timetable (trip ids do not link); the speed field of the feed is not used.
