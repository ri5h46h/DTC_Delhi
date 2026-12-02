# Dashboard (version 1: stop board)

A small web dashboard on top of our own parts. Nothing in `explorer/` or `eta/` is changed.

| Part | File | What it does |
|---|---|---|
| Engine | `core.py` | Uses the explorer (road shapes, history table, AI ETA, feed with fallback) and returns the stop board as plain data, in the same JSON shapes as the hackathon API |
| API | `app.py` | FastAPI wrapper: `/live/stop`, `/stops`, `/stops/near`, `/route/pattern`, `/live/status`, `/health`, docs at `/docs` |
| Page | `web/index.html` | The hackathon page (same look), Leaflet map, tabs: Stop board (done), Plan a trip (preview, next step) |
| Start | `run.py` | `--demo`, `--no-ai`, `--using-otd`, `--no-shapes`, `--gtfs`, `--models`, `--eta-table`, `--refresh`, `--port` |
| Tests | `test_core.py` | 34 checks in demo mode |

Run from the project folder:

    uv add fastapi uvicorn                      # once
    uv run python dashboard/test_core.py        # tests (no keys needed)
    uv run python dashboard/run.py --demo       # fake buses, open http://127.0.0.1:8000/   (API docs: /docs)
    uv run python dashboard/run.py              # live: needs .env keys, gtfs/, data/eta_table.csv.gz (models/ for the AI ETA)
    uv run uvicorn dashboard.app:app --reload   # live, the same command style as the hackathon project
    DASH_DEMO=1 uv run uvicorn dashboard.app:app --reload   # demo, same style

Rules kept: no "late by X min" against the timetable (trip ids do not link); the speed field of the feed is not used.
