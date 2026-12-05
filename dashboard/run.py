#!/usr/bin/env python3
"""Start the dashboard. Run it from the project folder:

    uv run python dashboard/run.py --demo       fake buses (no keys, no GTFS files needed)
    uv run python dashboard/run.py              live
    uv run uvicorn dashboard.app:app --reload   live, the same way as the hackathon project
Open http://127.0.0.1:8000/  (the options are the same as in explorer/delhi_bus_tui.py)
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                      # .env, gtfs/, models/ and data/ are found from the project folder
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description="Delhi bus dashboard")
    ap.add_argument("--demo", action="store_true", help="use fake buses (no keys, no GTFS files needed)")
    ap.add_argument("--using-otd", action="store_true", help="use the OTD Delhi feed as the main feed")
    ap.add_argument("--no-ai", action="store_true", help="do not use the AI ETA (history ETA only)")
    ap.add_argument("--no-shapes", action="store_true", help="straight lines between stops instead of the road shape")
    ap.add_argument("--eta", choices=["history", "speed"], default="history")
    ap.add_argument("--gtfs", default="", help="GTFS folder (default: gtfs)")
    ap.add_argument("--models", default="", help="folder with the train_eta_v2 files (default: models)")
    ap.add_argument("--eta-table", default="", help="history table (default: data/eta_table.csv.gz)")
    ap.add_argument("--headways", default="", help="bus-gap table (default: data/headways.csv.gz, made by dashboard/build_headways.py)")
    ap.add_argument("--monitor-every", type=float, default=60, help="seconds between the rows of the live monitor history (default 60)")
    ap.add_argument("--refresh", type=int, default=15, help="seconds between feed requests (not below 10)")
    ap.add_argument("--reload", action="store_true", help="restart when a file changes (like uvicorn --reload)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    for var, on in (("DASH_DEMO", a.demo), ("DASH_USING_OTD", a.using_otd), ("DASH_NO_AI", a.no_ai), ("DASH_NO_SHAPES", a.no_shapes)):
        os.environ[var] = "1" if on else ""
    os.environ.update({"DASH_ETA": a.eta, "DASH_GTFS": a.gtfs, "DASH_MODELS": a.models,
                       "DASH_ETA_TABLE": a.eta_table, "DASH_HEADWAYS": a.headways, "DASH_MONITOR_EVERY": str(a.monitor_every), "DASH_REFRESH": str(a.refresh)})
    import uvicorn
    uvicorn.run("dashboard.app:app", host=a.host, port=a.port, reload=a.reload)      # normal uvicorn log lines (INFO)


if __name__ == "__main__":
    main()
