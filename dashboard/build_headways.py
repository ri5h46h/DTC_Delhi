#!/usr/bin/env python3
"""
build_headways.py - how often does a bus of each route_id really run? (used by the journey planner for waiting times)

It reads the runs files made by eta/build_arrivals.py (data/arrivals/<date>_runs.csv.gz), counts the different trips that
started in every hour for every route_id, and averages over the days. The planner then uses half the usual gap between
buses as the waiting time when no live bus is known (same rule as the hackathon project, but with OUR collected data
and not the timetable, because the timetable does not match the real buses well).

Only hours that were really collected are used: our days cover different hours, so an hour counts for a day only if
at least MIN_RUNS_HOUR runs (all routes together) were seen in it. A route with no trip in such an hour counts as 0.

Run from the project folder:
    uv run python dashboard/build_headways.py                 all days in data/arrivals/
    uv run python dashboard/build_headways.py --selftest      small test with made-up files

Writes  data/headways.csv.gz    route_id, daytype (weekday / weekend), hour (IST), trips_per_hour, days
        data/headways_info.json  days used, which hours are covered for weekday / weekend
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

IST_OFFSET = 19800
MIN_RUNS_HOUR = 100        # runs (all routes) needed in an hour of a day to call that hour "collected"
ROOT = Path(__file__).resolve().parents[1]


def read_runs(path):
    d = pd.read_csv(path, dtype={"route_id": str, "trip_id": str, "run_id": str})
    ok = pd.Series(True, index=d.index)
    for col in ("usable", "direction_ok"):
        if col in d:
            ok &= d[col].astype(str).str.lower().isin(["true", "1", "1.0"])
    d = d[ok & d["t_start"].notna()].copy()
    d["trip"] = d["trip_id"].where(d["trip_id"].notna() & (d["trip_id"] != ""), d["run_id"])   # runs cut by a gap share their trip_id
    ist = d["t_start"].astype(float) + IST_OFFSET
    d["day"] = np.floor(ist / 86400).astype(int)
    d["hour"] = (np.floor(ist / 3600) % 24).astype(int)
    return d[["route_id", "trip", "day", "hour"]].drop_duplicates()


def build(arrivals_dir, out_dir):
    files = sorted(Path(arrivals_dir).glob("*_runs.csv.gz"))
    if not files:
        raise SystemExit(f"No *_runs.csv.gz files in {arrivals_dir}. Run  uv run python eta/build_arrivals.py run  first.")
    d = pd.concat([read_runs(f) for f in files], ignore_index=True)
    d["weekend"] = ((d["day"] + 3) % 7) >= 5                          # day 0 = 1 Jan 1970, a Thursday (weekday 3)
    per_hour = d.groupby(["day", "hour"]).size()
    covered = per_hour[per_hour >= MIN_RUNS_HOUR].reset_index()[["day", "hour"]]
    covered["weekend"] = ((covered["day"] + 3) % 7) >= 5
    n_days = covered.groupby(["weekend", "hour"]).size().rename("days").reset_index()          # collected days per hour and day type
    d = d.merge(covered, on=["day", "hour", "weekend"])               # only trips in collected hours
    counts = d.groupby(["route_id", "weekend", "hour"]).size().rename("trips").reset_index()
    out = counts.merge(n_days, on=["weekend", "hour"])
    out["trips_per_hour"] = (out["trips"] / out["days"]).round(3)
    out["daytype"] = np.where(out["weekend"], "weekend", "weekday")
    out = out[["route_id", "daytype", "hour", "trips_per_hour", "days"]].sort_values(["route_id", "daytype", "hour"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "headways.csv.gz", index=False)
    info = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "files": len(files), "routes": int(out["route_id"].nunique()),
            "covered_hours": {("weekend" if w else "weekday"): sorted(int(h) for h in n_days[n_days["weekend"] == w]["hour"])
                              for w in (False, True)},
            "min_runs_hour": MIN_RUNS_HOUR}
    (out_dir / "headways_info.json").write_text(json.dumps(info, indent=1))
    print(f"{len(files)} days, {info['routes']} routes -> {out_dir / 'headways.csv.gz'}")
    print(f"collected hours  weekday: {info['covered_hours']['weekday']}")
    print(f"                 weekend: {info['covered_hours']['weekend']}")
    return out, info


def selftest():
    """Made-up days: route A runs every 20 min (3 trips/hour) in hours 8-10 on 2 weekdays; route B once an hour; hour 11 has too few runs."""
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for day_no, date in enumerate(["2026-11-02", "2026-11-03"]):                       # Monday, Tuesday
            base = pd.Timestamp(date, tz="Asia/Kolkata").timestamp()
            rows = []
            for hour in (8, 9, 10):
                for j in range(3):
                    rows.append(("A", f"A_{hour}_{j}", base + hour * 3600 + j * 1200))
                rows.append(("B", f"B_{hour}", base + hour * 3600 + 600))
                for j in range(MIN_RUNS_HOUR):                                           # filler routes so the hour counts as collected
                    rows.append((f"F{j}", f"F{j}_{hour}", base + hour * 3600 + 5 * j))
            rows.append(("A", "A_11", base + 11 * 3600))                                  # hour 11: only one run -> not collected
            d = pd.DataFrame(rows, columns=["route_id", "trip_id", "t_start"])
            d["run_id"] = d["trip_id"] + "_r0"
            d["usable"], d["direction_ok"] = True, True
            dup = d.iloc[:5].copy(); dup["run_id"] += "_cut"                              # a run cut by a gap: same trip, must count once
            pd.concat([d, dup]).to_csv(t / f"{date}_runs.csv.gz", index=False)
        out, info = build(t, t / "out")
    a = out[(out.route_id == "A") & (out.hour == 9)]
    b = out[(out.route_id == "B") & (out.hour == 9)]
    assert len(a) == 1 and abs(a.trips_per_hour.iloc[0] - 3.0) < 1e-6, a
    assert len(b) == 1 and abs(b.trips_per_hour.iloc[0] - 1.0) < 1e-6, b
    assert (out.hour == 11).sum() == 0, "hour 11 was not collected and must not appear"
    assert info["covered_hours"]["weekday"] == [8, 9, 10] and info["covered_hours"]["weekend"] == []
    assert set(out.daytype) == {"weekday"}
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arrivals", default=str(ROOT / "data" / "arrivals"))
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        build(a.arrivals, a.out)


if __name__ == "__main__":
    sys.exit(main())
