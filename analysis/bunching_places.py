#!/usr/bin/env python3
"""
bunching_places.py - WHERE does bunching happen? One row per stop, saved for the History tab of the dashboard.

analytics/monitor_analytics.py says how much bunching each route has, and at which hour, but not at which stop. This script adds the
"where". It uses the very same code for the gaps between buses (load_arrivals and headways of monitor_analytics.py), so a gap is
bunched here exactly when it is bunched there (shorter than 25% of the usual gap of that route, day and hour). The totals must be the same
as in the report, and the script checks that.

It reads  data/arrivals/<date>_arrivals.csv.gz  (and gtfs/stops.txt for the stop names). It writes only  data/analytics/bunching_by_stop.csv.
Nothing else is changed; the numbers of monitor_analytics.py stay as they are.

Run from the project folder (a few minutes for all days, about the same time as monitor_analytics.py):
    uv run python analysis/bunching_places.py
    uv run python analysis/bunching_places.py --date 2026-11-09          one day only
Use the same --max-headway and --include-coarse as in the monitor_analytics.py run, otherwise the totals will not match.

Columns of bunching_by_stop.csv
    stop_id, stop_name, routes (route IDs that have gaps measured at this stop)
    headways, bunched, long_gaps               all measured gaps at this stop, and how many were bunched / long gaps
    headways_mid, bunched_mid                  the same, but only where the stop is NOT among the first or last 3 stops of its route
                                               (queues of buses at terminals are normal and would hide the real places)
    pct_bunched, pct_bunched_mid               bunched / headways in percent

Honest limits:
  * A gap is measured when the second bus passes the stop. A bus that is missed (pings too far apart) makes a gap look long, never short, so bunching is the safer signal.
  * Busy stops have more gaps and so more bunched gaps. The dashboard ranks by the NUMBER of bunched gaps and also shows the percentage; stops with
    fewer than 100 gaps are left out there, because their percentage is too uncertain.
  * Nothing is compared with the timetable.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analytics"))
import monitor_analytics as ma  # noqa: E402

END_STOPS = 2          # stop_idx 0-2 and the last 3 stops of a route are "route ends" (same rule as segments() in monitor_analytics.py)


def by_stop(h, a, stop_names=None):
    """One row per stop from the gap table h (monitor_analytics.headways) and the arrivals a."""
    last = a.groupby("route_id")["stop_idx"].max()
    near_end = (h["stop_idx"] <= END_STOPS) | (h["stop_idx"] >= h["route_id"].map(last) - END_STOPS)
    h = h.assign(near_end=near_end)
    g = h.groupby("stop_id").agg(routes=("route_id", "nunique"), headways=("headway_s", "size"), bunched=("bunched", "sum"), long_gaps=("gap", "sum"))
    mid = h[~h["near_end"]].groupby("stop_id").agg(headways_mid=("headway_s", "size"), bunched_mid=("bunched", "sum"))
    out = g.join(mid).fillna({"headways_mid": 0, "bunched_mid": 0})
    for c in ("bunched", "long_gaps", "headways_mid", "bunched_mid"):
        out[c] = out[c].astype(int)
    out["pct_bunched"] = (100 * out["bunched"] / out["headways"]).round(2)
    out["pct_bunched_mid"] = (100 * out["bunched_mid"] / out["headways_mid"].replace(0, np.nan)).round(2)
    out = out.reset_index()
    out["stop_name"] = out["stop_id"].map(lambda s: (stop_names or {}).get(s, s))
    cols = ["stop_id", "stop_name", "routes", "headways", "bunched", "long_gaps", "headways_mid", "bunched_mid", "pct_bunched", "pct_bunched_mid"]
    return out[cols].sort_values("bunched", ascending=False).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description="Bunching per stop (for the dashboard's History tab)")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--gtfs", default=str(ROOT / "gtfs"))
    ap.add_argument("--date", help="one day, e.g. 2026-11-09 (default: all days)")
    ap.add_argument("--include-coarse", action="store_true", help="also use arrivals whose two pings were more than 90 s apart (as in monitor_analytics.py)")
    ap.add_argument("--max-headway", type=float, default=ma.MAX_H_S / 60, help="minutes; longer gaps are dropped (as in monitor_analytics.py)")
    ap.add_argument("--out", default=None, help="output file (default data/analytics/bunching_by_stop.csv)")
    a_ = ap.parse_args()
    ma.MAX_H_S = a_.max_headway * 60
    t0 = time.time()
    names, stops = ma.load_names(a_.gtfs)
    print("loading the arrival files ...", flush=True)
    a, files, n0 = ma.load_arrivals(Path(a_.data) / "arrivals", a_.date, a_.include_coarse)
    print(f"{len(files)} files, {len(a):,} arrivals used of {n0:,}", flush=True)
    h = ma.headways(a)
    out = by_stop(h, a, stops)
    path = Path(a_.out) if a_.out else Path(a_.data) / "analytics" / "bunching_by_stop.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    # the totals must be the same as in monitor_analytics.py
    ok = int(out["headways"].sum()) == len(h) and int(out["bunched"].sum()) == int(h["bunched"].sum())
    print(f"\n{len(h):,} gaps between buses at {len(out):,} stops. Bunched: {100 * h['bunched'].mean():.1f}% of all gaps, long gaps {100 * h['gap'].mean():.1f}%.")
    print("CHECK against monitor_analytics.py (same numbers in its section 1): the first two numbers must be the same there. " + ("The stop table adds up to the same totals: OK." if ok else "THE STOP TABLE DOES NOT ADD UP: tell me."))
    big = out[out["headways_mid"] >= 100].sort_values("bunched_mid", ascending=False)
    print("\nStops with most bunched gaps, not counting the first and last 3 stops of a route (stops with at least 100 gaps):")
    print(f"      {'stop':<44}{'routes':>7}{'gaps':>8}{'bunched':>9}{'%':>7}")
    for r in big.head(15).itertuples():
        print(f"      {str(r.stop_name)[:42]:<44}{r.routes:>7}{r.headways_mid:>8}{r.bunched_mid:>9}{r.pct_bunched_mid:>7.1f}")
    print(f"\nsaved {path} ({len(out):,} rows) in {time.time() - t0:.0f} s")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
