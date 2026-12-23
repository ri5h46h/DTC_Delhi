"""Small summary of the files in data/live_monitor/ (one row per minute, written by the dashboard's live monitor).
Run from the project folder:   uv run python analysis/live_monitor_summary.py
Only reads. Prints a short text (about 60 lines) that can be pasted into a chat; nothing else is needed from the folder.
Options:  --dir data/live_monitor   --min-minutes 30 (hours with fewer minutes of data are not shown)

What the columns mean (dashboard/monitor.py): buses = all buses in the feed, moving / standing (parked or on a break) / stale (not heard
for 2 min), resolved_pct = share of buses placed on a route, traffic = mean of (observed / normal stop-to-stop time) of the last 10 minutes
(1.0 = normal, above 1 = slower, below 1 = faster than usual), sect_kmh / usual_kmh = speed between stops now and the usual speed of that hour,
fallback = 1 when the backup feed was used. The 'bunched' column is not used here: older days counted parked buses too.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IST = 19800
NUM = ["t", "buses", "moving", "standing", "stale", "unresolved", "resolved_pct", "ping_p50_s", "ping_p90_s", "traffic", "traffic_events",
       "mean_kmh", "fallback", "sect_kmh", "usual_kmh", "hotspots"]


def load(folder):
    parts, problems = [], []
    for p in sorted(Path(folder).glob("*.csv")):
        try:
            d = pd.read_csv(p)
        except Exception as e:                                   # an empty or broken file must not stop the summary
            problems.append(f"{p.name}: {type(e).__name__}")
            continue
        if "t" not in d.columns or d.empty:
            problems.append(f"{p.name}: no rows")
            continue
        for c in NUM:
            d[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else np.nan
        d["file"] = p.stem
        parts.append(d[NUM + ["file"]])
    if not parts:
        return None, problems
    a = pd.concat(parts, ignore_index=True).dropna(subset=["t"]).drop_duplicates("t")
    ist = pd.to_datetime(a["t"] + IST, unit="s")
    a["date"], a["hour"] = ist.dt.date.astype(str), ist.dt.hour
    a = a.sort_values("t").reset_index(drop=True)
    # the monitor needs 5 minutes after a start to know which buses are standing, so these minutes show 0 standing: leave them out of moving / standing
    seg = (a["t"].diff() > 300).cumsum()
    warm = (a["t"] - a.groupby(seg)["t"].transform("min")) < 300
    a.loc[warm, ["moving", "standing"]] = np.nan
    return a, problems


def f1(x, nd=1):
    return "-" if x is None or x != x else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/live_monitor")
    ap.add_argument("--min-minutes", type=int, default=30)
    o = ap.parse_args()
    a, problems = load(o.dir)
    if a is None:
        print(f"No usable files in {o.dir}. {problems}")
        return 1
    print(f"LIVE MONITOR SUMMARY  ({o.dir})")
    for p in problems:
        print("  skipped:", p)
    days = a.groupby("date")
    print(f"\n1. Totals: {a['date'].nunique()} days, {len(a):,} minute rows, {len(a) / 60:.1f} hours of recording; first {a['date'].min()}, last {a['date'].max()}")
    print(f"   (the first 5 minutes after every start are left out of the moving / standing numbers, because standing buses are not known yet)")
    print(f"   hours of the day (IST) that have data: {sorted(a['hour'].unique().tolist())}")
    gaps = a["t"].diff().dropna()
    print(f"   gaps in the recording longer than 5 min: {int((gaps > 300).sum())} (longest {gaps.max() / 60:.0f} min), so the dashboard was not running all the time")

    print("\n2. Per day: date | minutes | first-last time (IST) | median buses | median moving | % standing | % placed on a route | % minutes on backup feed")
    for dt, g in days:
        t0 = pd.to_datetime(g["t"].min() + IST, unit="s").strftime("%H:%M")
        t1 = pd.to_datetime(g["t"].max() + IST, unit="s").strftime("%H:%M")
        stand = 100 * (g["standing"] / g["buses"].replace(0, np.nan)).median()   # NaN-safe: warm-up minutes are left out
        fb = 100 * g["fallback"].mean() if g["fallback"].notna().any() else np.nan
        print(f"   {dt} | {len(g):4d} | {t0}-{t1} | {f1(g['buses'].median(), 0)} | {f1(g['moving'].median(), 0)} | {f1(stand)} | {f1(g['resolved_pct'].mean())} | {f1(fb)}")

    print("\n3. Whole recording: median / mean")
    for c, lab in [("buses", "buses in the feed"), ("moving", "moving buses"), ("resolved_pct", "% of buses placed on a route"), ("ping_p50_s", "feed age of a bus, median (s)"),
                   ("ping_p90_s", "feed age of a bus, 90th percentile (s)"), ("traffic", "traffic number (1.0 = normal)"), ("sect_kmh", "speed between stops now (km/h)"),
                   ("usual_kmh", "usual speed of that hour (km/h)"), ("hotspots", "slow road stretches at one time")]:
        s = a[c].dropna()
        print(f"   {lab}: median {f1(s.median(), 2 if c == 'traffic' else 1)}, mean {f1(s.mean(), 2 if c == 'traffic' else 1)}, from {len(s):,} minutes")
    tr = a["traffic"].dropna()
    if len(tr):
        print(f"   traffic number: {100 * (tr < 0.85).mean():.1f}% of minutes below 0.85 (faster than usual), {100 * (tr > 1.15).mean():.1f}% of minutes above 1.15, {100 * (tr > 1.3).mean():.1f}% above 1.3, 95th percentile {tr.quantile(.95):.2f}, max {tr.max():.2f}")
    fb = a["fallback"].dropna()
    if len(fb):
        print(f"   backup feed used in {100 * fb.mean():.1f}% of the minutes ({int(fb.sum())} of {len(fb):,})")
    k = a.dropna(subset=["sect_kmh", "usual_kmh"])
    if len(k):
        r = k["sect_kmh"] / k["usual_kmh"]
        print(f"   speed now / usual speed: median {r.median():.2f}, {100 * (r < 0.85).mean():.1f}% of minutes more than 15% slower than usual")

    print(f"\n4. By hour of the day (IST), all days together; hours with fewer than {o.min_minutes} minutes are left out")
    print("   hour | minutes | days | median buses | median moving | % placed on route | median traffic | median speed now | median usual | % minutes backup feed")
    for hr, g in a.groupby("hour"):
        if len(g) < o.min_minutes:
            continue
        fb = 100 * g["fallback"].mean() if g["fallback"].notna().any() else np.nan
        print(f"   {hr:02d} | {len(g):5d} | {g['date'].nunique():2d} | {f1(g['buses'].median(), 0)} | {f1(g['moving'].median(), 0)} | {f1(g['resolved_pct'].mean())} | "
              f"{f1(g['traffic'].median(), 2)} | {f1(g['sect_kmh'].median())} | {f1(g['usual_kmh'].median())} | {f1(fb)}")

    if a["date"].nunique() > 1:
        print("\n5. Busiest and slowest minutes (to give an example in the text)")
        i = a["buses"].idxmax()
        print(f"   most buses at once: {int(a.loc[i, 'buses'])} on {a.loc[i, 'date']} at {pd.to_datetime(a.loc[i, 't'] + IST, unit='s').strftime('%H:%M')}")
        if len(tr):
            j = a["traffic"].idxmax()
            print(f"   highest traffic number: {a.loc[j, 'traffic']:.2f} on {a.loc[j, 'date']} at {pd.to_datetime(a.loc[j, 't'] + IST, unit='s').strftime('%H:%M')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
