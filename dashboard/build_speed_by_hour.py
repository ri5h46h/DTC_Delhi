#!/usr/bin/env python3
"""
build_speed_by_hour.py - how fast do Delhi buses usually go in each hour? (used by the live monitor: "now vs usual")

It reads the arrivals files made by eta/build_arrivals.py (data/arrivals/<date>_arrivals.csv.gz). For every pair of
neighbouring stops of a bus run it takes the speed = metres between the stops / seconds the bus needed (this includes the
time standing at the stop, so it is lower than the speed on the road). Then, for weekdays and weekends and every hour (IST),
it takes the median and the 25% / 75% values over all days.

The same rules as analytics/monitor_analytics.py (speed_by_hour.csv there), so the numbers agree with the report:
  * a stop pair must be at least 150 m long and the speed at most 80 km/h
  * the first and last 3 stops of a route are left out (terminal halts are normal there)
  * coarse arrivals (the two pings around the stop are more than 90 s apart) are left out
  * an hour needs at least 500 stop pairs to be written

The live monitor measures the SAME thing on the buses of the last 20 minutes (median speed of the stop pairs they just
finished, same rules), so "now" and "usual" can be compared.

Run from the project folder:
    uv run python dashboard/build_speed_by_hour.py                 all days in data/arrivals/
    uv run python dashboard/build_speed_by_hour.py --selftest      small test with made-up files

Writes  data/speed_by_hour.csv   daytype (weekday / weekend), hour (IST), median_kmh, p25_kmh, p75_kmh, observations, days
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

IST_OFFSET = 19800
MIN_SECTION_M = 150
MAX_SEG_KMH = 80
MIN_T, MAX_T = 3, 600
MIN_OBS = 500
END_STOPS = 2            # stop_idx <= 2 or >= last - 2 is "near the end"
ROOT = Path(__file__).resolve().parents[1]
WANT = {"run_id", "route_id", "stop_idx", "arrive_ts", "quality", "stop_prog_m"}


def read_file(path):
    d = pd.read_csv(path, usecols=lambda c: c in WANT, dtype={"route_id": str})
    if "quality" in d:
        d = d[d["quality"] != "coarse"]
    return d


def sections(d):
    """One row per finished stop pair of a run: route_id, to_idx, seconds, metres, arrival time of the second stop."""
    a = d.sort_values(["run_id", "stop_idx"]).reset_index(drop=True)
    ok = (a["run_id"] == a["run_id"].shift()) & ((a["stop_idx"] - a["stop_idx"].shift()) == 1)
    s = pd.DataFrame({"route_id": a["route_id"], "to_idx": a["stop_idx"], "t_end": a["arrive_ts"],
                      "sec": a["arrive_ts"] - a["arrive_ts"].shift(), "m": a["stop_prog_m"] - a["stop_prog_m"].shift()})[ok]
    return s[s["sec"].between(MIN_T, MAX_T) & (s["m"] >= MIN_SECTION_M)]


def build(arrivals_dir, out_path):
    files = sorted(Path(arrivals_dir).glob("*_arrivals.csv.gz"))
    if not files:
        raise SystemExit(f"No *_arrivals.csv.gz files in {arrivals_dir}. Run  uv run python eta/build_arrivals.py run  first.")
    parts, last_idx = [], {}
    for f in files:
        d = read_file(f)
        for r, m in d.groupby("route_id")["stop_idx"].max().items():
            last_idx[r] = max(last_idx.get(r, 0), int(m))
        parts.append(sections(d))
    s = pd.concat(parts, ignore_index=True)
    s["kmh"] = s["m"] / s["sec"] * 3.6
    s = s[s["kmh"] <= MAX_SEG_KMH]
    s = s[(s["to_idx"] > END_STOPS) & (s["to_idx"] < s["route_id"].map(last_idx) - END_STOPS)]
    ist = s["t_end"] + IST_OFFSET
    s["day"] = np.floor(ist / 86400).astype(int)
    s["hour"] = (np.floor(ist / 3600) % 24).astype(int)
    s["weekend"] = ((s["day"] + 3) % 7) >= 5                          # day 0 = 1 Jan 1970, a Thursday (weekday 3)
    g = s.groupby(["weekend", "hour"])["kmh"]
    out = pd.concat([g.median().rename("median_kmh"), g.quantile(0.25).rename("p25_kmh"), g.quantile(0.75).rename("p75_kmh"),
                     g.size().rename("observations"), s.groupby(["weekend", "hour"])["day"].nunique().rename("days")], axis=1).reset_index()
    out = out[out["observations"] >= MIN_OBS].copy()
    out["daytype"] = np.where(out["weekend"], "weekend", "weekday")
    for c in ("median_kmh", "p25_kmh", "p75_kmh"):
        out[c] = out[c].round(2)
    out = out[["daytype", "hour", "median_kmh", "p25_kmh", "p75_kmh", "observations", "days"]].sort_values(["daytype", "hour"])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"{len(files)} days, {len(s):,} stop pairs -> {out_path}")
    for dt in ("weekday", "weekend"):
        t = out[out["daytype"] == dt]
        if len(t):
            print(f"  {dt}: " + " | ".join(f"{r.hour:02d}h {r.median_kmh:.1f}" for r in t.itertuples()))
    return out


def selftest():
    """Made-up days: route R has 12 stops 300 m apart. On a weekday at hour 9 buses need 36 s per pair (30 km/h), at hour 10 72 s (15 km/h)."""
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for date in ("2026-11-02", "2026-11-03"):                                         # Monday, Tuesday
            base = pd.Timestamp(date, tz="Asia/Kolkata").timestamp()
            rows = []
            run = 0
            for hour, sec in ((9, 36.0), (10, 72.0)):
                for j in range(60):                                                       # 60 runs x 11 pairs = 660 pairs per hour and day
                    run += 1
                    t0 = base + hour * 3600 + j * 30
                    for i in range(12):
                        rows.append((f"run{run}", "R", i, t0 + i * sec, "good", i * 300.0))
            # hour 11 has too few pairs (below MIN_OBS over two days) -> must not be written
            run += 1
            for i in range(12):
                rows.append((f"run{run}", "R", i, base + 11 * 3600 + i * 50.0, "good", i * 300.0))
            # a coarse arrival run at hour 9 that is very slow: must be ignored
            run += 1
            for i in range(12):
                rows.append((f"run{run}", "R", i, base + 9 * 3600 + i * 600.0, "coarse", i * 300.0))
            pd.DataFrame(rows, columns=["run_id", "route_id", "stop_idx", "arrive_ts", "quality", "stop_prog_m"]).to_csv(t / f"{date}_arrivals.csv.gz", index=False)
        out = build(t, t / "out" / "speed_by_hour.csv")
    h9 = out[(out.daytype == "weekday") & (out.hour == 9)]
    h10 = out[(out.daytype == "weekday") & (out.hour == 10)]
    assert len(h9) == 1 and abs(h9.median_kmh.iloc[0] - 30.0) < 0.1, h9
    assert len(h10) == 1 and abs(h10.median_kmh.iloc[0] - 15.0) < 0.1, h10
    assert h9.days.iloc[0] == 2
    assert (out.hour == 11).sum() == 0, "hour 11 has too few observations"
    assert set(out.daytype) == {"weekday"}
    # near the end: only pairs ending at stop_idx 3..8 count -> 6 pairs per run
    assert int(h9.observations.iloc[0]) == 2 * 60 * 6, h9.observations.iloc[0]
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arrivals", default=str(ROOT / "data" / "arrivals"))
    ap.add_argument("--out", default=str(ROOT / "data" / "speed_by_hour.csv"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        build(a.arrivals, a.out)


if __name__ == "__main__":
    sys.exit(main())
