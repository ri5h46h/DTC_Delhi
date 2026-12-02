#!/usr/bin/env python3
"""
timetable_baseline.py - how good would the OFFICIAL TIMETABLE be as an ETA?  (offline, run after train_eta_v2.py)

The question: is the AI ETA better than just reading the timetable (stop_times.txt)?
It uses the SAME test cases as train_eta_v2.py (the last 20% of the time, a ping + one of the next 1-6 stops) and gives
each case one more guess: the scheduled time from where the bus is now to the stop.

How the timetable guess is made for one case:
  1. take the trips of the same route_id in the static GTFS (FULL and SHORT)
  2. find the trip that is scheduled to be at the bus's position at about the clock time of the ping
     (the position is between two stops; the scheduled time there is worked out in proportion to the distance)
  3. guess = scheduled time at the stop minus scheduled time at the bus's position
Trip ids are NOT used (they do not link to the timetable). Only the route and the time of day. A case gets no timetable guess
if no scheduled trip of that route is within --window minutes (default 45) of the ping time, or the trip lacks the needed stops.
All rows below are compared on the cases that DO have a timetable guess, so the rows can be compared fairly.

Run it from the project folder:
  uv run eta/timetable_baseline.py                       (needs data/arrivals, gtfs/ and, for the AI row, models/ from train_eta_v2.py)
  uv run eta/timetable_baseline.py --no-ai               (without the AI row: no LightGBM needed)
  uv run eta/timetable_baseline.py --threads 5 --cool 0  (the same run options as the training scripts)
"""
import argparse, pickle
from pathlib import Path
import numpy as np
import pandas as pd

import build_arrivals as ba
import train_eta as t1
import train_eta_v2 as t2
from train_eta import note, mark, print_times, add_run_args, setup_run, predict_progress

CHUNK = 20_000      # cases handled at once for one route (cases x trips matrix)


def to_seconds(s):
    p = s.astype(str).str.strip().str.split(":", expand=True)
    return p[0].astype(float) * 3600 + p[1].astype(float) * 60 + p[2].astype(float)


def schedule_matrices(gtfs, pats, routes):
    """{route_id: matrix [trips x stops of the route pattern] of scheduled arrival seconds (NaN = trip does not serve the stop)}"""
    gtfs = Path(gtfs)
    tr = pd.read_csv(gtfs / "trips.txt", usecols=["route_id", "trip_id"], dtype=str)
    tr = tr[tr["route_id"].isin(routes)]
    route_of = dict(zip(tr["trip_id"], tr["route_id"]))
    parts = []
    note("reading stop_times.txt (big file, a minute or two) ...")
    for ch in pd.read_csv(gtfs / "stop_times.txt", usecols=["trip_id", "stop_id", "arrival_time"], dtype=str, chunksize=1_000_000):
        ch = ch[ch["trip_id"].isin(route_of)].dropna(subset=["arrival_time"])
        if len(ch):
            parts.append(ch)
    st = pd.concat(parts, ignore_index=True)
    st["sec"] = to_seconds(st["arrival_time"])
    st["route_id"] = st["trip_id"].map(route_of)
    out = {}
    for r, d in st.groupby("route_id"):
        p = pats.get(r)
        if p is None:
            continue
        col = {}
        for k, s in enumerate(p.stop_ids):
            col.setdefault(s, k)                                   # a stop that appears twice in a loop route: first position
        trips = d["trip_id"].unique()
        row = {t: i for i, t in enumerate(trips)}
        M = np.full((len(trips), len(p.stop_ids)), np.nan)
        ci = d["stop_id"].map(col)
        ok = ci.notna()
        M[d.loc[ok, "trip_id"].map(row).values, ci[ok].astype(int).values] = d.loc[ok, "sec"].values
        out[r] = M
    return out


def timetable_eta(te, pats, mats, window_s):
    """One scheduled ETA (seconds) for every test case, NaN where there is none."""
    res = np.full(len(te), np.nan)
    te_r = te["route_id"].values
    ts_local = (te["ts"].values + 19800) % 86400
    nxt = (te["sidx"].values - te["h"].values + 1).astype(int)        # the next stop of the bus (the first stop ahead)
    tgt = te["sidx"].values.astype(int)
    prog = te["prog"].values
    groups = pd.Series(np.arange(len(te))).groupby(te_r).indices
    done = 0
    for r, ix in groups.items():
        M, p = mats.get(r), pats.get(r)
        done += len(ix)
        if M is None or p is None or M.shape[0] == 0:
            continue
        sp = np.asarray(p.stop_prog, float)
        for s in range(0, len(ix), CHUNK):
            i = ix[s: s + CHUNK]
            a, t_, pg = nxt[i], tgt[i], prog[i]
            good = (a >= 1) & (t_ >= a) & (t_ < M.shape[1]) & (a < M.shape[1])
            if not good.any():
                continue
            i, a, t_, pg = i[good], a[good], t_[good], pg[good]
            tl = ts_local[i]
            span = sp[a] - sp[a - 1]
            frac = np.clip((pg - sp[a - 1]) / np.where(span > 1, span, 1.0), 0, 1)
            A, B, T = M[:, a - 1].T, M[:, a].T, M[:, t_].T                # cases x trips
            pos = A + (B - A) * frac[:, None]                             # scheduled time at the bus's position
            cost = np.abs(pos - tl[:, None])
            cost[np.isnan(pos) | np.isnan(T)] = np.inf
            k = cost.argmin(axis=1)
            rows = np.arange(len(k))
            best = cost[rows, k]
            eta = T[rows, k] - pos[rows, k]
            ok = (best <= window_s) & (eta > 0)
            res[i[ok]] = eta[ok]
    return res


def main():
    ap = argparse.ArgumentParser(description="the official timetable as an ETA, compared with the other ETA rules on the same test cases")
    ap.add_argument("--arrivals", default="data/arrivals"); ap.add_argument("--gtfs", default="gtfs"); ap.add_argument("--models", default="models")
    ap.add_argument("--date"); ap.add_argument("--step", type=int, default=6); ap.add_argument("--hmax", type=int, default=6)
    ap.add_argument("--window", type=float, default=45, help="minutes: a scheduled trip must be this close in time to the ping (default 45)")
    ap.add_argument("--no-ai", action="store_true", help="skip the AI row (no LightGBM needed)")
    add_run_args(ap)
    a = ap.parse_args()
    setup_run(a)

    cases, arr = t2.prepare(a)                                   # the same cases as train_eta_v2.py
    c1, c2 = cases["ts"].quantile(0.6), cases["ts"].quantile(0.8)
    tr, te = cases[cases["ts"] < c1], cases[cases["ts"] >= c2]
    print(f"2. CASES     {len(cases):,}: test {len(te):,} (test = after {pd.to_datetime(c2 + 19800, unit='s'):%d %b %H:%M} IST)")
    L = t2.learn(tr, arr[arr["arrive_ts"] < c1], arr)
    ev = t2.add_feats(te, L).reset_index(drop=True)
    ev["r_hist_tod"] = ev["base"]; ev["r_hist"] = ev["hist_eta"].fillna(ev["eta_route"]); ev["r_route"] = ev["eta_route"]
    mark("3. learn from the training days")

    print("4. TIMETABLE reading the GTFS ...")
    pats = ba.load_patterns(a.gtfs, use_shapes=True)
    mats = schedule_matrices(a.gtfs, pats, set(ev["route_id"].unique()))
    ev["r_tt"] = timetable_eta(ev, pats, mats, a.window * 60)
    mark("4. timetable guesses")

    rules = []
    if not a.no_ai:
        try:
            pk = pickle.loads((Path(a.models) / "eta_v2_models.pkl").read_bytes())
            m, feats = pk["models"]["point"], pk["features"]["point"]
            note("AI model on the test part ...", kind="test")
            p = predict_progress(t1._predict_fn(m), ev[feats].astype("float32"), "test part, AI model v2")
            ev["r_ai"] = t2.from_pred(ev, p, pk["target"])
            rules.append(("AI model v2", "r_ai"))
        except Exception as e:
            print(f"   (AI row skipped: {type(e).__name__}: {e})")
    rules += [("historical x time of day", "r_hist_tod"), ("historical stop-to-stop times", "r_hist"), ("route typical speed", "r_route"),
              ("OFFICIAL TIMETABLE", "r_tt")]

    have = ev["r_tt"].notna()
    print(f"\n=== TIMETABLE AS AN ETA: {have.sum():,} of {len(ev):,} test cases ({100 * have.mean():.0f}%) have a scheduled trip within {a.window:.0f} min ===")
    lost = ev.loc[~have]
    if len(lost):
        print(f"    no timetable guess for the other {len(lost):,} cases (route not in the GTFS pattern, no trip near that time of day, or the bus is before its first stop)")
    d = ev[have]
    print("    error = guess minus real time; every row uses exactly these cases\n")
    print(f"   {'rule':<34}{'mean error':>11}{'typical error':>14}{'bias':>9}{'within 1 min':>14}{'within 2 min':>14}")
    for n, c in sorted(rules, key=lambda x: t1.metrics(d[x[1]].values, d["actual"].values)["mae"]):
        m = t1.metrics(d[c].values, d["actual"].values)
        print(f"   {n:<34}{m['mae']:>9.0f} s{m['med']:>12.0f} s{m['bias']:>+7.0f} s{m['w60']:>12.0f}%{m['w120']:>13.0f}%")

    print("\nBY HOW FAR AHEAD THE STOP IS (mean error in seconds)")
    groups = [("1 stop", d["h"] == 1), ("2 stops", d["h"] == 2), ("3-4 stops", d["h"].between(3, 4)), (f"5-{a.hmax}", d["h"] >= 5)]
    print(f"   {'rule':<34}" + "".join(f"{n:>11}" for n, _ in groups))
    for n, c in rules:
        print(f"   {n:<34}" + "".join(f"{np.nanmean(np.abs(d.loc[m, c] - d.loc[m, 'actual'])):>9.0f} s" for _, m in groups))

    print("\nBY TIME OF DAY (mean error in seconds; rush hours are where a timetable is expected to be weak)")
    hours = [("before 10h", d["hour"] < 10), ("10h-16h", d["hour"].between(10, 16, inclusive="left")), ("16h-20h", d["hour"].between(16, 20, inclusive="left")), ("20h and later", d["hour"] >= 20)]
    print(f"   {'rule':<34}" + "".join(f"{n:>14}" for n, _ in hours))
    for n, c in rules:
        print(f"   {n:<34}" + "".join((f"{np.nanmean(np.abs(d.loc[m, c] - d.loc[m, 'actual'])):>12.0f} s" if m.sum() >= 500 else f"{'-':>14}") for _, m in hours))

    if "r_ai" in d:
        better = (d["r_ai"] - d["actual"]).abs() < (d["r_tt"] - d["actual"]).abs()
        e_tt = (d["r_tt"] - d["actual"]).abs().mean(); e_ai = (d["r_ai"] - d["actual"]).abs().mean()
        print(f"\n-> the AI model's mean error is {100 * (e_tt - e_ai) / e_tt:.0f}% lower than the timetable's; the AI is closer to the real time in {100 * better.mean():.0f}% of the cases")
    print("\nNote: the timetable guess uses the scheduled time between the bus's position and the stop. It does not know where the bus really is in its trip")
    print("(a late bus is still 'on time' for the timetable), so it is a plain baseline, not a lateness measure. Feed trip ids are not used.")
    print_times()
    print("\nSend this whole output back.")


if __name__ == "__main__":
    main()
