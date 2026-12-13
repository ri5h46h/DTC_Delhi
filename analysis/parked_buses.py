#!/usr/bin/env python3
"""
parked_buses.py - READ-ONLY look at the saved data to answer: what do standing / parked buses look like?

Why: the live bunching list sometimes shows buses that are only parked near the end of their trip (same position, new pings).
Before we change any rule we want real numbers for these questions:

  A  Do buses vanish from the feed when parked, or keep sending pings?   (vehicles per hour, silent endings, off-and-on gaps)
  B  How often do pings arrive while a bus stands still?                  (median seconds between pings)
  C  How far from the route end (metres) do buses stand for 5+ minutes?   (0-200, 200-500, 500-1000 m ...)
  D  How much does the GPS wander while a bus is parked?                  (is a 30 m circle too tight?)
  E  When does the route_id / trip_id change at a terminal?               (before standing, while standing, when leaving, never)
  F  Do several buses of one route queue up near the end at the same time?
  G  Which routes have the most long standing near the ends?

It reads data/clean/*.csv.gz (and data/health/*.csv). It writes only into data/analysis/parked/ and never touches any other file.
Nothing is downloaded, and the collector and dashboard are not needed (they may keep running).

Run from the project folder:
    uv run python analysis/parked_buses.py                       all saved days
    uv run python analysis/parked_buses.py --days 3              only the last 3 days
    uv run python analysis/parked_buses.py --route 543AUP        also list every long standing of that route (a short name or a route_id)
    uv run python analysis/parked_buses.py --no-gtfs             skip the "metres from route end" part (faster, sections C, E, F, G are then empty)
Then send me  data/analysis/parked/summary.txt  (a few KB; the big episodes file stays on your Mac).

How a "standing" is found: it is the same idea as the dashboard's Halted rule. The first ping of a run is the anchor; the run
goes on while every new ping stays within --radius metres (default 30) of the anchor. A run counts when it lasts --min-minutes
(default 2) or more.
"""
import argparse, math, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IST = 19800
OUT = ROOT / "data" / "analysis" / "parked"
LAT0, LON0 = 28.6, 77.2
KX, KY = 111320.0 * math.cos(math.radians(LAT0)), 110540.0
BUCKETS = [(0, 200, "0-200 m"), (200, 500, "200-500 m"), (500, 1000, "500-1000 m"), (1000, 2000, "1-2 km"), (2000, 1e12, "over 2 km")]


def load_static(gtfs):
    sys.path.insert(0, str(ROOT / "explorer"))
    import delhi_bus_tui as ex
    return ex.load_static(gtfs or str(ROOT / ex.GTFS_DIR), use_shapes=True)


def base_number(name):
    """The route NAME without its direction: 764UP -> 764, 543AUP -> 543A (so we can tell 'the same bus line, other direction').
    Use the short name from routes.txt: the route_id in the feed is only a number."""
    return re.sub(r"(UP|DOWN)\d*$", "", str(name).strip(), flags=re.I)


def route_label(names, rid):
    """'543AUP (2453)' when the short name is known, else just the id."""
    n = names.get(str(rid))
    return f"{n} ({rid})" if n and str(n) != str(rid) else str(rid)


def find_route_ids(names, wanted):
    """What the user typed (a short name like 543AUP, or a route_id like 2453) -> the matching route_ids."""
    w = str(wanted).strip().lower()
    if not names:
        return [str(wanted).strip()]
    return sorted(rid for rid, n in names.items() if rid.lower() == w or n.strip().lower() == w)


def episodes_of(t, x, y, radius, min_s):
    """Runs of pings that stay within `radius` of the first ping of the run. Returns [(i, j)] with j exclusive."""
    out, n, i = [], len(t), 0
    r2 = radius * radius
    while i < n:
        ax, ay, j = x[i], y[i], i + 1
        while j < n and (x[j] - ax) ** 2 + (y[j] - ay) ** 2 <= r2:
            j += 1
        if t[j - 1] - t[i] >= min_s:
            out.append((i, j))
        i = j
    return out


def read_day(path):
    cols = ["ts", "vehicle_id", "route_id", "trip_id", "lat", "lon"]
    try:
        df = pd.read_csv(path, usecols=lambda c: c in cols, dtype={"vehicle_id": str, "route_id": str, "trip_id": str})
    except Exception as e:
        print(f"  could not read {path.name}: {e}")
        return None
    for c in ("route_id", "trip_id"):
        df[c] = df[c].fillna("").astype(str) if c in df else ""
    df = df.dropna(subset=["ts", "lat", "lon", "vehicle_id"])
    df["ts"] = df["ts"].astype("int64")
    return df.drop_duplicates(["vehicle_id", "ts"]).sort_values(["vehicle_id", "ts"]).reset_index(drop=True)


def locate(st, rid, lat, lon):
    """(metres from nearest route end, 'start'/'end', percent along, metres off the line, pattern text) for the best matching pattern."""
    best = None
    for p in st.patterns.get(rid, []):
        if not getattr(p, "ok", False):
            continue
        perp, prog, _ = p.project(lat, lon)
        if best is None or perp < best[0]:
            best = (perp, prog, p)
    if best is None:
        return None
    perp, prog, p = best
    tot = max(p.total, 1.0)
    d_start, d_end = prog, tot - prog
    return (min(d_start, d_end), "start" if d_start <= d_end else "end", 100.0 * prog / tot, perp, f"{p.route_id}|{p.direction}")


def find_episodes(df, radius, min_s, st):
    rows = []
    vid = df["vehicle_id"].to_numpy()
    cut = np.flatnonzero(vid[1:] != vid[:-1]) + 1
    starts = np.concatenate([[0], cut]); ends = np.concatenate([cut, [len(df)]])
    T = df["ts"].to_numpy(); LAT = df["lat"].to_numpy(float); LON = df["lon"].to_numpy(float)
    X = (LON - LON0) * KX; Y = (LAT - LAT0) * KY
    R = df["route_id"].to_numpy(); TR = df["trip_id"].to_numpy()
    for a, b in zip(starts, ends):
        if b - a < 2:
            continue
        t, x, y = T[a:b], X[a:b], Y[a:b]
        for i, j in episodes_of(t, x, y, radius, min_s):
            k0, k1 = a + i, a + j
            mx, my = float(np.median(x[i:j])), float(np.median(y[i:j]))
            wander = np.hypot(x[i:j] - mx, y[i:j] - my)
            dts = np.diff(t[i:j])
            routes, trips = R[k0:k1], TR[k0:k1]
            nxt = k1 if k1 < b else None
            row = dict(vehicle_id=vid[a], start_ts=int(t[i]), end_ts=int(t[j - 1]), minutes=round((t[j - 1] - t[i]) / 60, 1), pings=j - i,
                       median_ping_s=float(np.median(dts)) if len(dts) else np.nan, max_ping_gap_s=int(dts.max()) if len(dts) else 0,
                       wander_p95_m=round(float(np.percentile(wander, 95)), 1), lat=round(float(np.median(LAT[k0:k1])), 6), lon=round(float(np.median(LON[k0:k1])), 6),
                       route_first=routes[0], route_last=routes[-1], routes_inside=len(set(routes)), trips_inside=len(set(trips)),
                       route_before=R[k0 - 1] if i > 0 else None, route_after=R[nxt] if nxt is not None else None,
                       trip_first=trips[0], trip_last=trips[-1], trip_before=TR[k0 - 1] if i > 0 else None, trip_after=TR[nxt] if nxt is not None else None,
                       gap_to_next_s=int(T[nxt] - t[j - 1]) if nxt is not None else None)
            if st is not None and routes[0]:
                loc = locate(st, routes[0], row["lat"], row["lon"])
                if loc:
                    row.update(dist_end_m=round(loc[0]), side=loc[1], pct=round(loc[2], 1), off_line_m=round(loc[3]), pattern=loc[4])
            rows.append(row)
    return rows


def count_long(df, radius, min_s):
    """Only the number of runs (for the 'is the circle too tight' comparison)."""
    n = 0
    vid = df["vehicle_id"].to_numpy()
    cut = np.flatnonzero(vid[1:] != vid[:-1]) + 1
    starts = np.concatenate([[0], cut]); ends = np.concatenate([cut, [len(df)]])
    T = df["ts"].to_numpy(); X = (df["lon"].to_numpy(float) - LON0) * KX; Y = (df["lat"].to_numpy(float) - LAT0) * KY
    for a, b in zip(starts, ends):
        if b - a >= 2:
            n += len(episodes_of(T[a:b], X[a:b], Y[a:b], radius, min_s))
    return n


def pct(a, q):
    a = [v for v in a if v == v]
    return float(np.percentile(a, q)) if a else float("nan")


def label_state(r):
    """When did the route_id change around this standing? (for runs near a route end)"""
    if r["route_before"] is not None and r["route_before"] != r["route_first"]:
        return "changed just before it stood still (on arrival)"
    if r["routes_inside"] > 1:
        return "changed while standing"
    if r["route_after"] is not None and r["route_after"] != r["route_last"]:
        return "changed on the first ping after leaving"
    if r["route_after"] is None:
        return "no later ping that day (cannot tell)"
    return "unchanged when it left (changes elsewhere, or never)"


def concurrency(ep, max_dist, min_min):
    """Most buses of one route_id standing near a route end at the same moment."""
    e = ep[(ep["dist_end_m"] <= max_dist) & (ep["minutes"] >= min_min)]
    res = []
    for (rid, side), g in e.groupby(["route_first", "side"]):
        ev = sorted([(s, 1) for s in g["start_ts"]] + [(t + 1, -1) for t in g["end_ts"]])
        cur = mx = at = 0
        for ts, d in ev:
            cur += d
            if cur > mx:
                mx, at = cur, ts
        res.append((rid, side, mx, at, len(g)))
    return sorted(res, key=lambda z: -z[2])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--days", type=int, default=0, help="only the last N day files (0 = all)")
    ap.add_argument("--radius", type=float, default=30.0, help="metres a standing bus may wander (default 30, as the Halted rule)")
    ap.add_argument("--min-minutes", type=float, default=2.0)
    ap.add_argument("--gtfs", default=None)
    ap.add_argument("--no-gtfs", action="store_true")
    ap.add_argument("--route", default=None, help="also list every long standing of this route: a short name like 543AUP, or a route_id like 2453")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    data = Path(a.data)
    files = sorted((data / "clean").glob("*.csv.gz"))
    if a.days:
        files = files[-a.days:]
    if not files:
        sys.exit(f"No files in {data / 'clean'}")
    st = None
    if not a.no_gtfs:
        try:
            st = load_static(a.gtfs)
        except BaseException as e:                                                                  # SystemExit too
            print(f"GTFS not loaded ({e}); continuing without 'metres from route end'.")
    names = {str(k): str(v) for k, v in getattr(st, "routes", {}).items()} if st is not None else {}
    if st is not None and not names:
        print("routes.txt has no short names; route_ids are shown as they are.")
    min_s = a.min_minutes * 60
    t0 = time.time()
    eps, per_hour, tight, loose, n_rows, veh_days = [], {}, 0, 0, 0, 0
    for f in files:
        df = read_day(f)
        if df is None or df.empty:
            continue
        day = f.name.split(".")[0]
        n_rows += len(df); veh_days += df["vehicle_id"].nunique()
        hrs = ((df["ts"] + IST) // 3600 % 24).to_numpy()
        for h, g in df.groupby(hrs)["vehicle_id"].nunique().items():
            per_hour.setdefault(int(h), []).append(int(g))
        rows = find_episodes(df, a.radius, min_s, st)
        for r in rows:
            r["day"] = day
        eps += rows
        tight += sum(1 for r in rows if r["minutes"] >= 5)
        loose += count_long(df, a.radius * 3, 300)
        print(f"  {day}: {len(df):,} pings, {df['vehicle_id'].nunique()} buses, {len(rows):,} standing runs  ({time.time() - t0:.0f} s)")
    ep = pd.DataFrame(eps)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    L = []
    P = L.append
    P(f"parked_buses summary   made {time.strftime('%Y-%m-%d %H:%M')}   days: {len(files)} ({files[0].name[:10]} .. {files[-1].name[:10]})")
    P(f"pings {n_rows:,}   bus-days {veh_days:,}   standing = within {a.radius:.0f} m of its first ping for {a.min_minutes:g}+ min   runs found: {len(ep):,}")
    P(f"route positions: {'from GTFS' if st is not None else 'NOT available (no GTFS)'}")

    # A feed behaviour
    P("\nA. DO BUSES VANISH FROM THE FEED?   buses with at least one ping, by hour of day (IST), average over the days")
    P("   " + "  ".join(f"{h:02d}:{int(np.mean(per_hour[h])):>4d}" for h in sorted(per_hour)))
    hf = sorted((data / "health").glob("*.csv"))
    if hf:
        try:
            hh = pd.concat([pd.read_csv(p, usecols=lambda c: c in ("fetched_at", "vehicles_in_feed", "stale", "duplicate")) for p in hf[-(a.days or len(hf)):]])
            hh = hh.dropna(subset=["fetched_at"]); hh["h"] = ((hh["fetched_at"].astype("int64") + IST) // 3600) % 24
            P("   health file, median per poll by hour:   hour: vehicles_in_feed / stale / duplicate")
            P("   " + "  ".join(f"{int(h):02d}:{int(g['vehicles_in_feed'].median())}/{int(g['stale'].median())}/{int(g['duplicate'].median())}" for h, g in hh.groupby("h")))
        except Exception as e:
            P(f"   (health files not read: {e})")
    if len(ep):
        e5 = ep[ep["minutes"] >= 5]
        if len(e5):
            silent = e5["gap_to_next_s"].isna().mean() * 100
            back = (e5["gap_to_next_s"] > 600).mean() * 100
            P(f"   standing runs of 5+ min: {len(e5):,}.  After the run: no later ping that day {silent:.0f}% | next ping after a gap of 10+ min {back:.0f}% | bus moved on within 10 min {100 - silent - back:.0f}%")
            P(f"   runs with a silent hole of 10+ min inside (device off and on at the same spot): {(e5['max_ping_gap_s'] > 600).mean() * 100:.0f}%")
        # B ping rate
        P("\nB. PINGS WHILE STANDING   (runs of 10+ min)")
        e10 = ep[ep["minutes"] >= 10]
        if len(e10):
            P(f"   median seconds between pings: p50 {pct(e10['median_ping_s'], 50):.0f}   p90 {pct(e10['median_ping_s'], 90):.0f}     runs: {len(e10):,}")
        else:
            P("   no runs of 10+ min")
        # D wander
        P("\nD. GPS WANDER WHILE STANDING   (95th percentile of distance from the middle of the run, metres)")
        if len(e10):
            P(f"   runs of 10+ min: p50 {pct(e10['wander_p95_m'], 50):.0f} m   p90 {pct(e10['wander_p95_m'], 90):.0f} m   p99 {pct(e10['wander_p95_m'], 99):.0f} m")
        P(f"   standing runs of 5+ min with a {a.radius:.0f} m circle: {tight:,}   with a {a.radius * 3:.0f} m circle: {loose:,}   (a big jump means the small circle breaks parked buses into pieces)")
        # C distance from end
        if "dist_end_m" in ep:
            P("\nC. HOW FAR FROM THE ROUTE END DO BUSES STAND?   runs of 5+ min")
            e5 = ep[(ep["minutes"] >= 5) & ep["dist_end_m"].notna()]
            P(f"   {'distance from nearest end':<22}{'runs':>7}{'median min':>12}{'p90 min':>9}{'median ping s':>15}")
            for lo, hi, name in BUCKETS:
                g = e5[(e5["dist_end_m"] >= lo) & (e5["dist_end_m"] < hi)]
                P(f"   {name:<22}{len(g):>7}{pct(g['minutes'], 50):>12.0f}{pct(g['minutes'], 90):>9.0f}{pct(g['median_ping_s'], 50):>15.0f}")
            off = e5[e5["off_line_m"] > 150]
            P(f"   runs more than 150 m away from the route line (garage, yard, wrong pattern): {len(off):,} of {len(e5):,}")
            P("   by percent of route (runs of 5+ min, within 150 m of the line):  " + "  ".join(
                f"{lo}-{lo + 10}%:{int(((e5['pct'] >= lo) & (e5['pct'] < lo + 10) & (e5['off_line_m'] <= 150)).sum())}" for lo in range(0, 100, 10)))
            # E labels
            P("\nE. WHEN DOES THE route_id CHANGE?   runs of 5+ min within 500 m of a route end")
            near = e5[e5["dist_end_m"] <= 500]
            if len(near):
                s = near.apply(label_state, axis=1)
                for k, v in s.value_counts().items():
                    P(f"   {v:>6}  {k}")
                ch = near[near["route_after"].notna() & (near["route_after"] != near["route_last"])]
                if names:
                    same = sum(base_number(names.get(x, x)) == base_number(names.get(y, y)) for x, y in zip(ch["route_last"], ch["route_after"]))
                    P(f"   of the {len(ch):,} that changed on leaving: {same:,} changed to the same line name without UP/DOWN (for example 764UP -> 764DOWN), {len(ch) - same:,} to another line")
                else:
                    P(f"   {len(ch):,} changed on leaving (UP/DOWN pairing needs the GTFS short names, not available)")
                tch = near[near["trip_after"].notna() & (near["trip_after"] != near["trip_last"])]
                P(f"   trip_id changed on leaving in {len(tch):,} of {int(near['trip_after'].notna().sum()):,} runs that have a later ping;  trip_id changed while standing in {int((near['trips_inside'] > 1).sum()):,}")
            # F queues
            P("\nF. DO BUSES QUEUE?   most buses of one route_id standing (3+ min) within 1000 m of the same end at the same moment")
            cc = concurrency(ep[ep["dist_end_m"].notna()], 1000, 3)
            for rid, side, mx, at, n in cc[:12]:
                P(f"   {route_label(names, rid):<18}{side:<6} up to {mx} buses together   (at {time.strftime('%Y-%m-%d %H:%M', time.gmtime(at + IST))}, {n} runs in total)")
            if cc:
                P(f"   routes with 2+ buses together: {sum(1 for c in cc if c[2] >= 2)} of {len(cc)};   with 3+: {sum(1 for c in cc if c[2] >= 3)}")
            # G routes
            P("\nG. ROUTES WITH THE MOST LONG STANDING NEAR AN END   (5+ min, within 500 m)")
            if len(near):
                g = near.groupby("route_first").agg(runs=("minutes", "size"), median_min=("minutes", "median"), median_dist_m=("dist_end_m", "median"))
                for rid, r in g.sort_values("runs", ascending=False).head(12).iterrows():
                    P(f"   {route_label(names, rid):<18}{int(r['runs']):>6} runs   median {r['median_min']:.0f} min   median {r['median_dist_m']:.0f} m from the end")
        if a.route:
            ids = find_route_ids(names, a.route)
            P(f"\nROUTE {a.route}  (route_ids: {', '.join(route_label(names, i) for i in ids) or 'none found'}): standing runs of 5+ min")
            if not ids and names:
                close = sorted({n for n in names.values() if n.lower().startswith(str(a.route).lower()[:3])})[:15]
                P(f"   no route with that name or id. Names that start the same: {', '.join(close) or 'none'}")
            g = ep[ep["route_first"].isin(ids) & (ep["minutes"] >= 5)].sort_values("start_ts")
            for _, r in g.head(60).iterrows():
                where = f"{r['dist_end_m']:.0f} m from {r['side']} ({r['pct']:.0f}%)" if "dist_end_m" in g and r.get("dist_end_m") == r.get("dist_end_m") else "position n/a"
                P(f"   {r['day']} {time.strftime('%H:%M', time.gmtime(r['start_ts'] + IST))}  {route_label(names, r['route_first']):<16} bus {r['vehicle_id']:<10}{r['minutes']:>6.0f} min  {where}  ping every {r['median_ping_s']:.0f} s  wander {r['wander_p95_m']:.0f} m")
            if g.empty:
                P("   none found")
    P("\nNotes: a bus that stands past midnight shows as 'no later ping that day' because each day is its own file. Positions come from the route line of the first route_id seen in the run.")
    text = "\n".join(L)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    if len(ep):
        ep.to_csv(out / "episodes.csv.gz", index=False)
    print("\n" + text)
    print(f"\nSaved: {out / 'summary.txt'}   (send me this one)\n       {out / 'episodes.csv.gz'}   (stays on your Mac)   [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
