"""
history.py - the HISTORY tab and the per-route history card of the dashboard.

It only READS the tables that analytics/monitor_analytics.py saved in data/analytics/ (the same numbers as the report,
Chapter 6, "Monitoring and Analytics Results"). Nothing is calculated again from raw data and nothing is written.
Framework-free (no FastAPI): dashboard/app.py shows the answers, like dashboard/monitor.py.

Files read (all optional: a missing file only hides its part of the page):
  route_headway.csv        spacing of buses per route ID (median headway, CV, bunched %, long gap %, extra wait)
  route_reliability.csv    buffer index and median speed per route ID
  bunching_by_hour.csv     bunching and long gaps by hour of day
  speed_by_hour.csv        median stop-to-stop speed by hour, weekday and weekend
  slow_windows.csv         15-minute windows where one route was much slower than usual
  city_ratio_by_15min.csv  city-wide slowness every 15 minutes
  stalls.csv               long halts (terminal and on route)
  slowest_sections.csv     slowest stop pairs per route ID
  congestion_hotspots.csv  stop pairs that are slow on 3 or more route IDs
  busiest_stops.csv        passes per day by stop
  fleet_by_hour.csv        different buses seen per hour of every day (shows which hours were collected)
  bunching_by_stop.csv     bunched gaps per stop (made by analysis/bunching_places.py; only this one is not made by monitor_analytics.py)

Honest limits (the page says them too):
  * Nothing here is compared with the timetable.
  * The data comes from laptop sessions, so only the collected hours are covered (see "Buses seen per hour").
  * Headways above 45 minutes are dropped by monitor_analytics.py, so routes with rare buses are under-counted.
  * A route is ranked only with at least MIN_PAIRS different bus pairs (the same default as monitor_analytics.py, --min-pairs).
"""
import math
import threading
from pathlib import Path

import numpy as np
import pandas as pd

MIN_PAIRS = 30          # a route ID needs this many different bus pairs to be ranked (monitor_analytics.py --min-pairs)
MIN_SECTIONS = 10       # a route ID needs this many stop pairs for the buffer index (same as the report)
SLOW_RATIO = 1.6        # a slow route window is at least this many times the usual time (same as monitor_analytics.py)
STALL_MIN_MIN, STALL_FACTOR = 5, 6     # a long halt: more than 5 minutes and more than 6 times the usual time between two stops (same as monitor_analytics.py)
CITY_SLOW = 1.15        # a city-wide window counts as slow from this ratio (same as the report)
CITY_MIN_DAYS = 3       # ... and only for hours with at least this many days of data
BANDS = [(0.5, "regular"), (0.8, "somewhat regular"), (1.2, "random-like"), (math.inf, "clustered")]   # by CV, as in monitor_analytics.py
FILES = ["route_headway", "route_reliability", "bunching_by_hour", "speed_by_hour", "slow_windows", "city_ratio_by_15min", "stalls",
         "slowest_sections", "congestion_hotspots", "busiest_stops", "fleet_by_hour", "bunching_by_stop"]
SORTS = {                # name -> (column, ascending, label)
    "cv": ("cv", False, "least regular (highest CV)"),
    "bunched": ("pct_bunched", False, "most bunched"),
    "regular": ("cv", True, "most regular (lowest CV)"),
    "wait": ("excess_wait_min", False, "most extra waiting time"),
    "headway": ("median_headway_min", True, "shortest headway"),
    "buffer": ("buffer_index", False, "least predictable (highest buffer index)"),
}
RUN_COMMAND = "uv run python analytics/monitor_analytics.py run"
BUNCH_COMMAND = "uv run python analysis/bunching_places.py"
MIN_PLACE_HEADWAYS = 100     # a stop needs this many measured gaps to be listed as a bunching place (the percentage of fewer is too uncertain)


def band(cv):
    if cv is None or (isinstance(cv, float) and math.isnan(cv)):
        return None
    return next(name for lim, name in BANDS if cv < lim)


def _py(x):
    """A plain Python value for JSON: numpy numbers become int/float, NaN and inf become None."""
    if x is None:
        return None
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if (math.isnan(x) or math.isinf(x)) else x
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, dict):
        return {k: _py(v) for k, v in x.items()}
    return x


def _round(x, n=1):
    x = _py(x)
    return None if x is None else round(x, n)


def _norm(s):
    return "".join(str(s).lower().split())


class History:
    def __init__(self, folder):
        self.folder = Path(folder)
        self._lock = threading.Lock()
        self._stamp = None
        self._d = {}
        self._derived = {}
        self.problems = []

    # ------------------------------------------------------------ loading (cached, reloaded when a file changes)
    def _files_stamp(self):
        out = []
        for n in FILES:
            p = self.folder / f"{n}.csv"
            try:
                s = p.stat()
                out.append((n, s.st_mtime_ns, s.st_size))
            except OSError:
                out.append((n, None, None))
        return tuple(out)

    def _load(self):
        stamp = self._files_stamp()
        with self._lock:
            if stamp == self._stamp:
                return
            d, problems = {}, []
            for n in FILES:
                p = self.folder / f"{n}.csv"
                if not p.exists():
                    continue
                try:
                    d[n] = pd.read_csv(p, dtype={"route_id": str, "stop_id": str, "prev_stop_id": str, "vehicle_id": str})
                except Exception as e:                       # a broken file must never stop the dashboard
                    problems.append(f"{n}.csv: {type(e).__name__}: {e}")
            self._d, self.problems, self._stamp = d, problems, stamp
            self._derived = self._derive(d)

    @staticmethod
    def _derive(d):
        """Tables that are used often: ranked routes (with percentiles), one row per route ID, days."""
        out = {}
        rh = d.get("route_headway")
        if rh is not None and len(rh):
            rh = rh.copy()
            rh["ranked"] = rh["bus_pairs"] >= MIN_PAIRS
            rk = rh[rh["ranked"]]
            # share of ranked routes that are "better" than this route (lower CV, less bunching, less extra wait)
            for col, new in (("cv", "cv_better_than"), ("pct_bunched", "bunched_better_than"), ("excess_wait_min", "wait_better_than")):
                vals = np.sort(rk[col].dropna().to_numpy())
                rh[new] = np.where(rh[col].notna() & (len(vals) > 0), 100 * (len(vals) - np.searchsorted(vals, rh[col].fillna(0), side="right")) / max(len(vals), 1), np.nan)
            out["routes"] = rh
        rr = d.get("route_reliability")
        if rr is not None and len(rr):
            rr = rr.copy()
            rb = rr[rr["sections"] >= MIN_SECTIONS]
            vals = np.sort(rb["buffer_index"].dropna().to_numpy())
            rr["buffer_better_than"] = np.where(rr["buffer_index"].notna() & (len(vals) > 0), 100 * (len(vals) - np.searchsorted(vals, rr["buffer_index"].fillna(0), side="right")) / max(len(vals), 1), np.nan)
            rr["rel_ok"] = rr["sections"] >= MIN_SECTIONS
            out["reliability"] = rr
        return out

    def available(self):
        self._load()
        return bool(self._d)

    # ------------------------------------------------------------ the overview (tiles and charts)
    def summary(self):
        self._load()
        d = self._d
        if not d:
            return {"available": False, "folder": str(self.folder), "command": RUN_COMMAND, "files": {n: False for n in FILES}}
        out = {"available": True, "folder": str(self.folder), "files": {n: (n in d) for n in FILES}, "problems": list(self.problems), "command": RUN_COMMAND}
        fl = d.get("fleet_by_hour")
        days = []
        if fl is not None and len(fl):
            days = [str(x) for x in fl.iloc[:, 0]]
        out["days"] = {"n": len(days), "first": days[0].split()[0] if days else None, "last": days[-1].split()[0] if days else None}
        rt = self._derived.get("routes")
        t = {}
        if rt is not None and len(rt):
            w = rt["headways"].to_numpy(dtype=float)
            tot = float(w.sum())
            t["headways"] = int(tot)
            t["route_ids"] = int(len(rt))
            t["ranked_routes"] = int(rt["ranked"].sum())
            if tot > 0:
                t["pct_bunched"] = _round((rt["pct_bunched"].to_numpy() * w).sum() / tot, 1)       # weighted by headways = share of all headways, as in the report
                t["pct_long_gap"] = _round((rt["pct_long_gap"].to_numpy() * w).sum() / tot, 1)
            rk = rt[rt["ranked"]]
            if len(rk):
                bands = {name: 0 for _, name in BANDS}
                for c in rk["cv"].dropna():
                    bands[band(float(c))] += 1
                t["bands"] = [{"name": k, "n": v, "pct": _round(100 * v / len(rk), 0)} for k, v in bands.items()]
        st = d.get("stalls")
        if st is not None:
            on = int((st["kind"] == "on route").sum())
            t["halts"] = {"total": int(len(st)), "on_route": on, "terminal": int(len(st)) - on}
        hs = d.get("congestion_hotspots")
        if hs is not None:
            t["hotspot_pairs"] = int(len(hs))
        out["tiles"] = t
        sp = d.get("speed_by_hour")
        if sp is not None and len(sp):
            out["speed_by_hour"] = {name: [{"hour": int(r.hour), "kmh": _round(r.median_kmh, 1), "n": int(r.observations)} for r in sp[sp["weekend"] == flag].sort_values("hour").itertuples()]
                                    for name, flag in (("weekday", False), ("weekend", True))}
        bh = d.get("bunching_by_hour")
        if bh is not None and len(bh):
            out["bunching_by_hour"] = [{"hour": int(r.hour), "pct_bunched": _round(100 * r.bunched, 1), "pct_gap": _round(100 * r.gap, 1), "headways": int(r.headways)} for r in bh.sort_values("hour").itertuples()]
        if fl is not None and len(fl):
            hrs = [c for c in fl.columns[1:] if str(c).isdigit()]
            rows = []
            for c in sorted(hrs, key=int):
                v = fl[c].to_numpy(dtype=float)
                rows.append({"hour": int(c), "median_buses": _round(float(np.median(v)), 0), "days_with_data": int((v > 0).sum())})
            out["fleet_by_hour"] = rows
        city = d.get("city_ratio_by_15min")
        if city is not None and len(city):
            c = city[city["factor_days"] >= CITY_MIN_DAYS]
            out["city_slow"] = {"windows_checked": int(len(c)), "slow_windows": int((c["ratio_median"] >= CITY_SLOW).sum()),
                                "highest": _round(float(c["ratio_median"].max()), 2) if len(c) else None}
        sw = d.get("slow_windows")
        if sw is not None:
            out["route_slow_windows"] = int(len(sw))
        return out

    # ------------------------------------------------------------ route ranking
    def routes(self, sort="cv", q="", limit=10, label=None, known=None):
        """Ranked routes. label(route_id) gives the name shown (optional). q matches the route ID or its name (spaces ignored).
        known(route_id) tells if the route is in the current static GTFS (only those can be opened in the Buses tab)."""
        self._load()
        label = label or (lambda r: r)
        if sort not in SORTS:
            raise ValueError(f"unknown sort {sort!r}; use one of {', '.join(SORTS)}")
        col, asc, text = SORTS[sort]
        rt = self._derived.get("routes")
        rr = self._derived.get("reliability")
        if sort == "buffer":
            if rr is None:
                return {"sort": sort, "label": text, "n": 0, "rows": []}
            t = rr[rr["rel_ok"]].copy()
            t = t.merge(rt[["route_id", "cv", "pct_bunched", "pct_long_gap", "median_headway_min", "bus_pairs"]], on="route_id", how="left") if rt is not None else t
        else:
            if rt is None:
                return {"sort": sort, "label": text, "n": 0, "rows": []}
            t = rt[rt["ranked"]].copy()
            if rr is not None:
                t = t.merge(rr[["route_id", "buffer_index", "median_speed_kmh"]], on="route_id", how="left")
        t = t[t[col].notna()]
        qq = _norm(q)
        if qq:
            keep = [qq in _norm(r) or qq in _norm(label(r)) for r in t["route_id"]]
            t = t[keep]
        n = len(t)
        t = t.sort_values([col, "route_id"], ascending=[asc, True]).head(max(1, min(int(limit), 200)))
        rows = []
        for r in t.itertuples():
            g = lambda name: _py(getattr(r, name, None))
            rows.append({"route_id": r.route_id, "route": label(r.route_id), "openable": True if known is None else bool(known(r.route_id)),
                         "median_headway_min": _round(g("median_headway_min"), 1), "cv": _round(g("cv"), 2), "band": band(g("cv")),
                         "pct_bunched": _round(g("pct_bunched"), 1), "pct_long_gap": _round(g("pct_long_gap"), 1),
                         "excess_wait_min": _round(g("excess_wait_min"), 1), "buffer_index": _round(g("buffer_index"), 2),
                         "median_speed_kmh": _round(g("median_speed_kmh"), 1), "bus_pairs": g("bus_pairs")})
        return {"sort": sort, "label": text, "n": int(n), "rows": rows}

    # ------------------------------------------------------------ one route (the card in the Buses tab)
    def route(self, route_id, label=None, line_fn=None, stops=None):
        """Everything known about one route ID. line_fn(route_id, stop_a, stop_b) -> [[lat, lon], ...] and stops = {stop_id: (name, lat, lon)} are optional (map)."""
        self._load()
        label = label or (lambda r: r)
        rid = str(route_id).strip()
        if not self._d:
            return {"available": False, "route_id": rid, "route": label(rid), "command": RUN_COMMAND}
        out = {"available": True, "route_id": rid, "route": label(rid), "days": None}
        s = self.summary()
        out["days"] = s["days"]
        out["benchmarks"] = {"random_pct_bunched": 16, "random_pct_long_gap": 25, "random_cv": 1.0}
        rt = self._derived.get("routes")
        found = False
        if rt is not None:
            row = rt[rt["route_id"] == rid]
            if len(row):
                r = row.iloc[0]
                found = True
                n_rank = int(rt["ranked"].sum())
                out["spacing"] = {
                    "bus_pairs": int(r["bus_pairs"]), "headways": int(r["headways"]), "buses": _py(r["buses"]), "ranked": bool(r["ranked"]), "n_ranked": n_rank, "min_pairs": MIN_PAIRS,
                    "median_headway_min": _round(r["median_headway_min"], 1), "cv": _round(r["cv"], 2), "band": band(_py(r["cv"])),
                    "pct_bunched": _round(r["pct_bunched"], 1), "pct_long_gap": _round(r["pct_long_gap"], 1),
                    "avg_wait_min": _round(r["avg_wait_min"], 1), "even_wait_min": _round(r["even_wait_min"], 1), "excess_wait_min": _round(r["excess_wait_min"], 1),
                    "cv_better_than_pct": _round(r["cv_better_than"], 0) if r["ranked"] else None,
                    "bunched_better_than_pct": _round(r["bunched_better_than"], 0) if r["ranked"] else None,
                }
        rr = self._derived.get("reliability")
        if rr is not None:
            row = rr[rr["route_id"] == rid]
            if len(row):
                r = row.iloc[0]
                found = True
                out["reliability"] = {"sections": int(r["sections"]), "observations": int(r["observations"]), "enough": bool(r["rel_ok"]),
                                      "buffer_index": _round(r["buffer_index"], 2), "median_speed_kmh": _round(r["median_speed_kmh"], 1),
                                      "buffer_better_than_pct": _round(r["buffer_better_than"], 0) if r["rel_ok"] else None,
                                      "n_ranked": int(rr["rel_ok"].sum()), "min_sections": MIN_SECTIONS}
        sw = self._d.get("slow_windows")
        if sw is not None:
            t = sw[sw["route_id"] == rid].sort_values("ratio_median", ascending=False)
            found = found or len(t) > 0
            out["slow_windows"] = {"n": int(len(t)), "threshold": SLOW_RATIO, "worst": [{"when": str(r.time_ist), "ratio": _round(r.ratio_median, 2), "observations": int(r.observations)} for r in t.head(3).itertuples()]}
        st = self._d.get("stalls")
        if st is not None:
            t = st[st["route_id"] == rid]
            found = found or len(t) > 0
            on = t[t["kind"] == "on route"]
            out["halts"] = {"min_minutes": STALL_MIN_MIN, "factor": STALL_FACTOR, "total": int(len(t)), "on_route": int(len(on)), "terminal": int(len(t) - len(on)),
                            "longest_on_route_min": _round(float(on["took_min"].max()), 1) if len(on) else None}
        ss = self._d.get("slowest_sections")
        if ss is not None:
            t = ss[ss["route_id"] == rid].sort_values("median_kmh").head(3)
            found = found or len(t) > 0
            secs = []
            for r in t.itertuples():
                row = {"from_stop": str(r.from_stop), "to_stop": str(r.to_stop), "median_kmh": _round(r.median_kmh, 1), "observations": int(r.observations),
                       "from_stop_id": str(r.prev_stop_id), "to_stop_id": str(r.stop_id), "line": None}
                if line_fn is not None:
                    try:
                        row["line"] = line_fn(rid, str(r.prev_stop_id), str(r.stop_id))
                    except Exception:
                        row["line"] = None
                secs.append(row)
            out["slowest_sections"] = secs
        out["found"] = found
        return out

    # ------------------------------------------------------------ lists of the History tab
    def hotspots(self, limit=10, line_fn=None):
        """Stop pairs that are slow on 3 or more route IDs (all routes together), slowest first."""
        self._load()
        hs = self._d.get("congestion_hotspots")
        if hs is None:
            return {"n": 0, "rows": []}
        t = hs.sort_values("median_kmh").head(max(1, min(int(limit), 100)))
        rows = []
        for r in t.itertuples():
            row = {"from_stop": str(r.from_stop), "to_stop": str(r.to_stop), "from_stop_id": str(r.prev_stop_id), "to_stop_id": str(r.stop_id),
                   "median_kmh": _round(r.median_kmh, 1), "routes": int(r.routes), "observations": int(r.observations), "line": None}
            if line_fn is not None:
                try:
                    row["line"] = line_fn(str(r.prev_stop_id), str(r.stop_id))
                except Exception:
                    row["line"] = None
            rows.append(row)
        return {"n": int(len(hs)), "rows": rows}

    def stops(self, limit=10, stop_fn=None):
        """Busiest stops (passes per day in the collected hours)."""
        self._load()
        bs = self._d.get("busiest_stops")
        if bs is None:
            return {"n": 0, "rows": []}
        t = bs.sort_values("passes", ascending=False).head(max(1, min(int(limit), 100)))
        rows = []
        for r in t.itertuples():
            row = {"stop_id": str(r.stop_id), "name": str(r.stop_name), "passes_per_day": _round(r.passes_per_day, 0), "routes": int(r.routes), "buses": int(r.buses), "lat": None, "lon": None}
            if stop_fn is not None:
                try:
                    info = stop_fn(str(r.stop_id))
                    if info:
                        row.update({"lat": info[1], "lon": info[2]})
                        row["name"] = info[0] or row["name"]
                except Exception:
                    pass
            rows.append(row)
        return {"n": int(len(bs)), "rows": rows}

    def halts(self, label=None):
        """Long halts: counts by kind and duration, and the routes with most halts on the route."""
        self._load()
        st = self._d.get("stalls")
        if st is None:
            return {"available": False}
        label = label or (lambda r: r)
        on = st[st["kind"] == "on route"]
        edges = [(0, 10, "5-10 min"), (10, 20, "10-20 min"), (20, 30, "20-30 min"), (30, 60, "30-60 min"), (60, 1e12, "over 60 min")]
        by_len = [{"name": nm, "n": int(((on["took_min"] > lo) & (on["took_min"] <= hi)).sum())} for lo, hi, nm in edges]
        top = on.groupby("route_id").size().sort_values(ascending=False).head(5)
        sw = self._d.get("slow_windows")
        top_sw = []
        if sw is not None and len(sw):
            top_sw = [{"route_id": rid, "route": label(rid), "n": int(n)} for rid, n in sw.groupby("route_id").size().sort_values(ascending=False).head(5).items()]
        return {"available": True, "min_minutes": STALL_MIN_MIN, "factor": STALL_FACTOR, "slow_ratio": SLOW_RATIO, "total": int(len(st)), "on_route": int(len(on)), "terminal": int(len(st) - len(on)), "by_length": by_len,
                "top_routes": [{"route_id": rid, "route": label(rid), "n": int(n)} for rid, n in top.items()], "top_slow_window_routes": top_sw}


    # ------------------------------------------------------------ where things happen (map layers of the History tab)
    def halt_places(self, limit=10, ends=False, stop_fn=None, line_fn=None):
        """Stop pairs where most long halts happened. ends=False leaves out the halts at the route ends (terminal queues are normal)."""
        self._load()
        st = self._d.get("stalls")
        if st is None:
            return {"available": False, "command": RUN_COMMAND, "rows": [], "n": 0}
        t = st if ends else st[st["kind"] == "on route"]
        if not len(t):
            return {"available": True, "ends": bool(ends), "n": 0, "n_halts": 0, "rows": []}
        t = t.assign(is_terminal=(t["kind"] == "terminal"))
        g = t.groupby(["prev_stop_id", "stop_id"]).agg(n=("took_min", "size"), routes=("route_id", "nunique"), buses=("vehicle_id", "nunique"),
                                                        median_min=("took_min", "median"), longest_min=("took_min", "max"), terminal_n=("is_terminal", "sum")).reset_index()
        g = g.sort_values(["n", "longest_min"], ascending=[False, False])
        name = (lambda sid: (stop_fn(sid) or (sid,))[0]) if stop_fn is not None else (lambda sid: sid)
        rows = []
        for r in g.head(max(1, min(int(limit), 100))).itertuples():
            row = {"from_stop_id": str(r.prev_stop_id), "to_stop_id": str(r.stop_id), "from_stop": str(name(str(r.prev_stop_id))), "to_stop": str(name(str(r.stop_id))),
                   "n": int(r.n), "routes": int(r.routes), "buses": int(r.buses), "median_min": _round(r.median_min, 1), "longest_min": _round(r.longest_min, 1),
                   "at_route_end": bool(r.terminal_n * 2 > r.n), "line": None}
            if line_fn is not None:
                try:
                    row["line"] = line_fn(str(r.prev_stop_id), str(r.stop_id))
                except Exception:
                    row["line"] = None
            rows.append(row)
        return {"available": True, "ends": bool(ends), "n": int(len(g)), "n_halts": int(len(t)), "rows": rows}


    def bunch_places(self, limit=10, ends=False, stop_fn=None):
        """Stops with most bunched gaps. ends=False counts only stops that are not among the first or last 3 stops of a route."""
        self._load()
        bp = self._d.get("bunching_by_stop")
        if bp is None:
            return {"available": False, "command": BUNCH_COMMAND, "rows": [], "n": 0}
        hcol, bcol = ("headways", "bunched") if ends else ("headways_mid", "bunched_mid")
        tot_h, tot_b = float(bp[hcol].sum()), float(bp[bcol].sum())
        t = bp[bp[hcol] >= MIN_PLACE_HEADWAYS].sort_values([bcol, hcol], ascending=[False, False])
        rows = []
        for r in t.head(max(1, min(int(limit), 100))).itertuples():
            info = stop_fn(str(r.stop_id)) if stop_fn is not None else None
            h_, b_ = int(getattr(r, hcol)), int(getattr(r, bcol))
            rows.append({"stop_id": str(r.stop_id), "name": (info[0] if info and info[0] else str(r.stop_name)), "lat": info[1] if info else None, "lon": info[2] if info else None,
                         "routes": int(r.routes), "headways": h_, "bunched": b_, "pct_bunched": _round(100 * b_ / h_, 1) if h_ else None})
        return {"available": True, "ends": bool(ends), "n": int(len(t)), "min_headways": MIN_PLACE_HEADWAYS, "overall_pct": _round(100 * tot_b / tot_h, 1) if tot_h else None, "rows": rows}


# ============================ helpers that connect the History to the dashboard's static GTFS (used by app.py)
def label_fn(dash):
    """route_id -> the short name shown on the page."""
    st = getattr(dash, "static", None)
    return (lambda r: st.label(r)) if st is not None else (lambda r: r)


def route_line_fn(dash):
    """(route_id, stop_a, stop_b) -> the road line of that stretch (the same function the live monitor uses)."""
    mon = getattr(dash, "monitor", None)
    if mon is None:
        return None
    return lambda rid, a, b: mon._stretch_line(rid, a, b)


def pair_line_fn(dash):
    """(stop_a, stop_b) -> a road line, found through any route that goes from a to b; a straight line if none is found."""
    mon, st = getattr(dash, "monitor", None), getattr(dash, "static", None)
    if mon is None or st is None:
        return None

    def f(a, b):
        for p, k in st.stop_routes.get(a, []):
            ids = p.stop_ids
            if k + 1 < len(ids) and ids[k + 1] == b:
                return mon._stretch_line(p.route_id, a, b)
        return mon._stretch_line(None, a, b)
    return f


def stop_fn(dash):
    """stop_id -> (name, lat, lon) or None."""
    st = getattr(dash, "static", None)
    return (lambda sid: st.stops.get(sid)) if st is not None else None

