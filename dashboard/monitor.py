"""
monitor.py - LIVE monitoring for the dashboard (the live version of what analytics/monitor_analytics.py does on old days).

Framework-free (no FastAPI). dashboard/core.py owns one Monitor; dashboard/app.py shows its answers.

What it does
  * RECORDER   every minute one row (buses running / moving / standing / stale, unresolved share, ping age, traffic number,
               mean speed, feed) is kept in memory and appended to data/live_monitor/<IST date>.csv (about 100 KB a day).
               On start the last 24 hours are read back, so the charts are not empty after a restart.
  * SLOW ROUTES  routes whose observed / normal stop-to-stop time of the last 20 minutes is high (from the AI engine, eta/live_eta.py).
  * BUNCHING     two buses of the same route and direction that are much closer in TIME than the usual gap (default: under 25%).
                 A bus that has stood within 30 m for 5 minutes or more (parked, on a break) is left out and only counted, because it
                 is not running with the others. It is judged by position over time only, never by route_id or trip_id changes.
  * LONG GAPS    two neighbouring buses much farther apart than the usual gap (default: over 2x). Only "possible": a bus that is
                 missing from the feed looks like a gap.
  * HOTSPOTS     road stretches (one stop to the next) where the buses of ALL routes together took clearly longer than normal in the
                 last 20 minutes (from the AI engine's stop-to-stop times; needs several buses, so one slow bus is not a hotspot).
  * NOW vs USUAL the median speed of the stop pairs finished in the last 20 minutes against the usual speed of this hour
                 (data/speed_by_hour.csv, dashboard/build_speed_by_hour.py; same definition, so the two can be compared).
  * HALTED       a bus that stayed within 30 m for 5 minutes or more, not at the start or end of its route (terminal queues,
                 driver breaks and parking look the same, so these are "halted", not "jammed").

The usual gap comes from data/headways.csv.gz (dashboard/build_headways.py). Time between two buses = the typical travel time
(history table) between their positions along the route. No lateness against the timetable is claimed anywhere.
"""
import csv
import math
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

IST = 19800
COLUMNS = ["t", "buses", "moving", "standing", "stale", "unresolved", "resolved_pct", "ping_p50_s", "ping_p90_s",
           "traffic", "traffic_events", "mean_kmh", "fallback", "sect_kmh", "usual_kmh", "hotspots", "bunched"]
KEEP_ROWS = 24 * 60

FRESH_S = 120            # a bus not heard from for longer is not used for bunching / halted
BUNCH_HOLD = 2           # a pair must be close in this many feed snapshots in a row before it counts as bunched
BUNCH_FRAC = 0.25        # bunched: time gap under this share of the usual gap (same as monitor_analytics.py)
GAP_FACTOR = 2.0         # long gap: time gap above this multiple of the usual gap
MAX_USUAL_GAP_S = 2400   # routes with a usual gap above 40 min are not checked for long gaps (too few buses to judge)
END_ZONE_M = 200         # progress within this distance of the start or end of the route = terminal area
FALLBACK_SPEED_MS = 4.2  # about 15 km/h, used for the time gap when the history table does not know the route
HALT_RADIUS_M = 30
HALT_MIN_S = 300
SLOW_RATIO = 1.25
SLOW_MIN_EVENTS = 6
CITY_SPEED_MAX_KMH = 80
HOT_WINDOW_S = 1200      # hotspots and "now" speed use the stop-to-stop times of the last 20 minutes
HOT_MIN_EVENTS = 4       # a stretch needs this many stop-to-stop times ...
HOT_MIN_BUSES = 3        # ... from this many different buses
HOT_RATIO = 1.5          # mean observed / normal time of the stretch at least this (1.5 = 50% slower)
HOT_MEDIAN = 1.3         # and the median at least this, so one very slow bus cannot make a hotspot
HOT_MIN_M = 150          # shorter stretches are timed too coarsely
SPEED_MIN_N = 40         # "now" speed needs this many finished stop pairs
END_STOPS = 2            # first and last 3 stops of a route are left out (same as monitor_analytics.py)
MAX_SEG_KMH = 80


def _num(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


class SpeedTable:
    """Usual speed of every hour (data/speed_by_hour.csv, made by dashboard/build_speed_by_hour.py)."""

    def __init__(self, path=None):
        self.rows = {}
        p = Path(path) if path else None
        if p and p.exists():
            try:
                import pandas as pd
                df = pd.read_csv(p)
                for r in df.itertuples():
                    self.rows[(r.daytype == "weekend", int(r.hour))] = {"median": float(r.median_kmh), "p25": float(r.p25_kmh), "p75": float(r.p75_kmh),
                                                                        "obs": int(r.observations), "days": int(r.days)}
            except Exception:
                self.rows = {}

    @property
    def loaded(self):
        return bool(self.rows)

    def get(self, weekend, hour):
        return self.rows.get((bool(weekend), int(hour) % 24))


class Monitor:
    def __init__(self, dash, every_s=60.0, folder=None, keep_rows=KEEP_ROWS, speed_path=None):
        from dashboard.planner import Headways
        self.dash = dash
        self.every_s = float(every_s)
        self.folder = Path(folder) if folder else Path(dash.headways_path).parent / "live_monitor"
        self.rows = deque(maxlen=keep_rows)
        self.headways = Headways(dash.headways_path)
        self.speed_table = SpeedTable(speed_path or Path(dash.headways_path).parent / "speed_by_hour.csv")
        self._sections = {}                # (route_id, from stop index) -> what we know about that stop pair
        self._lines = {}                   # (route_id, stop a, stop b) -> road line of the stretch
        self._header_ok = set()
        self._held = {}                    # (rear bus, front bus) -> (snapshots in a row it was bunched, time it started)
        self._scan_cache, self._hold_snap = None, None
        self.anchor = {}                   # vehicle -> (lat, lon, ping time since it has been within HALT_RADIUS_M)
        self._snap = -1
        self._last_sample = 0.0
        self._cache = None                 # (snapshot number, answer of live())
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.write_error = None
        self._loaded = False

    # ------------------------------------------------------------------ files
    def _file(self, t):
        return self.folder / (datetime.fromtimestamp(t + IST, timezone.utc).strftime("%Y-%m-%d") + ".csv")

    def load(self, now=None):
        """Read the last 24 hours back from the daily files."""
        now = time.time() if now is None else now
        rows = []
        for day in (now - 86400, now):
            p = self._file(day)
            if not p.exists():
                continue
            try:
                with open(p, newline="") as fh:
                    for r in csv.DictReader(fh):
                        try:
                            row = {c: (None if r.get(c, "") in ("", "nan") else float(r[c])) for c in COLUMNS}
                        except ValueError:
                            continue
                        if row["t"] is not None and row["t"] >= now - 86400:
                            rows.append(row)
            except OSError:
                continue
        rows.sort(key=lambda r: r["t"])
        with self._lock:
            have = {r["t"] for r in self.rows}
            for r in rows:
                if r["t"] not in have:
                    self.rows.append(r)
            self.rows = deque(sorted(self.rows, key=lambda r: r["t"]), maxlen=self.rows.maxlen)
        self._loaded = True
        return len(rows)

    def _ensure_header(self, p):
        """A file of an older version has fewer columns: rewrite it once with the current columns (old rows get empty cells)."""
        if p in self._header_ok or not p.exists():
            self._header_ok.add(p)
            return
        with open(p, newline="") as fh:
            rows = list(csv.reader(fh))
        if rows and rows[0] != COLUMNS and set(rows[0]) <= set(COLUMNS):
            head = rows[0]
            tmp = p.with_suffix(".tmp")
            with open(tmp, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(COLUMNS)
                for r in rows[1:]:
                    d = dict(zip(head, r))
                    w.writerow([d.get(c, "") for c in COLUMNS])
            tmp.replace(p)
        self._header_ok.add(p)

    def _append_file(self, row):
        try:
            p = self._file(row["t"])
            p.parent.mkdir(parents=True, exist_ok=True)
            self._ensure_header(p)
            new = not p.exists()
            with open(p, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(COLUMNS)
                w.writerow(["" if row[c] is None else row[c] for c in COLUMNS])
            self.write_error = None
        except OSError as e:                       # a full disk or read-only folder must never stop the dashboard
            self.write_error = str(e)

    # ------------------------------------------------------------------ recorder
    def start(self):
        if self._thread is not None:
            return
        if not self._loaded:
            self.load()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="monitor")
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.wait(5.0):
            try:
                self.tick()
            except Exception as e:                 # keep running; the message is shown in the Monitor pane
                self.write_error = f"monitor error: {type(e).__name__}: {e}"

    def tick(self, now=None):
        """Called every few seconds: update the halt tracker when a new feed snapshot arrived, record a row once per minute."""
        f = self.dash.fleet
        now = time.time() if now is None else now
        if f.snap != self._snap and f.buses:
            self._snap = f.snap
            self._track()
            if self.headways.loaded:
                try:
                    self._track_bunching(now)
                except Exception:
                    pass                                           # the bunching check must never stop the recorder
        if f.buses and now - self._last_sample >= self.every_s:
            self._last_sample = now
            return self.sample(now)
        return None

    def _track(self):
        f = self.dash.fleet
        hav = self.dash_ex().hav
        buses = f.buses
        for key, b in buses.items():
            a = self.anchor.get(key)
            if a is None or hav(a[0], a[1], b.lat, b.lon) > HALT_RADIUS_M:
                self.anchor[key] = (b.lat, b.lon, b.ts)
        for key in [k for k in self.anchor if k not in buses]:
            del self.anchor[key]

    @staticmethod
    def dash_ex():
        from dashboard import core
        return core.ex

    def measure(self, now=None, parts=None):
        """The numbers of the city pulse right now. parts = already computed {"speed", "hotspots", "bunching"} (live() has them)."""
        d, f = self.dash, self.dash.fleet
        now = time.time() if now is None else now
        parts = parts or {}

        def part(name, fn):
            if name in parts:
                return parts[name]
            try:
                return fn(now)
            except Exception:
                return None
        sp, hs, bn = part("speed", self.speed_now), part("hotspots", self.hotspots), part("bunching", self.bunching)
        buses = list(f.buses.values())
        n = len(buses)
        from dashboard.core import STALE_S
        ages = np.array([f.age(b) for b in buses], float) if n else np.array([])
        stale = int((ages > STALE_S).sum()) if n else 0
        standing = sum(1 for b, a in zip(buses, ages) if a <= STALE_S and d._standing(b))
        moving = max(0, n - stale - standing)
        unres = sum(1 for b in buses if not b.route_id)
        speeds = []
        for b, a in zip(buses, ages):
            if a <= STALE_S and not d._standing(b):
                v = f._kmh(f.speed_calc(b))
                if v is not None and 0 < v <= CITY_SPEED_MAX_KMH:
                    speeds.append(v)
        tf, tn, _ = d.traffic_factor()
        return {"t": now, "buses": n, "moving": moving, "standing": standing, "stale": stale, "unresolved": unres,
                "resolved_pct": round(100.0 * (n - unres) / n, 1) if n else None,
                "ping_p50_s": round(float(np.percentile(ages, 50)), 1) if n else None,
                "ping_p90_s": round(float(np.percentile(ages, 90)), 1) if n else None,
                "traffic": None if tf is None else round(tf, 3), "traffic_events": tn,
                "mean_kmh": round(float(np.mean(speeds)), 1) if speeds else None,
                "fallback": 1 if d._on_fallback() else 0,
                "sect_kmh": sp.get("now_kmh") if sp else None, "usual_kmh": sp.get("usual_kmh") if sp else None,
                "hotspots": hs["n_hotspots"] if hs and hs.get("available") else None,
                "bunched": bn["n_bunched"] if bn and bn.get("available") else None}

    def sample(self, now=None):
        row = self.measure(now)
        with self._lock:
            self.rows.append(row)
        self._append_file(row)
        return row

    def history(self, minutes=180):
        minutes = max(1, min(int(minutes), 24 * 60))
        now = time.time()
        with self._lock:
            rows = [r for r in self.rows if r["t"] >= now - minutes * 60]
        return {"every_s": self.every_s, "minutes": minutes, "n": len(rows), "server_time": now,
                "file_folder": str(self.folder), "write_error": self.write_error,
                "series": {c: [_num(r[c]) for r in rows] for c in COLUMNS}}

    # ------------------------------------------------------------------ live checks
    def _when(self, now):
        ist = datetime.fromtimestamp(now + IST, timezone.utc)
        return ist.hour, ist.weekday() >= 5

    # ------------------------------------------------------------------ stop-to-stop times of the AI engine: hotspots and speed
    def _recent_segs(self, ts, window):
        """(t_end, route_id, from stop index, seconds, ratio, vehicle) of the stop pairs finished in the last `window` seconds."""
        ai = self.dash.fleet.ai
        with ai.lock:
            segs = list(ai.events.segs)
        return [s for s in segs if ts - window <= s[0] <= ts]

    def _section(self, rid, k):
        """What we know about the stop pair k -> k+1 of a route_id (cached): stop ids, names, metres, and whether it is near a route end."""
        key = (rid, k)
        if key in self._sections:
            return self._sections[key]
        info = None
        pat = self.dash.fleet.ai.pats.get(rid)
        if pat is not None and 0 <= k and k + 1 < len(pat.stop_ids):
            n, st = len(pat.stop_ids), self.dash.static.stops
            a, b = pat.stop_ids[k], pat.stop_ids[k + 1]
            info = {"a": a, "b": b, "na": st[a][0] if a in st else a, "nb": st[b][0] if b in st else b,
                    "m": float(pat.stop_prog[k + 1] - pat.stop_prog[k]),
                    "near_end": (k + 1) <= END_STOPS or (k + 1) >= n - 1 - END_STOPS}
        self._sections[key] = info
        return info

    def _stretch_line(self, rid, a, b):
        """Road line between stop a and the next stop b of a route_id, [[lat, lon], ...] (at most about 25 points)."""
        key = (rid, a, b)
        if key in self._lines:
            return self._lines[key]
        st = self.dash.static
        line = None
        for p in st.patterns.get(rid, []):
            ids = p.stop_ids
            for i in range(len(ids) - 1):
                if ids[i] == a and ids[i + 1] == b:
                    if p.geometry == "shape":
                        c0, c1 = float(p.cum[i]), float(p.cum[i + 1])
                        mid = [(float(la), float(lo)) for la, lo, c in zip(p.llat, p.llon, p.lcum) if c0 < c < c1]
                        pts = [p.point_at(c0)[:2]] + mid + [p.point_at(c1)[:2]]
                        step = max(1, len(pts) // 25)
                        pts = pts[::step] + ([pts[-1]] if (len(pts) - 1) % step else [])
                        line = [[round(x, 6), round(y, 6)] for x, y in pts]
                    else:
                        line = [[round(float(p.lat[i]), 6), round(float(p.lon[i]), 6)], [round(float(p.lat[i + 1]), 6), round(float(p.lon[i + 1]), 6)]]
                    break
            if line:
                break
        if line is None and a in st.stops and b in st.stops:
            line = [[round(st.stops[a][1], 6), round(st.stops[a][2], 6)], [round(st.stops[b][1], 6), round(st.stops[b][2], 6)]]
        self._lines[key] = line
        return line

    def hotspots(self, now=None):
        """Road stretches (stop to next stop, all routes pooled) that were clearly slower than normal in the last 20 minutes."""
        d, f = self.dash, self.dash.fleet
        tf, _n, why = d.traffic_factor()
        if f.ai is None or tf is None:
            return {"available": False, "reason": why, "hotspots": [], "n_hotspots": 0, "stretches_checked": 0}
        ts = f.ai.last_now or (time.time() if now is None else now)
        groups = {}
        for t_end, rid, k, dur, ratio, vid in self._recent_segs(ts, HOT_WINDOW_S):
            info = self._section(rid, k)
            if info is None or info["near_end"] or info["m"] < HOT_MIN_M:
                continue
            groups.setdefault((info["a"], info["b"]), []).append((rid, dur, ratio, vid, info))
        out = []
        for (a, b), ev in groups.items():
            if len(ev) < HOT_MIN_EVENTS or len({e[3] for e in ev}) < HOT_MIN_BUSES:
                continue
            ratios = np.array([e[2] for e in ev])
            mean, med = float(ratios.mean()), float(np.median(ratios))
            if mean < HOT_RATIO or med < HOT_MEDIAN:
                continue
            info = ev[0][4]
            m = info["m"]
            speed_now = m / float(np.mean([e[1] for e in ev])) * 3.6
            speed_usual = m / float(np.median([e[1] / e[2] for e in ev])) * 3.6
            by_route = {}
            for e in ev:
                by_route[e[0]] = by_route.get(e[0], 0) + 1
            order = sorted(by_route, key=lambda r: -by_route[r])
            line = self._stretch_line(order[0], a, b) or []
            mid = line[len(line) // 2] if line else [None, None]
            out.append({"from_stop": info["na"], "to_stop": info["nb"], "ratio": round(mean, 2), "vs_city": round(mean / tf, 2) if tf else None,
                        "events": len(ev), "buses": len({e[3] for e in ev}), "routes": [d.static.label(r) for r in order[:4]], "n_routes": len(order),
                        "speed_kmh": round(speed_now, 1), "usual_kmh": round(speed_usual, 1), "length_m": int(m),
                        "route_id": order[0], "route": d.static.label(order[0]), "line": line, "lat": mid[0], "lon": mid[1]})
        out.sort(key=lambda r: -((r["ratio"] - 1) * math.sqrt(r["events"])))
        return {"available": True, "reason": None, "hotspots": out[:20], "n_hotspots": len(out), "stretches_checked": len(groups),
                "window_min": HOT_WINDOW_S // 60, "min_events": HOT_MIN_EVENTS, "min_buses": HOT_MIN_BUSES, "threshold": HOT_RATIO,
                "city_ratio": round(tf, 3)}

    def speed_now(self, now=None):
        """Median speed of the stop pairs finished in the last 20 minutes (same rules as the usual-speed table) against the usual speed of this hour."""
        d, f = self.dash, self.dash.fleet
        now = time.time() if now is None else now
        hour, weekend = self._when(now)
        out = {"available": False, "reason": None, "hour": hour, "weekend": bool(weekend), "now_kmh": None, "n": 0, "usual_kmh": None,
               "p25_kmh": None, "p75_kmh": None, "pct_vs_usual": None, "table_days": None, "window_min": HOT_WINDOW_S // 60}
        u = self.speed_table.get(weekend, hour)
        if u:
            out.update(usual_kmh=u["median"], p25_kmh=u["p25"], p75_kmh=u["p75"], table_days=u["days"])
        if f.ai is None:
            out["reason"] = "the stop-to-stop speed needs the AI engine (models/ folder)"
            return out
        ts = f.ai.last_now or now
        v = []
        for t_end, rid, k, dur, ratio, vid in self._recent_segs(ts, HOT_WINDOW_S):
            info = self._section(rid, k)
            if info is None or info["near_end"] or info["m"] < HOT_MIN_M or dur <= 0:
                continue
            kmh = info["m"] / dur * 3.6
            if kmh <= MAX_SEG_KMH:
                v.append(kmh)
        out["n"] = len(v)
        if len(v) < SPEED_MIN_N:
            out["reason"] = f"only {len(v)} finished stop pairs in the last {HOT_WINDOW_S // 60} min so far (need {SPEED_MIN_N})"
            return out
        out["now_kmh"] = round(float(np.median(v)), 1)
        if u is None:
            out["reason"] = ("no usual speed for this hour yet: run  uv run python dashboard/build_speed_by_hour.py" if not self.speed_table.loaded
                             else f"our collected days have too little data for {hour:02d}h on a {'weekend' if weekend else 'weekday'}")
            out["available"] = True
            return out
        out["available"] = True
        out["pct_vs_usual"] = round(100.0 * (out["now_kmh"] / u["median"] - 1.0), 0)
        return out

    def slow_routes(self, now=None):
        d, f = self.dash, self.dash.fleet
        tf, tn, why = d.traffic_factor()
        if f.ai is None or tf is None:
            return {"available": False, "reason": why, "routes": [], "routes_with_data": 0}
        ai = f.ai
        ts = ai.last_now or (time.time() if now is None else now)
        out, with_data = [], 0
        for rid, store in list(ai.events.route.items()):
            rr, n = store.window(ts, 1200)
            if n < SLOW_MIN_EVENTS or rr != rr:
                continue
            with_data += 1
            if rr >= SLOW_RATIO:
                out.append({"route_id": rid, "route": d.static.label(rid), "ratio": round(float(rr), 2), "events": int(n),
                            "vs_city": round(float(rr) / tf, 2) if tf else None, "buses_now": len(f.by_route.get(rid, []))})
        out.sort(key=lambda r: (-r["ratio"], -r["events"]))
        return {"available": True, "reason": None, "routes": out[:15], "routes_with_data": with_data,
                "min_events": SLOW_MIN_EVENTS, "threshold": SLOW_RATIO, "window_min": 20, "city_ratio": round(tf, 3)}

    def _time_gap_s(self, pat, p_rear, p_front):
        f = self.dash.fleet
        if f.hist is not None and pat.route_id in f.hist.routes:
            C, _ = f.hist_cum(pat)
            return float(np.interp(p_front, pat.cum, C) - np.interp(p_rear, pat.cum, C)), True
        return (p_front - p_rear) / FALLBACK_SPEED_MS, False

    def _road_between(self, pat, p0, p1):
        """The road line from p0 to p1 metres along the pattern line, [[lat, lon], ...] (at most about 40 points)."""
        la0, lo0, _ = pat.point_at(p0)
        la1, lo1, _ = pat.point_at(p1)
        pts = [(la0, lo0)] + [(float(la), float(lo)) for la, lo, c in zip(pat.llat, pat.llon, pat.lcum) if p0 < c < p1] + [(la1, lo1)]
        step = max(1, len(pts) // 40)
        pts = pts[::step] + ([pts[-1]] if (len(pts) - 1) % step else [])
        return [[round(x, 6), round(y, 6)] for x, y in pts]

    def standing_s(self, b):
        """Seconds this bus has stayed within HALT_RADIUS_M of one spot (0 if the tracker has not seen it yet).
        The tracker only learns about a bus while the dashboard is running, so after a restart it takes 5 minutes to know."""
        a = self.anchor.get(b.key)
        return max(0.0, b.ts - a[2]) if a else 0.0

    def _scan(self, now):
        """Every pair of neighbouring buses of the same route and direction (one feed snapshot).
        Only buses that are fresh (heard from in the last 2 min), sure about their direction, on their route line, not in the
        terminal areas and not standing still (5 minutes or more within 30 m) are used; the standing ones are only counted.
        Returns {"routes": [{rid, pat, usual, items, pairs}], "checked": n, "standing": n}."""
        d, f = self.dash, self.dash.fleet
        ex = self.dash_ex()
        hour, weekend = self._when(now)
        groups, standing = {}, 0
        for b in list(f.buses.values()):
            if not b.route_id or f.age(b) > FRESH_S:
                continue
            a = f.assignment(b)
            if not a or a.conf == "guess" or a.perp > ex.OFF_ROUTE_M or a.prog < END_ZONE_M or a.prog > a.pat.total - END_ZONE_M:
                continue
            if self.standing_s(b) >= HALT_MIN_S:                        # parked or on a break: not running with the others
                standing += 1
                continue
            groups.setdefault((a.pat.route_id, a.pat.direction), []).append((a.prog, b, a.pat))
        routes, checked = [], 0
        for (rid, _dir), items in groups.items():
            if len(items) < 2:
                continue
            usual = self.headways.gap_s(rid, hour, weekend)
            if usual is None:
                continue
            checked += 1
            items.sort(key=lambda x: x[0])
            pairs = []
            for i, ((p0, b0, pat), (p1, b1, _)) in enumerate(zip(items, items[1:])):
                dt, from_data = self._time_gap_s(pat, p0, p1)
                pairs.append({"i": i, "dt": dt, "from_data": from_data, "key": (b0.key, b1.key),
                              "bunched": dt < BUNCH_FRAC * usual, "long": dt > GAP_FACTOR * usual and usual <= MAX_USUAL_GAP_S})
            routes.append({"rid": rid, "pat": items[0][2], "usual": usual, "items": items, "pairs": pairs})
        return {"routes": routes, "checked": checked, "standing": standing, "hour": hour, "weekend": weekend}

    def _track_bunching(self, now):
        """Once per feed snapshot: scan the pairs and count in how many snapshots in a row each bunched pair has been close."""
        f = self.dash.fleet
        scan = self._scan(now)
        held = {}
        for r in scan["routes"]:
            for pr in r["pairs"]:
                if pr["bunched"]:
                    old = self._held.get(pr["key"])
                    held[pr["key"]] = (old[0] + 1 if old else 1, old[1] if old else now)
        self._held, self._scan_cache, self._hold_snap = held, scan, f.snap

    def bunching(self, now=None):
        """Bunched groups ("platoons": 2 or more buses of one route and direction, close behind each other) and possible long gaps.
        A pair counts as bunched only after it was close in BUNCH_HOLD feed snapshots in a row (one snapshot can be GPS noise).
        A neighbouring pair that is bunched next to another bunched pair joins the group, so 3 buses in a row are one group of 3,
        and a pair on its own is a group of 2. The usual gap needs data/headways.csv.gz."""
        d, f = self.dash, self.dash.fleet
        now = time.time() if now is None else now
        if not self.headways.loaded:
            return {"available": False, "reason": "no bus-gap table yet: run  uv run python dashboard/build_headways.py",
                    "bunched": [], "long_gaps": [], "routes_checked": 0}
        if self._scan_cache is None or self._hold_snap != f.snap:
            self._track_bunching(now)
        scan = self._scan_cache
        bunched, longs, n_pending = [], [], 0
        for r in scan["routes"]:
            rid, pat, usual, items, pairs = r["rid"], r["pat"], r["usual"], r["items"], r["pairs"]
            label = d.static.label(rid)
            n_pending += sum(1 for pr in pairs if pr["bunched"] and self._held.get(pr["key"], (0,))[0] < BUNCH_HOLD)
            run = []
            for pr in pairs + [None]:
                if pr is not None and pr["bunched"] and self._held.get(pr["key"], (0,))[0] >= BUNCH_HOLD:
                    run.append(pr)
                    continue
                if run:                                                            # a group ends here
                    first, last = run[0]["i"], run[-1]["i"] + 1
                    bus = items[first:last + 1]
                    span_s = sum(x["dt"] for x in run)
                    ratio = span_s / (len(run) * usual)
                    bunched.append({
                        "id": f"{rid}|{pat.direction}|{bus[0][1].key}", "route": label, "route_id": rid, "pattern": f"{pat.route_id}|{pat.direction}",
                        "headsign": pat.headsign, "size": len(bus),
                        "buses": [{"vehicle": b.key, "lat": round(b.lat, 5), "lon": round(b.lon, 5)} for _p, b, _pt in bus],
                        "rear": bus[0][1].key, "front": bus[-1][1].key, "gap_min": round(span_s / 60, 1), "usual_min": round(usual / 60, 1),
                        "gap_m": int(bus[-1][0] - bus[0][0]), "ratio": round(ratio, 2), "time_from_history": all(x["from_data"] for x in run),
                        "severity": round(min(1.0, max(0.0, 1.0 - ratio / BUNCH_FRAC)), 2),
                        "rear_pos": [round(bus[0][1].lat, 5), round(bus[0][1].lon, 5)], "front_pos": [round(bus[-1][1].lat, 5), round(bus[-1][1].lon, 5)],
                        "held_updates": min(self._held[x["key"]][0] for x in run), "since": min(self._held[x["key"]][1] for x in run),
                        "path": self._road_between(pat, bus[0][0], bus[-1][0])})
                    run = []
                if pr is not None and pr["long"]:
                    (p0, b0, _), (p1, b1, _) = items[pr["i"]], items[pr["i"] + 1]
                    longs.append({"route": label, "route_id": rid, "pattern": f"{pat.route_id}|{pat.direction}", "headsign": pat.headsign,
                                  "rear": b0.key, "front": b1.key, "gap_min": round(pr["dt"] / 60, 1), "usual_min": round(usual / 60, 1),
                                  "gap_m": int(p1 - p0), "ratio": round(pr["dt"] / usual, 2), "time_from_history": pr["from_data"],
                                  "rear_pos": [round(b0.lat, 5), round(b0.lon, 5)], "front_pos": [round(b1.lat, 5), round(b1.lon, 5)], "_p": (pat, p0, p1)})
        bunched.sort(key=lambda r: r["ratio"])
        longs.sort(key=lambda r: -r["ratio"])
        longs = longs[:25]
        for r in longs:                                                            # the road line only for the ones we send
            pat, p0, p1 = r.pop("_p")
            r["path"] = self._road_between(pat, p0, p1)
        return {"available": True, "reason": None, "bunched": bunched[:25], "n_bunched": len(bunched),
                "n_bunched_buses": sum(g["size"] for g in bunched), "n_pending": n_pending, "hold_updates": BUNCH_HOLD,
                "long_gaps": longs, "n_long_gaps": sum(1 for r in scan["routes"] for pr in r["pairs"] if pr["long"]), "routes_checked": scan["checked"],
                "n_standing_left_out": scan["standing"], "stand_min_minutes": HALT_MIN_S / 60, "stand_radius_m": HALT_RADIUS_M,
                "bunch_below": BUNCH_FRAC, "long_above": GAP_FACTOR, "hour_ist": scan["hour"], "weekend": scan["weekend"]}

    def halted(self, now=None):
        """Buses that have stayed within 30 m for 5 minutes or more, away from the start and end of their route."""
        d, f = self.dash, self.dash.fleet
        out, at_end = [], 0
        for key, (la, lo, since) in list(self.anchor.items()):
            b = f.buses.get(key)
            if b is None or f.age(b) > FRESH_S:
                continue
            dur = self.standing_s(b)
            if dur < HALT_MIN_S:
                continue
            a = f.assignment(b)
            if not a:
                continue                                        # without a route we cannot tell a terminal from a jam
            if a.prog < END_ZONE_M or a.prog > a.pat.total - END_ZONE_M:
                at_end += 1
                continue
            out.append({"vehicle": b.key, "route": d.static.label(b.route_id), "route_id": b.route_id, "headsign": a.pat.headsign,
                        "minutes": round(dur / 60, 1), "lat": round(b.lat, 5), "lon": round(b.lon, 5),
                        "progress_pct": round(100.0 * a.prog / max(a.pat.total, 1), 0), "ping_age_s": round(f.age(b), 0)})
        out.sort(key=lambda r: -r["minutes"])
        return {"halted": out[:30], "n_halted": len(out), "n_at_route_ends": at_end, "min_minutes": HALT_MIN_S / 60, "radius_m": HALT_RADIUS_M}

    # ------------------------------------------------------------------ everything for the Monitor pane
    def live(self, now=None):
        """Slow routes, bunching, long gaps, halted buses and the numbers of now. Cached until the next feed snapshot."""
        f = self.dash.fleet
        if now is None and self._cache is not None and self._cache[0] == f.snap:
            return self._cache[1]
        t = time.time() if now is None else now
        parts = {"speed": self.speed_now(t), "hotspots": self.hotspots(t), "bunching": self.bunching(t)}
        out = {"live": self.dash.source is not None, "server_time": t, "now": self.measure(t, parts),
               "slow_routes": self.slow_routes(t), "bunching": parts["bunching"], "halted": self.halted(t),
               "hotspots": parts["hotspots"], "speed": parts["speed"],
               "recorder": {"every_s": self.every_s, "rows_in_memory": len(self.rows), "folder": str(self.folder),
                            "write_error": self.write_error}}
        if now is None:
            self._cache = (f.snap, out)
        return out
