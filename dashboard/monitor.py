"""
monitor.py - LIVE monitoring for the dashboard (the live version of what analytics/monitor_analytics.py does on old days).

Framework-free (no FastAPI). dashboard/core.py owns one Monitor; dashboard/app.py shows its answers.

What it does
  * RECORDER   every minute one row (buses running / moving / standing / stale, unresolved share, ping age, traffic number,
               mean speed, feed) is kept in memory and appended to data/live_monitor/<IST date>.csv (about 100 KB a day).
               On start the last 24 hours are read back, so the charts are not empty after a restart.
  * SLOW ROUTES  routes whose observed / normal stop-to-stop time of the last 20 minutes is high (from the AI engine, eta/live_eta.py).
  * BUNCHING     two buses of the same route and direction that are much closer in TIME than the usual gap (default: under 25%).
  * LONG GAPS    two neighbouring buses much farther apart than the usual gap (default: over 2x). Only "possible": a bus that is
                 missing from the feed looks like a gap.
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
           "traffic", "traffic_events", "mean_kmh", "fallback"]
KEEP_ROWS = 24 * 60

FRESH_S = 120            # a bus not heard from for longer is not used for bunching / halted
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


def _num(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


class Monitor:
    def __init__(self, dash, every_s=60.0, folder=None, keep_rows=KEEP_ROWS):
        from dashboard.planner import Headways
        self.dash = dash
        self.every_s = float(every_s)
        self.folder = Path(folder) if folder else Path(dash.headways_path).parent / "live_monitor"
        self.rows = deque(maxlen=keep_rows)
        self.headways = Headways(dash.headways_path)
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

    def _append_file(self, row):
        try:
            p = self._file(row["t"])
            p.parent.mkdir(parents=True, exist_ok=True)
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

    def measure(self, now=None):
        """The numbers of the city pulse right now."""
        d, f = self.dash, self.dash.fleet
        now = time.time() if now is None else now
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
                "fallback": 1 if d._on_fallback() else 0}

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

    def bunching(self, now=None):
        """Bunched pairs and possible long gaps between neighbouring buses of the same route and direction.
        Only buses that are fresh (heard from in the last 2 min), sure about their direction, on their route line and not in the
        terminal areas are used. The usual gap needs data/headways.csv.gz."""
        d, f = self.dash, self.dash.fleet
        ex = self.dash_ex()
        now = time.time() if now is None else now
        hour, weekend = self._when(now)
        if not self.headways.loaded:
            return {"available": False, "reason": "no bus-gap table yet: run  uv run python dashboard/build_headways.py",
                    "bunched": [], "long_gaps": [], "routes_checked": 0}
        groups = {}
        for b in list(f.buses.values()):
            if not b.route_id or f.age(b) > FRESH_S:
                continue
            a = f.assignment(b)
            if not a or a.conf == "guess" or a.perp > ex.OFF_ROUTE_M or a.prog < END_ZONE_M or a.prog > a.pat.total - END_ZONE_M:
                continue
            groups.setdefault((a.pat.route_id, a.pat.direction), []).append((a.prog, b, a.pat))
        bunched, longs, checked = [], [], 0
        for (rid, _dir), items in groups.items():
            if len(items) < 2:
                continue
            usual = self.headways.gap_s(rid, hour, weekend)
            if usual is None:
                continue
            checked += 1
            items.sort(key=lambda x: x[0])
            for (p0, b0, pat), (p1, b1, _) in zip(items, items[1:]):
                dt, from_data = self._time_gap_s(pat, p0, p1)
                row = {"route": d.static.label(rid), "route_id": rid, "pattern": f"{pat.route_id}|{pat.direction}",
                       "headsign": pat.headsign, "rear": b0.key, "front": b1.key,
                       "gap_min": round(dt / 60, 1), "usual_min": round(usual / 60, 1), "gap_m": int(p1 - p0),
                       "ratio": round(dt / usual, 2), "time_from_history": from_data,
                       "rear_pos": [round(b0.lat, 5), round(b0.lon, 5)], "front_pos": [round(b1.lat, 5), round(b1.lon, 5)]}
                if dt < BUNCH_FRAC * usual:
                    bunched.append(row)
                elif dt > GAP_FACTOR * usual and usual <= MAX_USUAL_GAP_S:
                    longs.append(row)
        bunched.sort(key=lambda r: r["ratio"])
        longs.sort(key=lambda r: -r["ratio"])
        return {"available": True, "reason": None, "bunched": bunched[:25], "n_bunched": len(bunched),
                "long_gaps": longs[:25], "n_long_gaps": len(longs), "routes_checked": checked,
                "bunch_below": BUNCH_FRAC, "long_above": GAP_FACTOR, "hour_ist": hour, "weekend": weekend}

    def halted(self, now=None):
        """Buses that have stayed within 30 m for 5 minutes or more, away from the start and end of their route."""
        d, f = self.dash, self.dash.fleet
        out, at_end = [], 0
        for key, (la, lo, since) in list(self.anchor.items()):
            b = f.buses.get(key)
            if b is None or f.age(b) > FRESH_S:
                continue
            dur = b.ts - since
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
        out = {"live": self.dash.source is not None, "server_time": t, "now": self.measure(t),
               "slow_routes": self.slow_routes(t), "bunching": self.bunching(t), "halted": self.halted(t),
               "recorder": {"every_s": self.every_s, "rows_in_memory": len(self.rows), "folder": str(self.folder),
                            "write_error": self.write_error}}
        if now is None:
            self._cache = (f.snap, out)
        return out
