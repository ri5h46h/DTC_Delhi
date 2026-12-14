"""
core.py - the dashboard engine (no web framework in here, so it can be tested alone).

It re-uses the parts of explorer/delhi_bus_tui.py that already work and are tested:
  load_static / Static / Pattern   static GTFS + road shapes (the same "metres along the route" as the ETA scripts)
  HistTable                        history ETA (typical stop-to-stop times, from build_eta_table.py)
  Fleet                            live buses, direction of each bus, stop board with history ETA and AI ETA
  FeedManager / DemoSource         Transport Stack feed with OTD as fallback, or fake buses (--demo)
  fetch_loop                       the background refresh loop
Nothing of the explorer is changed. The AI ETA (train_eta_v2 models) is switched on by Fleet when the models are found.

No lateness against the timetable is computed anywhere: trip ids do not link reliably to the timetable.
"""
import sys
import threading
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "explorer"))
import delhi_bus_tui as ex  # noqa: E402  (the explorer; importing it does not start anything)

MIN_REFRESH_S, MAX_REFRESH_S = 10, 300      # seconds between two feed requests (not below 10, like the collector)
STALE_S = 300          # a bus whose last ping is older than this is not shown
MAX_ETA_S = 5400       # ETAs above 90 minutes are hidden
AT_STOP_M = 30         # closer than this to the stop = "at the stop"

# Fleet.stop_board() calls the ETA source "src". We give each one a plain name and a plain-words label.
METHOD = {
    "AI": ("model", "AI estimate with a 10-90% range"),
    "history": ("history", "typical past travel times"),
    "hist*": ("history_partial", "typical past times, partly speed-based"),
    "real": ("speed", "distance / speed (rough guess)"),
    "calc": ("speed", "distance / speed (rough guess)"),
    "assumed": ("speed", "distance / speed (rough guess)"),
}


class NotFound(Exception):
    pass


class BadRequest(Exception):
    pass


class _Force(threading.Event):
    """fetch_loop waits on this event between two feed requests. We note when the wait starts, so the page can count down."""
    wait_started = None
    wait_timeout = 0.0
    interval_fn = None          # when set: how long to wait, asked again every half second, so a new refresh time works at once

    def wait(self, timeout=None):
        start = time.time()
        self.wait_started, self.wait_timeout = start, float(timeout or 0.0)
        if self.interval_fn is None:
            return super().wait(timeout)
        while True:
            self.wait_timeout = float(self.interval_fn())
            left = start + self.wait_timeout - time.time()
            if left <= 0:
                return self.is_set()
            if super().wait(min(left, 0.5)):
                return True


class _Ctl:
    """What ex.fetch_loop expects from its 'app': quit flag, a message, and an event to refresh now."""

    def __init__(self):
        self.quit = False
        self.msg = ""
        self.force = _Force()


def _r(x, n=0):
    return None if x is None else (round(float(x), n) if n else int(round(float(x))))


class Dash:
    def __init__(self, demo=False, gtfs=None, models=None, eta_table=None, using_otd=False,
                 use_ai=True, use_shapes=True, refresh=15, eta="history", headways=None,
                 monitor_every=60.0, monitor_dir=None, collect_dir=None):
        self.demo, self.using_otd, self.use_ai, self.use_shapes = demo, using_otd, use_ai, use_shapes
        self.gtfs = str(gtfs or ROOT / ex.GTFS_DIR)
        self.models = str(models or ROOT / ex.MODELS_DIR)
        self.eta_table = str(eta_table or ROOT / ex.ETA_TABLE)
        self.headways_path = str(headways or ROOT / "data" / "headways.csv.gz")      # made by dashboard/build_headways.py
        self.refresh, self.eta = refresh, eta
        self.static = self.fleet = self.source = None
        self.ctl = _Ctl()
        self.ctl.force.interval_fn = lambda: max(MIN_REFRESH_S, self.refresh)       # the refresh time can be changed while running (set_refresh)
        self.live_error = None         # why there is no live feed (no key ...), or None
        self.notes = []                # things the user should know (no table, no models ...)
        self.loaded_in_s = None
        self._thread = None
        self._planner = None
        self.monitor = None
        self.monitor_every, self.monitor_dir = float(monitor_every), monitor_dir
        self.collect_dir = collect_dir  # folder the collector page saves into (default: data/, or data_demo/ in demo mode)
        self.collector = None           # the (switched off) collector of the collector page, see dashboard/collect.py

    # ------------------------------------------------------------ start / stop
    def start(self, background=True):
        t0 = time.time()
        name = "otd" if self.using_otd else "tstack"
        label = ex.LABEL[name] + (" demo" if self.demo else "")
        if self.demo:
            self.static = ex.demo_static()
            hist = ex.HistTable.demo(self.static)
            self.fleet = ex.Fleet(self.static, name, label, "reported", hist, self.eta)
            self.source = ex.DemoSource(self.static, with_speed=not self.using_otd)
            self.notes.append("DEMO MODE: the buses and travel times are made up, only to try the screens.")
        else:
            self.static = ex.load_static(self.gtfs, use_shapes=self.use_shapes)
            hist = None
            if Path(self.eta_table).exists():
                hist = ex.HistTable.load(self.eta_table)
            else:
                self.notes.append(f"History ETA table not found ({self.eta_table}); ETAs use distance / speed. "
                                  "Make it with: uv run python eta/build_eta_table.py build")
            self.fleet = ex.Fleet(self.static, name, label, "reported", hist, self.eta)
            if self.use_ai:
                self.fleet.ai = ex.load_ai(self.models, self.gtfs)
                if self.fleet.ai is None:
                    self.notes.append("AI ETA is off (model files not found or could not be loaded); history ETA is used.")
            if not Path(self.headways_path).exists():
                self.notes.append("No bus-gap table (data/headways.csv.gz): the wait without a live bus is guessed as 15 min. "
                                  "Make it with: uv run python dashboard/build_headways.py")
            keys = {"otd": ex.OTD_API_KEY, "tstack": ex.TSTACK_API_KEY}
            other = "tstack" if self.using_otd else "otd"
            if ex.key_ok(keys[name]):
                self.source = ex.FeedManager(name, keys, self.fleet, ex.key_ok(keys[other]))
            else:
                self.live_error = (f"no {ex.LABEL[name]} key found; put it in .env "
                                   f"({'OTD_API_KEY' if self.using_otd else 'TSTACK_API_KEY'}). Live buses are off.")
        self.loaded_in_s = time.time() - t0
        try:                                             # the collector page: listens to the downloads of this dashboard, OFF until the switch is turned on
            from dashboard import collect
            collect.attach(self)
        except Exception as e:                           # it must never stop the dashboard
            self.collector = None
            self.notes.append(f"The collector page is not available: {type(e).__name__}: {e}")
        from dashboard.monitor import Monitor
        folder = self.monitor_dir
        if folder is None and self.demo:                 # demo numbers must never be mixed into the real files in data/live_monitor
            import tempfile
            folder = tempfile.mkdtemp(prefix="dash_live_monitor_demo_")
        self.monitor = Monitor(self, self.monitor_every, folder)
        if background:                                   # build the planner's network now, so the first trip is not slow
            threading.Thread(target=lambda: self.planner().net(), daemon=True).start()
        if self.source is None:
            return
        if background:
            self.monitor.start()
            self._thread = threading.Thread(target=ex.fetch_loop, args=(self.source, self.fleet, self.ctl, self.refresh), daemon=True)
            self._thread.start()
        else:                                           # used by the tests: one refresh, no thread
            rows, hts = self.source.fetch()
            self.fleet.update(rows, hts)
            self.fleet.ai_step()

    def set_refresh(self, seconds):
        """New time between two feed requests, for the dashboard and the collector together (they share the downloads). Returns the value used."""
        self.refresh = int(max(MIN_REFRESH_S, min(MAX_REFRESH_S, round(float(seconds)))))
        return self.refresh

    def stop(self):
        self.ctl.quit = True
        self.ctl.force.set()
        if self.monitor is not None:
            self.monitor.stop()
        if self.collector is not None:
            self.collector.stop()

    # ------------------------------------------------------------ live monitoring (dashboard/monitor.py)
    def monitor_live(self):
        """Slow routes, bunching, long gaps, halted buses and the numbers of now."""
        return self.monitor.live()

    def monitor_history(self, minutes=180):
        """The city pulse of the last minutes (one row per minute), for the charts."""
        return self.monitor.history(minutes)

    # ------------------------------------------------------------ stops
    def _sid(self, stop_id):
        sid = str(stop_id).strip()
        if sid not in self.static.stops:
            raise NotFound(f"unknown stop_id {sid}")
        return sid

    def _stop_info(self, sid):
        name, lat, lon = self.static.stops[sid]
        labels = sorted({self.static.label(p.route_id) for p, _ in self.static.stop_routes.get(sid, [])})
        return {"stop_id": sid, "name": name, "lat": lat, "lon": lon, "routes": len(labels), "route_labels": labels[:30]}

    def search_stops(self, q, limit=10):
        """Stops whose name (or id) contains every word of q. Shorter names first."""
        return [self._stop_info(s) for s in self.static.search_stops(q, limit)]

    def stops_near(self, lat, lon, n=8, max_m=1500):
        st = self.static
        kx = 111320.0 * np.cos(np.radians(lat))
        d = np.hypot((st.stop_lon - lon) * kx, (st.stop_lat - lat) * 110540.0)
        out = []
        for i in np.argsort(d)[: n * 3]:
            if d[i] > max_m or len(out) >= n:
                break
            sid = st.stop_ids[int(i)]
            if st.stop_routes.get(sid):                  # skip stops that no route uses
                out.append({**self._stop_info(sid), "distance_m": int(d[i])})
        return out

    def stops_in(self, south, west, north, east, limit=1500):
        """Stops inside a map window (only stops that at least one route uses), nearest to the centre first.
        The page asks for this only when zoomed in, so the map is not covered with stops."""
        st = self.static
        m = (st.stop_lat >= south) & (st.stop_lat <= north) & (st.stop_lon >= west) & (st.stop_lon <= east)
        idx = np.where(m)[0]
        idx = [int(i) for i in idx if st.stop_routes.get(st.stop_ids[int(i)])]
        total = len(idx)
        if total > limit:
            cl, co = (south + north) / 2, (west + east) / 2
            idx.sort(key=lambda i: (st.stop_lat[i] - cl) ** 2 + (st.stop_lon[i] - co) ** 2)
            idx = idx[:limit]
        return {"n_in_window": total, "truncated": total > limit,
                "stops": [{"stop_id": st.stop_ids[i], "name": st.stops[st.stop_ids[i]][0], "lat": round(float(st.stop_lat[i]), 6),
                           "lon": round(float(st.stop_lon[i]), 6), "routes": len(st.stop_routes.get(st.stop_ids[i], []))} for i in idx]}

    # ------------------------------------------------------------ the stop board
    def stop_board(self, stop_id, max_buses=8, route=None, pattern=None):
        """Buses coming to one stop, soonest first.
        route = a route_id or the short name (e.g. 534) to show only that route."""
        sid = self._sid(stop_id)
        fleet, st = self.fleet, self.static
        want = None if not route else str(route).strip().lower()
        out = []
        for r in fleet.stop_board(sid):
            b = r["bus"]
            age = fleet.age(b)
            if age > STALE_S or r["eta_s"] > MAX_ETA_S:
                continue
            if want and want not in (str(b.route_id).lower(), str(r["route"]).lower()):
                continue
            pat, away = self._pattern_and_stops_away(sid, b, r)
            if pattern and (pat is None or f"{pat.route_id}|{pat.direction}" != pattern):
                continue
            source, source_text = METHOD.get(r["src"], ("speed", "distance / speed (rough guess)"))
            out.append({
                "route": r["route"], "route_id": b.route_id, "description": f"towards {r['to']}", "headsign": r["to"],
                "vehicle": b.key, "vehicle_id": b.key,
                "eta_s": _r(r["eta_s"]), "eta_min": round(r["eta_s"] / 60, 1),
                "eta_source": source, "eta_source_text": source_text,     # "model" = the AI ETA (name kept from the hackathon API)
                "range_s": None if r["rng"] is None else [_r(r["rng"][0]), _r(r["rng"][1])],     # 10-90% range, AI only
                "history_eta_s": _r(r["alt"]) if source == "model" else None,                     # the other estimate, beside the AI one
                "stops_away": away, "remaining_m": _r(r["dist"]),
                "ping_age_s": _r(age), "standing": self._standing(b),
                "lat": b.lat, "lon": b.lon,
                "pattern": f"{pat.route_id}|{pat.direction}" if pat else None,
                "direction_certain": r["conf"] != "dir?",
            })
        out.sort(key=lambda x: x["eta_s"])
        return {"stop": self._stop_info(sid), "live": self.source is not None, "buses": out[:max_buses],
                "n_buses": len(out), "server_time": time.time()}

    @staticmethod
    def _standing(bus):
        """True when the bus moved less than 15 m during the last 2 minutes or more (in a jam, or parked)."""
        h = bus.hist
        if len(h) < 2:
            return False
        t1, la1, lo1 = h[-1]
        for t0, la0, lo0 in reversed(h):
            if t1 - t0 >= 120:
                return ex.hav(la0, lo0, la1, lo1) < 15
        return False

    def _pattern_and_stops_away(self, sid, bus, row):
        """Which pattern of the route this row is about, and how many stops away the bus is.
        stops_away: 0 = at the stop, 1 = this stop is the bus's next stop, 2 = one stop in between ..."""
        a = self.fleet.assignment(bus)
        if a is None:
            return None, None
        for pat, k in self.static.stop_routes.get(sid, []):
            if pat.route_id != bus.route_id or pat.headsign != row["to"]:
                continue
            for pp, prog, _ in a.alts:
                # Fleet.stop_board clips the distance at 0 (a bus up to 40 m past the stop), so clip here too.
                # The distance match also separates the two visits of a loop route.
                if pp is pat and abs(max(0.0, pat.cum[k] - prog) - row["dist"]) < 1.0:
                    if row["dist"] <= AT_STOP_M:
                        return pat, 0
                    between = int(np.searchsorted(pat.cum, pat.cum[k]) - np.searchsorted(pat.cum, prog))
                    return pat, max(between, 0) + 1
        return None, None

    # ------------------------------------------------------------ all buses, routes, one bus (the TUI map, "r" key and bus panel)
    def _bus(self, vehicle):
        b = self.fleet.buses.get(str(vehicle).strip())
        if b is None:
            raise NotFound(f"bus {vehicle} is not in the live feed (any more)")
        return b

    def _routes_matching(self, q):
        """route_ids whose short name (or id) fits q. Exact name first. Spaces are ignored: '764 up' finds 764UP."""
        qq = "".join(str(q).lower().split())
        if not qq:
            return []
        st = self.static
        hits = [rid for rid, sn in st.routes.items() if qq in "".join(str(sn).lower().split()) or qq in str(rid).lower()]
        hits.sort(key=lambda r: ("".join(str(st.routes[r]).lower().split()) != qq, len(str(st.routes[r])), str(st.routes[r])))
        return hits

    def search_routes(self, q, limit=10):
        """Routes for the search box: [{route_id, route, buses, directions:[{pattern, headsign, stops}]}]."""
        st, out = self.static, []
        for rid in self._routes_matching(q)[:limit]:
            pats = st.patterns.get(rid, [])
            out.append({"route_id": rid, "route": st.label(rid), "buses": len(self.fleet.by_route.get(rid, [])),
                        "directions": [{"pattern": f"{p.route_id}|{p.direction}", "headsign": p.headsign, "stops": len(p.stop_ids)} for p in pats]})
        return out

    def feed_check(self):
        """'Do the IDs of the feed match our static GTFS?' (the 'i' view of the terminal explorer).
        Counts from the latest snapshot: how many buses send a trip_id / route_id and how many of them are found in our GTFS,
        and for every feed field how often it is filled and how often it is zero."""
        f, st = self.fleet, self.static
        rows, buses = list(f.rows), list(f.buses.values())
        n = len(rows) or 1
        present, zero, num, example = {}, {}, {}, {}
        for r in rows:
            for k, v in r.items():
                present[k] = present.get(k, 0) + 1
                example.setdefault(k, v)
                x = ex.to_float(v)
                if x is not None:
                    num[k] = num.get(k, 0) + 1
                    zero[k] = zero.get(k, 0) + (x == 0)
        with_trip = [b for b in buses if b.row.get("trip.trip_id") not in (None, "")]
        trip_ok = sum(1 for b in with_trip if str(b.row["trip.trip_id"]) in st.trip_info)
        with_route = [b for b in buses if b.row.get("trip.route_id") not in (None, "")]
        route_ok = sum(1 for b in with_route if b.route_ok)
        resolved = sum(1 for b in buses if b.route_id)
        pct = lambda a, b: round(100.0 * a / b, 1) if b else None
        return {"live": self.source is not None, "source": f.source_label, "server_time": time.time(),
                "vehicles_in_snapshot": len(f.rows), "usable_buses": len(buses), "stale_buses": sum(1 for b in buses if f.age(b) > STALE_S),
                "stale_after_s": STALE_S,
                "trip_id": {"present": len(with_trip), "found": trip_ok, "found_pct": pct(trip_ok, len(with_trip))},
                "route_id": {"present": len(with_route), "found": route_ok, "found_pct": pct(route_ok, len(with_route))},
                "resolved": resolved, "unresolved": len(buses) - resolved, "resolved_pct": pct(resolved, len(buses)),
                "fields": [{"field": k, "present_pct": round(100.0 * present[k] / n, 1),
                            "zero_pct": pct(zero.get(k, 0), num.get(k, 0)) if num.get(k) else None,
                            "example": str(example[k])[:60]} for k in sorted(present)]}

    def unresolved_list(self):
        """Live buses whose route_id and trip_id are not in our static GTFS (the 'u' view of the terminal explorer)."""
        f = self.fleet
        rows = f.unresolved_buses()
        no_id = sum(1 for b in rows if b.row.get("trip.route_id") in (None, ""))
        counts = {}
        for b in rows:
            rid = b.row.get("trip.route_id")
            if rid not in (None, ""):
                counts[str(rid).strip()] = counts.get(str(rid).strip(), 0) + 1
        out = []
        for b in rows:
            real = None if f.source_name == "otd" else f._kmh(f.speed_real(b))
            calc = f._kmh(f.speed_calc(b))
            age = f.age(b)
            out.append({"vehicle": b.key, "raw_route_id": str(b.row.get("trip.route_id") or "").strip() or None,
                        "raw_trip_id": str(b.row.get("trip.trip_id") or "").strip() or None,
                        "start_time": str(b.row.get("trip.start_time") or "").strip() or None,
                        "schedule": str(b.row.get("trip.schedule_relationship") or "").strip() or None,
                        "lat": round(b.lat, 5), "lon": round(b.lon, 5), "matched": False,
                        "speed_reported_kmh": None if real is None else _r(real), "speed_calculated_kmh": None if calc is None else _r(calc),
                        "ping_age_s": _r(age), "stale": age > STALE_S, "route": None, "route_id": None})
        return {"live": self.source is not None, "n_unresolved": len(out), "unmatched_route_id": len(out) - no_id, "missing_route_id": no_id,
                "distinct_unmatched_route_ids": len(counts),
                "top_unmatched_route_ids": [{"route_id": k, "buses": v} for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:30]],
                "server_time": time.time(), "buses": out}

    def search_buses(self, q, limit=10):
        """Find buses by number plate: the whole plate or just its last digits. Spaces, dashes and capitals do not matter
        (the same as the 'v' key of the terminal explorer). Exact match first, then plates that end with it, then that contain it."""
        norm = lambda t: re.sub(r"[^A-Z0-9]", "", str(t).upper())
        qn = norm(q)
        if not qn:
            return []
        exact, ends, inside = [], [], []
        for b in list(self.fleet.buses.values()):
            kn = norm(b.key)
            (exact if kn == qn else ends if kn.endswith(qn) else inside if qn in kn else []).append(b)
        out = []
        for b in (exact + sorted(ends, key=lambda x: x.key) + sorted(inside, key=lambda x: x.key))[:limit]:
            age = self.fleet.age(b)
            out.append({"vehicle": b.key, "route": self.static.label(b.route_id) if b.route_id else None, "route_id": b.route_id,
                        "matched": bool(b.route_id), "lat": round(b.lat, 5), "lon": round(b.lon, 5),
                        "ping_age_s": _r(age), "stale": age > STALE_S})
        return out

    def all_buses(self, route=None):
        """Every bus in the feed, small rows for the map. route = route_id or short name: only that route.
        'matched' False = the bus could not be linked to a route of the static GTFS (an 'unresolved' bus)."""
        f, st = self.fleet, self.static
        want = None
        if route:
            want = set(self._routes_matching(route)) if str(route) not in st.routes else {str(route)}
            if not want:
                raise NotFound(f"no route like {route}")
        rows, unres = [], 0
        for b in list(f.buses.values()):
            if not b.route_id:
                unres += 1
            if want is not None and b.route_id not in want:
                continue
            age = f.age(b)
            brg = b.row.get("position.bearing")
            rows.append({"vehicle": b.key, "lat": round(b.lat, 5), "lon": round(b.lon, 5),
                         "route": st.label(b.route_id) if b.route_id else None, "route_id": b.route_id,
                         "matched": bool(b.route_id), "ping_age_s": _r(age), "stale": age > STALE_S,
                         "bearing": None if brg in (None, "") else _r(ex.to_float(brg))})
        return {"live": self.source is not None, "n_buses": len(f.buses), "n_unresolved": unres, "n_shown": len(rows),
                "route": None if want is None else sorted(st.label(r) for r in want), "server_time": time.time(), "buses": rows}

    def _next_stops(self, b, a, n=5):
        """The next stops of a bus with their ETA, like the 'next stops' line of the TUI bus panel.
        source: 'model' = AI ETA with a 10-90% range, 'history' = typical past times, 'speed' = distance / speed (rough)."""
        f = self.fleet
        pat = a.pat
        k = min(int(np.searchsorted(pat.cum, a.prog - 1)), len(pat.names) - 1)
        v, _ = f.speed(b)
        out = []
        for kk in range(k, min(k + n, len(pat.names))):
            sid = pat.stop_ids[kk]
            ai = f.ai_get(b, sid) if f.ai is not None else None
            hh = f.eta_hist(pat, a.prog, kk, f.age(b)) if f.eta_mode == "history" else None
            rng, share = None, None
            if ai is not None:
                eta, src, rng = ai[0], "model", [_r(ai[1]), _r(ai[2])]
            elif hh is not None:
                eta, src, share = hh[0], ("history" if hh[1] >= 0.5 else "history_partial"), round(float(hh[1]), 2)
            else:
                d = max(0.0, pat.cum[kk] - a.prog)
                eta, src = max(0.0, d / v + ex.DWELL_S * max(0, kk - k) - f.age(b)), "speed"
            out.append({"stop_id": sid, "name": pat.names[kk], "lat": round(float(pat.lat[kk]), 6), "lon": round(float(pat.lon[kk]), 6),
                        "eta_s": _r(eta), "eta_min": round(eta / 60, 1), "eta_source": src, "range_s": rng, "data_share": share})
        return out

    def bus_detail(self, vehicle):
        """Everything the TUI shows for the selected bus (panel + 'all fields')."""
        f, st = self.fleet, self.static
        b = self._bus(vehicle)
        a = f.assignment(b)
        calc, real = f._kmh(f.speed_calc(b)), (None if f.source_name == "otd" else f._kmh(f.speed_real(b)))
        brg = b.row.get("position.bearing")
        out = {"vehicle": b.key, "lat": b.lat, "lon": b.lon, "ping_age_s": _r(f.age(b)), "standing": self._standing(b),
               "bearing": None if brg in (None, "") else _r(ex.to_float(brg)),
               "route": st.label(b.route_id) if b.route_id else None, "route_id": b.route_id, "matched": bool(a),
               "speed_calculated_kmh": None if calc is None else _r(calc), "speed_reported_kmh": None if real is None else _r(real),
               "speed_note": "calculated from the last positions; the speed the feed reports is shown only for information and is not used",
               "trip_id": b.row.get("trip.trip_id"), "feed_route_id": b.row.get("trip.route_id"),
               "server_time": time.time(),
               "fields": {str(k): ("" if v is None else str(v)) for k, v in b.row.items()}}
        if not a:
            out.update({"headsign": None, "description": None, "pattern": None, "progress_pct": None, "from_line_m": None,
                        "direction_by": None, "off_route": False, "next_stops": [], "eta_note": None,
                        "why_unmatched": "not matched to a static route/trip (route_id or trip_id missing or not in the GTFS)"})
            return out
        nxt = self._next_stops(b, a)
        src = nxt[0]["eta_source"] if nxt else None
        share = min([x["data_share"] for x in nxt if x["data_share"] is not None] or [None]) if nxt else None
        note = {"model": "ETA by the AI model (range = 10-90%)",
                "history": f"ETA from history ({100 * (share or 0):.0f}% of the next sections have data)",
                "history_partial": f"ETA from history ({100 * (share or 0):.0f}% of the next sections have data)"}.get(src)
        out.update({"headsign": a.pat.headsign, "description": f"towards {a.pat.headsign}", "pattern": f"{a.pat.route_id}|{a.pat.direction}",
                    "progress_pct": _r(100 * a.prog / max(a.pat.total, 1)), "from_line_m": _r(a.perp),
                    "direction_by": a.conf, "direction_certain": a.conf != "guess", "off_route": bool(a.perp > ex.OFF_ROUTE_M),
                    "next_stops": nxt, "eta_note": note or "ETA from distance / speed (rough guess)"})
        return out

    def route_detail(self, route_id):
        """One route (both directions): its lines, its stops and every live bus on it (the TUI 'r' view)."""
        st, f = self.static, self.fleet
        rid = str(route_id).strip()
        if rid not in st.routes:
            hit = self._routes_matching(rid)
            if not hit:
                raise NotFound(f"unknown route {route_id}")
            rid = hit[0]
        dirs = []
        for p in st.patterns.get(rid, []):
            pid = f"{p.route_id}|{p.direction}"
            try:
                dirs.append({k: v for k, v in self.route_pattern(pid).items() if k != "route"} | {"direction": p.direction, "n_stops": len(p.stop_ids)})
            except NotFound:
                continue
        buses = []
        for b in list(f.by_route.get(rid, [])):
            a = f.assignment(b)
            row = {"vehicle": b.key, "lat": round(b.lat, 5), "lon": round(b.lon, 5), "ping_age_s": _r(f.age(b)), "stale": f.age(b) > STALE_S,
                   "standing": self._standing(b), "pattern": None, "headsign": None, "progress_pct": None, "next_stop": None,
                   "next_eta_min": None, "next_eta_source": None, "direction_certain": None, "off_route": False}
            if a:
                nx = self._next_stops(b, a, n=1)
                row.update({"pattern": f"{a.pat.route_id}|{a.pat.direction}", "headsign": a.pat.headsign,
                            "progress_pct": _r(100 * a.prog / max(a.pat.total, 1)), "direction_certain": a.conf != "guess",
                            "off_route": bool(a.perp > ex.OFF_ROUTE_M)})
                if nx:
                    row.update({"next_stop": nx[0]["name"], "next_eta_min": nx[0]["eta_min"], "next_eta_source": nx[0]["eta_source"]})
            buses.append(row)
        buses.sort(key=lambda r: (str(r["pattern"]), r["progress_pct"] if r["progress_pct"] is not None else -1))
        return {"route_id": rid, "route": st.label(rid), "live": self.source is not None, "directions": dirs,
                "buses": buses, "n_buses": len(buses), "server_time": time.time()}

    # ------------------------------------------------------------ route line for the map
    def route_pattern(self, pattern_id, max_points=500):
        try:
            rid, direction = str(pattern_id).rsplit("|", 1)
        except ValueError:
            raise NotFound("pattern must look like <route_id>|<direction>")
        for p in self.static.patterns.get(rid, []):
            if p.direction == direction:
                step = max(1, len(p.llat) // max_points)
                idx = list(range(0, len(p.llat), step))
                if idx[-1] != len(p.llat) - 1:
                    idx.append(len(p.llat) - 1)
                return {"pattern": pattern_id, "route": self.static.label(rid), "route_id": rid, "headsign": p.headsign,
                        "geometry": p.geometry,       # "shape" = real road line, "stops" = straight lines between stops
                        "line": [[round(float(p.llat[i]), 6), round(float(p.llon[i]), 6)] for i in idx],
                        "stops": [{"stop_id": s, "name": n, "lat": round(float(la), 6), "lon": round(float(lo), 6)}
                                  for s, n, la, lo in zip(p.stop_ids, p.names, p.lat, p.lon)]}
        raise NotFound(f"unknown pattern {pattern_id}")

    # ------------------------------------------------------------ traffic number
    def traffic_factor(self):
        """(factor, events, reason). The same idea as the 'traffic x1.534' of the hackathon project.
        factor = mean of (observed / normal stop-to-stop time) of all buses in the last 10 minutes, from eta/live_eta.py.
        1.0 = normal, above 1 = slower than usual. None (with a reason) until 100 events are in, or when the AI engine is off."""
        f = self.fleet
        if f.ai is None:
            return None, 0, "the traffic number needs the AI engine (models/ folder)"
        try:
            st = f.ai.status(time.time())
        except Exception as e:
            return None, 0, f"traffic number not available ({type(e).__name__})"
        n, r = int(st.get("events_10min") or 0), st.get("city_ratio_10min")
        if n < f.ai_warm_min or r is None or r != r:
            return None, n, f"live data is still warming up ({n}/{f.ai_warm_min} events)"
        return float(r), n, None

    # ------------------------------------------------------------ places and planning
    def parse_place(self, text, name="place"):
        """'lat,lon' or 'stop:<stop_id>' -> (lat, lon)."""
        t = str(text).strip()
        if t.lower().startswith("stop:"):
            sid = t[5:].strip()
            if sid not in self.static.stops:
                raise NotFound(f"{name}: unknown stop_id {sid}")
            return self.static.stops[sid][1], self.static.stops[sid][2]
        try:
            lat, lon = (float(x) for x in t.split(","))
        except Exception:
            raise BadRequest(f"{name} must be 'lat,lon' (e.g. 28.61,77.21) or 'stop:<stop_id>'")
        if not (26.5 <= lat <= 31.2 and 75.5 <= lon <= 78.6):
            raise BadRequest(f"{name} is outside the area covered (Delhi and the region around it)")
        return lat, lon

    def planner(self):
        if self._planner is None:
            from dashboard.planner import Planner
            self._planner = Planner(self)
        return self._planner

    def plan(self, origin, dest, depart="now", max_transfers=2, max_options=3, use_live=True):
        if depart != "now":
            try:
                hh, mm = depart.split(":")[:2]
                assert 0 <= int(hh) < 24 and 0 <= int(mm) < 60
            except Exception:
                raise BadRequest("depart must be HH:MM (24-hour, IST) or 'now'")
        return self.planner().plan(origin, dest, depart, max_transfers=max_transfers, max_options=max_options, use_live=use_live)

    # ------------------------------------------------------------ status
    def status(self):
        """Same shape as the hackathon /live/status (enabled, feed, model), so the page pill works the same."""
        f = self.fleet
        now = time.time()
        unres = f.unresolved_buses()
        by = Counter(str(b.row.get("trip.route_id") or "(none)") for b in unres)
        ai_state = (f.ai_state or "starting") if f.ai is not None else "off"
        tf, tf_n, tf_why = self.traffic_factor()
        events = None
        if f.ai is not None:
            try:
                events = f.ai.status(now).get("events_10min")
            except Exception:
                pass
        return {
            "enabled": self.source is not None, "demo": self.demo, "reason": self.live_error,
            "feed": {"source": f.source_label, "fallback": self._on_fallback(),
                     "age_s": None if f.last_ok is None else round(now - f.last_ok, 1),
                     "refresh_s": max(10, self.refresh), "next_in_s": round(self._next_in(now), 1),
                     "note": getattr(self.source, "note", "") or "",
                     "buses_in_feed": len(f.rows), "snapshots": f.snap, "last_error": f.last_err},
            "model": {"buses_live": len(f.buses), "buses_tracked": len(f.buses) - len(unres),
                      "unresolved_buses": len(unres), "unresolved_routes": len(by),
                      "unresolved_top_routes": [{"route_id": r, "buses": n} for r, n in by.most_common(5)],
                      "warm": ai_state == "on",
                      "network_factor": None if tf is None else round(tf, 3), "traffic_events": tf_n, "traffic_note": tf_why,
                      "eta_model": {"loaded": f.ai is not None, "state": ai_state, "error": f.ai_err,
                                    "events_10min": events, "warm_after_events": f.ai_warm_min}},
            "recording": bool(self.collector and self.collector.recording), "collector": self.collector is not None,
            "eta_default": f.eta_mode, "notes": self.notes}

    def _on_fallback(self):
        """True when the buses come from the fallback feed (OTD while Transport Stack has problems)."""
        primary = getattr(self.source, "primary", None)
        return primary is not None and self.fleet.source_name != primary

    def _next_in(self, now):
        """Seconds until the next feed request (0 = the request is running now)."""
        fw = self.ctl.force
        if self.source is None or fw.wait_started is None:
            return 0.0
        return max(0.0, fw.wait_started + fw.wait_timeout - now)

    def health(self):
        st = self.static
        hist = self.fleet.hist
        days = [] if hist is None else hist.info.get("days", [])
        return {"status": "ok", "demo": self.demo,
                "network": f"{len(st.stops):,} stops, {len(st.routes):,} routes ({st.n_shape:,} of {st.n_patterns:,} route patterns with road shapes)",
                "eta_days": days, "stops": len(st.stops), "routes": len(st.routes),
                "history_table": None if hist is None else {"pairs": len(hist.seg), "routes": len(hist.routes)},
                "planner": {"network_built": self._planner is not None and self._planner._net is not None,
                            "bus_gap_table": bool(self._planner and self._planner.headways.tph) or None if self._planner else None},
                "loaded_in_s": _r(self.loaded_in_s, 1)}
