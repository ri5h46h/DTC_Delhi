"""
planner.py - journey search: walk, bus, (transfer), walk. Built on OUR parts, with the method of the hackathon project.

Method (RAPTOR-style rounds): round k finds the earliest arrival at every stop with at most k bus rides.
  * Network       the route patterns of the explorer (Static / Pattern: road shapes, stops), walking links between stops
                  closer than 400 m, and walking from / to the two places (stops within 1 km).
  * Ride time     the history table (typical stop-to-stop times, build_eta_table.py) added up along the route
                  (Fleet.hist_cum, the same numbers as the history ETA of the stop board), times a traffic number:
                    - trips starting now: the live traffic number (mean observed / normal stop-to-stop time of all buses in the
                      last 10 minutes, eta/live_eta.py) when it is warm;
                    - otherwise the time-of-day factor of the AI tables (train_eta_v2.py: factor per hour, weekday / weekend).
  * Waiting       trips starting now: time until the next LIVE bus of that route direction reaches the stop (history ETA x traffic);
                  the AI ETA of that bus is used for the bus that is shown. No live bus: half the usual gap between buses
                  (dashboard/build_headways.py, from our own collected runs), or 15 minutes when there is no data.
  * Options       up to 3, each with more buses must save at least 1 minute. Confidence = share of the ride time that comes
                  from real stop-to-stop data (not from a speed fallback).
  * Quiet hour    the same trip with the ride times of the quietest hour (same walking and waiting): shows what traffic costs.

Not claimed anywhere: lateness against the timetable (trip ids do not link reliably to it).
"""
import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dashboard import core
from dashboard.core import ex

try:
    from scipy.spatial import cKDTree
except Exception:          # scipy is in pyproject.toml; this only keeps the planner usable without it
    cKDTree = None

WALK_SPEED = 1.25          # m/s, about 4.5 km/h
WALK_DETOUR = 1.3          # straight line -> real walking distance
FOOT_RADIUS_M = 400        # walking links between stops closer than this
LAT0 = 28.6
INF = 1e18
IST_OFFSET = 19800
MIN_GAIN_S = 60            # an option with more buses must save at least this much
BOARD_MARGIN_S = 15        # a rider must be at the stop this long before the bus
PAST_STOP_M = 40
DEFAULT_WAIT_S = 900.0     # no data at all about the route: 15 minutes
MAX_WAIT_S = 1500.0
KNOWN_DIRECTION = ("trip", "bearing", "history", "nearest", "only")   # direction of a live bus is known well enough for waits


def _fmt_clock(sec):
    sec = int(sec) % 86400
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}"


# ---------------------------------------------------------------------------- how often buses run
class Headways:
    """Trips per hour of every route_id (dashboard/build_headways.py). wait = half the usual gap, like the hackathon project."""

    def __init__(self, path=None, demo_wait_s=None):
        self.tph, self.covered, self.days = {}, {"weekday": set(), "weekend": set()}, 0
        self.demo_wait_s = demo_wait_s
        p = Path(path) if path else None
        if p and p.exists():
            df = pd.read_csv(p, dtype={"route_id": str})
            self.tph = {(r, d, int(h)): float(x) for r, d, h, x in zip(df["route_id"], df["daytype"], df["hour"], df["trips_per_hour"])}
            try:
                info = json.loads(p.with_name("headways_info.json").read_text())
                self.covered = {k: set(v) for k, v in info.get("covered_hours", {}).items()}
                self.days = info.get("files", 0)
            except Exception:
                pass

    @property
    def loaded(self):
        return bool(self.tph) or self.demo_wait_s is not None

    def _trips(self, route_id, daytype, hour):
        v = self.tph.get((route_id, daytype, hour % 24))
        if v is None and hour % 24 in self.covered.get(daytype, ()):
            return 0.0                                              # a collected hour without any trip of this route
        return v

    def gap_s(self, route_id, hour, weekend):
        """Usual gap in seconds between two buses of this route_id (a route_id is one direction in this feed), or None when
        unknown (no table, or the route did not run in that hour). Used by the live monitor (bunching, long gaps)."""
        if self.demo_wait_s is not None:
            return 2.0 * self.demo_wait_s
        if not self.tph:
            return None
        dt = "weekend" if weekend else "weekday"
        num = den = 0.0
        for h, w in ((hour - 1, 1.0), (hour, 2.0), (hour + 1, 1.0)):
            v = self._trips(route_id, dt, h)
            if v is not None:
                num, den = num + w * v, den + w
        if den == 0:
            return None
        x = num / den
        return None if x < 0.5 else 3600.0 / x

    def wait_s(self, route_id, hour, weekend):
        """Expected wait in seconds, or None when the route did not run in that (collected) hour. Without any table: DEFAULT_WAIT_S."""
        if self.demo_wait_s is not None:
            return self.demo_wait_s
        if not self.tph:
            return DEFAULT_WAIT_S
        dt = "weekend" if weekend else "weekday"
        num = den = 0.0
        for h, w in ((hour - 1, 1.0), (hour, 2.0), (hour + 1, 1.0)):         # smooth over the neighbouring hours
            v = self._trips(route_id, dt, h)
            if v is not None:
                num, den = num + w * v, den + w
        if den == 0:
            return DEFAULT_WAIT_S if (hour % 24) not in self.covered.get(dt, ()) else None
        x = num / den
        return None if x < 0.5 else min(MAX_WAIT_S, 1800.0 / x)


# ---------------------------------------------------------------------------- the network
class Network:
    """Arrays for the search, made once from the explorer's Static and the fleet's history table."""

    def __init__(self, dash):
        st, fleet = dash.static, dash.fleet
        self.stop_ids = list(st.stop_ids)
        self.sidx = {s: i for i, s in enumerate(self.stop_ids)}
        self.names = [st.stops[s][0] for s in self.stop_ids]
        self.x = (st.stop_lon - 77.2) * 111320.0 * np.cos(np.radians(LAT0))
        self.y = (st.stop_lat - LAT0) * 110540.0
        self.pats, self.pat_index, self.pat_stops = [], {}, []
        self.cum_t, self.edge, self.real = [], [], []
        self.stop_routes = [[] for _ in self.stop_ids]
        for rid, plist in st.patterns.items():
            for p in plist:
                pi = len(self.pats)
                self.pats.append(p)
                self.pat_index[id(p)] = pi
                idx = np.array([self.sidx[s] for s in p.stop_ids], dtype=int)
                self.pat_stops.append(idx)
                for k, si in enumerate(idx):
                    self.stop_routes[int(si)].append((pi, k))
                if fleet.hist is not None:
                    C, real = fleet.hist_cum(p)                       # same numbers as the history ETA of the stop board
                    C = np.asarray(C, float)
                else:                                                 # no table: distance / typical speed + a pause per stop
                    seg = np.asarray(p.seglen, float) / ex.ASSUMED_SPEED + ex.DWELL_S
                    C, real = np.concatenate([[0.0], np.cumsum(seg)]), np.zeros(len(seg), bool)
                self.cum_t.append(C)
                self.edge.append(np.diff(C))
                self.real.append(np.asarray(real, bool))
        self.has_route = np.array([bool(r) for r in self.stop_routes])
        self._build_foot()

    def _build_foot(self):
        self.foot = [[] for _ in self.stop_ids]
        ids = np.flatnonzero(self.has_route)
        if len(ids) < 2:
            return
        pts = np.column_stack([self.x[ids], self.y[ids]])
        if cKDTree is not None:
            pairs = cKDTree(pts).query_pairs(FOOT_RADIUS_M, output_type="ndarray")
        else:                                                         # slower, same result
            pairs = []
            for a in range(len(ids)):
                d = np.hypot(pts[a + 1:, 0] - pts[a, 0], pts[a + 1:, 1] - pts[a, 1])
                pairs += [(a, a + 1 + int(j)) for j in np.flatnonzero(d <= FOOT_RADIUS_M)]
        for a, b in pairs:
            i, j = int(ids[a]), int(ids[b])
            sec = float(np.hypot(self.x[i] - self.x[j], self.y[i] - self.y[j]) * WALK_DETOUR / WALK_SPEED)
            self.foot[i].append((j, sec))
            self.foot[j].append((i, sec))

    def dist_to(self, lat, lon):
        x = (lon - 77.2) * 111320.0 * np.cos(np.radians(LAT0))
        y = (lat - LAT0) * 110540.0
        d = np.hypot(self.x - x, self.y - y)
        return np.where(self.has_route, d, INF)                       # stops that no route uses cannot be boarded

    def walk_seconds(self, a, b):
        return float(np.hypot(self.x[a] - self.x[b], self.y[a] - self.y[b]) * WALK_DETOUR / WALK_SPEED)

    def route_path(self, pi, k0, k1, max_points=300):
        """[[lat, lon], ...] along the road from stop position k0 to k1 of pattern pi."""
        p = self.pats[pi]
        p0, p1 = float(p.cum[k0]), float(p.cum[k1])
        if len(p.lcum) < 2 or p1 <= p0:
            return [[round(float(p.lat[k]), 5), round(float(p.lon[k]), 5)] for k in range(k0, k1 + 1)]
        lc = p.lcum
        lo, hi = int(np.searchsorted(lc, p0, "right")), int(np.searchsorted(lc, p1, "left"))
        pts = [(np.interp(p0, lc, p.llat), np.interp(p0, lc, p.llon))]
        pts += [(p.llat[i], p.llon[i]) for i in range(lo, hi)]
        pts.append((np.interp(p1, lc, p.llat), np.interp(p1, lc, p.llon)))
        step = max(1, len(pts) // max_points)
        if step > 1:
            pts = pts[::step] + [pts[-1]]
        return [[round(float(a), 5), round(float(b), 5)] for a, b in pts]


# ---------------------------------------------------------------------------- live buses -> waiting times
class WaitModel:
    """Time until the next live bus of a route direction reaches a stop: history ETA x traffic number, minus the age of its last ping.
    A live wait is capped at 3 x the usual wait, because buses that have not left the terminal yet are not in the feed."""

    def __init__(self, net, fleet, factor, usual):
        self.net, self.factor, self.usual = net, factor, usual
        raw = {}
        for rid, buses in list(fleet.by_route.items()):
            for b in buses:
                age = fleet.age(b)
                if age > core.STALE_S:
                    continue
                a = fleet.assignment(b)
                if not a or a.conf not in KNOWN_DIRECTION or a.perp > ex.OFF_ROUTE_M:
                    continue                                          # direction unknown or off route: do not promise this bus
                pi = net.pat_index.get(id(a.pat))
                if pi is None:
                    continue
                d = raw.setdefault(pi, ([], [], []))
                d[0].append(a.prog); d[1].append(age); d[2].append(b.key)
        self.routes = {}
        for pi, (prog, age, names) in raw.items():
            p, C = net.pats[pi], net.cum_t[pi]
            prog = np.asarray(prog)
            self.routes[pi] = {"prog": prog, "age": np.asarray(age), "names": names,
                               "t0": np.interp(np.minimum(prog, p.cum[-1]), p.cum, C)}

    def has_route(self, pi):
        return pi in self.routes

    def wait_info(self, pi, pos, arrive_s):
        """(seconds, vehicle id or None, 'live' | 'usual' | None)"""
        base = self.usual[pi]
        d = self.routes.get(pi)
        if d is not None:
            p = self.net.pats[pi]
            ok = d["prog"] <= p.cum[pos] + PAST_STOP_M
            eta = (self.net.cum_t[pi][pos] - d["t0"]) * self.factor - d["age"]
            good = ok & (eta >= arrive_s + BOARD_MARGIN_S)
            if good.any():
                i = int(np.argmin(np.where(good, eta, np.inf)))
                w = float(eta[i] - arrive_s)
                if base is None or w <= 3 * base:
                    return w, d["names"][i], "live"
        if base is not None:
            return base, None, "usual"
        return None, None, None


# ---------------------------------------------------------------------------- the search
def _nearby(net, lat, lon, max_m=1000.0, k=10, min_k=3):
    """Stops a person can walk to. {stop_index: walking seconds}"""
    d = net.dist_to(lat, lon)
    order = np.argsort(d)[:k]
    sel = [int(i) for i in order if d[i] <= max_m]
    if not sel:                                                       # nothing close: take the nearest few so the rider still gets an answer
        sel = [int(i) for i in order[:min_k] if d[i] < INF]
    return {i: float(d[i] * WALK_DETOUR / WALK_SPEED) for i in sel}


def _raptor(net, ride, avail, waitfn, access, egress, max_rounds):
    n = len(net.stop_ids)
    tau = [np.full(n, INF)]
    for s, t in access.items():
        tau[0][s] = t
    parent = [{}]
    marked = set(access)
    options, best_total = [], INF
    for k in range(1, max_rounds + 1):
        prev = tau[k - 1]
        new = prev.copy()
        par, q, improved = {}, {}, set()
        for s in marked:
            for r, pos in net.stop_routes[s]:
                if avail[r] and (r not in q or pos < q[r]):
                    q[r] = pos
        for r, p0 in q.items():
            stops, times = net.pat_stops[r], ride[r]
            cur, bpos = INF, -1
            for i in range(p0, len(stops)):
                s = int(stops[i])
                if cur < INF:
                    cur += times[i - 1]
                    if cur < new[s]:
                        new[s] = cur
                        par[s] = ("ride", r, bpos, i)
                        improved.add(s)
                if prev[s] >= INF:
                    continue
                a = prev[s] + waitfn(r, i, prev[s])
                if a < cur:
                    cur, bpos = a, i
        walked = set()
        for s in list(improved):
            ts = new[s]
            for t, wsec in net.foot[s]:
                if ts + wsec < new[t]:
                    new[t] = ts + wsec
                    par[t] = ("walk", s)
                    walked.add(t)
        marked = improved | walked
        tau.append(new)
        parent.append(par)
        if not marked:
            break
        tot, s_end = INF, -1
        for s, e in egress.items():
            if new[s] + e < tot:
                tot, s_end = new[s] + e, s
        if s_end >= 0 and tot < best_total - MIN_GAIN_S:
            options.append((k, s_end, tot))
            best_total = tot
    return options, parent


def _legs(net, parent, k, s_end):
    """Walk the parent pointers back to the start. Legs in travel order."""
    legs, s, kk, guard = [], s_end, k, 0
    while kk > 0 and guard < 1000:
        guard += 1
        p = parent[kk].get(s)
        if p is None:
            kk -= 1
            continue
        if p[0] == "walk":
            legs.append(("walk", p[1], s))
            s = p[1]
        else:
            _, r, bp, ap = p
            legs.append(("ride", r, bp, ap))
            s = int(net.pat_stops[r][bp])
            kk -= 1
    legs.append(("access", s))
    legs.reverse()
    return legs


def _tidy_walks(desc):
    """Join walking legs that follow each other, drop zero-minute walks, relabel."""
    out = []
    for d in desc:
        if d["type"] == "walk" and out and out[-1]["type"] == "walk":
            p = out[-1]
            p["minutes"] = round(p["minutes"] + d["minutes"], 1)
            if "to" in d:
                p["to"] = d["to"]
            p["path"] = p["path"] + d["path"][1:] if d["path"] and p["path"] and d["path"][0] == p["path"][-1] else p["path"] + d["path"]
        else:
            out.append(dict(d))
    out = [d for d in out if not (d["type"] == "walk" and d["minutes"] < 0.1)]
    for i, d in enumerate(out):
        if d["type"] == "walk":
            d["what"] = "walk to first stop" if i == 0 else "walk to destination" if i == len(out) - 1 else "walk to transfer stop"
    return out


class Planner:
    def __init__(self, dash):
        self.dash = dash
        self._net = None
        self._lock = threading.Lock()
        self.headways = Headways(dash.headways_path, demo_wait_s=600.0 if dash.demo else None)
        self._wm_cache = (None, None)

    def net(self):
        with self._lock:
            if self._net is None:
                t0 = time.time()
                self._net = Network(self.dash)
                self.build_s = time.time() - t0
            return self._net

    # ------------------------------------------------------------------ factors
    def _tod(self, weekend):
        """{hour: time-of-day factor} from the AI tables (train_eta_v2), or {}."""
        ai = self.dash.fleet.ai
        raw = getattr(getattr(ai, "L", None), "tod", None) or {}
        return {int(h): float(v) for (w, h), v in raw.items() if int(w) == int(weekend) and v == v and v > 0}

    # ------------------------------------------------------------------ planning
    def plan(self, origin, dest, depart="now", max_transfers=2, max_options=3, walk_radius_m=1000.0, use_live=True):
        net, dash = self.net(), self.dash
        fleet = dash.fleet
        is_now = depart == "now"
        ist = time.time() + IST_OFFSET
        if is_now:
            sec = ist % 86400
        else:
            hh, mm = depart.split(":")[:2]
            sec = int(hh) * 3600 + int(mm) * 60
        hour = int(sec // 3600) % 24
        weekend = time.gmtime(ist).tm_wday >= 5                       # today's day type (also for a later time today)
        daytype = "weekend" if weekend else "weekday"
        tod = self._tod(weekend)
        f_tod = tod.get(hour)

        live = {"applied": False}
        factor = f_tod if f_tod else 1.0
        if use_live and is_now:
            rc, n, why = dash.traffic_factor()
            if rc is not None:
                live = {"applied": True, "network_factor": round(rc, 3), "events": n}
                factor = rc
            else:
                live = {"applied": False, "reason": why if dash.source is not None else "live feed is not running"}
        elif use_live:
            live = {"applied": False, "reason": "live data is used only for 'now' trips"}
        if f_tod:
            live["time_of_day_factor"] = round(f_tod, 3)
        ride = [e * factor for e in net.edge]

        waits = [self.headways.wait_s(p.route_id, hour, weekend) for p in net.pats]
        usual = waits
        avail = [w is not None for w in waits]
        wm = None
        if is_now and use_live and dash.source is not None:
            key = (fleet.snap, round(factor, 3))
            if self._wm_cache[0] != key:
                self._wm_cache = (key, WaitModel(net, fleet, factor, usual))
            wm = self._wm_cache[1]
            avail = [a or wm.has_route(r) for r, a in enumerate(avail)]

        def waitfn(r, i, arrive):
            if wm is not None:
                w = wm.wait_info(r, i, arrive)[0]
                if w is not None:
                    return w
            return waits[r] if waits[r] is not None else DEFAULT_WAIT_S

        access = _nearby(net, origin[0], origin[1], walk_radius_m)
        egress = _nearby(net, dest[0], dest[1], walk_radius_m)
        options, parent = _raptor(net, ride, avail, waitfn, access, egress, max_transfers + 1)

        out = []
        for k, s_end, total in options[:max_options]:
            legs = _legs(net, parent, k, s_end)
            opt = self._describe(legs, access, egress, s_end, ride, waits, sec, origin, dest, wm, factor, tod, weekend)
            out.append(opt)
        out.sort(key=lambda o: o["total_min"])
        return {"depart": _fmt_clock(sec), "bucket": f"{hour:02d}h {daytype}", "live": live,
                "origin_stops_nearby": len(access), "dest_stops_nearby": len(egress), "options": out}

    # ------------------------------------------------------------------ one option -> JSON
    def _wait(self, r, bp, arrive_s, waits, wm):
        """(seconds, vehicle, 'live' | 'usual', 'model' | 'history' | None). The AI ETA of the next bus is used when it has one."""
        base = waits[r]
        if wm is not None:
            w, veh, src = wm.wait_info(r, bp, arrive_s)
            if src == "live":
                pat = self.net().pats[r]
                sid = pat.stop_ids[bp]
                try:
                    rows = self.dash.stop_board(sid, max_buses=15, pattern=f"{pat.route_id}|{pat.direction}")["buses"]
                except Exception:
                    rows = []
                for c in rows:
                    if c["eta_s"] >= arrive_s + BOARD_MARGIN_S:
                        w2 = c["eta_s"] - arrive_s
                        if base is None or w2 <= 3 * base:
                            return float(w2), c["vehicle"], "live", c["eta_source"]
                        break
                return float(w), veh, "live", "history"
            if w is not None:
                return float(w), None, "usual", None
        return float(base if base is not None else DEFAULT_WAIT_S), None, "usual", None

    def _describe(self, legs, access, egress, s_end, ride, waits, start_sec, origin, dest, wm, factor, tod, weekend):
        net, st = self.net(), self.dash.static

        def pt(i):
            return [round(float(st.stop_lat[i]), 5), round(float(st.stop_lon[i]), 5)]

        t = 0.0
        first = legs[0][1]
        t += access[first]
        desc = [{"type": "walk", "to": net.names[first], "minutes": round(access[first] / 60, 1), "what": "walk to first stop",
                 "path": [[float(origin[0]), float(origin[1])], pt(first)]}]
        n_real = n_all = 0
        rd_used = raw_used = 0.0
        for leg in legs[1:]:
            if leg[0] == "walk":
                sec = net.walk_seconds(leg[1], leg[2])
                t += sec
                desc.append({"type": "walk", "from": net.names[leg[1]], "to": net.names[leg[2]], "minutes": round(sec / 60, 1),
                             "what": "walk to transfer stop", "path": [pt(leg[1]), pt(leg[2])]})
                continue
            _, r, bp, ap = leg
            w, veh, wsrc, esrc = self._wait(r, bp, t, waits, wm)
            rd = float(ride[r][bp:ap].sum())
            rd_used += rd
            raw_used += float(net.edge[r][bp:ap].sum())
            t += w + rd
            n_real += int(net.real[r][bp:ap].sum())
            n_all += ap - bp
            p = net.pats[r]
            b0, b1 = int(net.pat_stops[r][bp]), int(net.pat_stops[r][ap])
            d = {"type": "bus", "route": st.label(p.route_id), "route_id": p.route_id, "pattern": f"{p.route_id}|{p.direction}",
                 "description": f"towards {p.headsign}", "from": net.names[b0], "from_stop_id": net.stop_ids[b0],
                 "to": net.names[b1], "to_stop_id": net.stop_ids[b1], "stops": int(ap - bp), "wait_min": round(w / 60, 1),
                 "wait_source": wsrc, "next_vehicle": veh, "eta_source": esrc, "ride_min": round(rd / 60, 1),
                 "path": net.route_path(r, bp, ap)}
            if wm is not None:                                        # live buses coming to the boarding stop, as on the Stop board
                try:
                    d["live_buses"] = self.dash.stop_board(net.stop_ids[b0], max_buses=3, pattern=d["pattern"])["buses"]
                except Exception:
                    d["live_buses"] = []
            desc.append(d)
        last = egress[s_end]
        t += last
        desc.append({"type": "walk", "from": net.names[s_end], "minutes": round(last / 60, 1), "what": "walk to destination",
                     "path": [pt(s_end), [float(dest[0]), float(dest[1])]]})
        desc = _tidy_walks(desc)
        share = n_real / n_all if n_all else 0.0
        conf = "high" if share >= 0.8 else "medium" if share >= 0.5 else "low"
        buses = sum(1 for x in desc if x["type"] == "bus")
        quiet = {}
        if tod and raw_used > 0 and factor > 0:
            qh = min(tod, key=tod.get)
            q = (t - rd_used + raw_used * tod[qh]) / 60
            quiet = {"quiet_hour_min": round(min(q, t / 60), 1),
                     "quiet_hour_bucket": f"{qh:02d}:00-{(qh + 1) % 24:02d}:00 {'weekend' if weekend else 'weekday'}",
                     "slower_than_quiet_min": round(max(0.0, t / 60 - q), 1)}
        return {**quiet, "total_min": round(t / 60, 1), "arrive": _fmt_clock(start_sec + t), "transfers": max(0, buses - 1),
                "confidence": conf, "data_share": round(share, 2), "legs": desc}
