#!/usr/bin/env python3
"""
Delhi Live Bus Explorer - a terminal app in the spirit of the One Delhi app.

  * MAP view  : live bus "bubbles" (route number) around any area, zoom/pan, route filter
  * STOP board: pick a stop -> upcoming buses of every route with ETA (AI ETA with a 10-90% range for the next 6 stops when the models are
                  available, otherwise history ETA; the other estimate is shown beside it)
  * BUS detail: every field the OTD feed gives for a bus, plus derived values
  * FIELDS    : which fields the feed really fills (use these numbers in your report)

Run:   python explorer/delhi_bus_tui.py            (live, needs API key + GTFS folder)
       python explorer/delhi_bus_tui.py --demo     (fake buses, no key or files needed)
Press ? inside the app for keys.
"""
import argparse, curses, json, math, os, pickle, random, re, sys, textwrap, threading, time
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import webbrowser
from dotenv import load_dotenv

load_dotenv()

# ========================= CONFIG (edit these) =========================
TSTACK_API_KEY = os.getenv("TSTACK_API_KEY")   # <-- paste your Delhi Transport Stack key (default feed)
OTD_API_KEY = os.getenv("OTD_API_KEY")         # <-- paste your OTD Delhi key (--using-otd, and as the fallback feed)
MODELS_DIR = "models"                    # folder with eta_v2_models.pkl, eta_v2_tables.pkl, eta_v2_calibration.json (made by train_eta_v2.py) = AI ETA
ETA_TABLE = "data/eta_table.csv.gz"         # typical stop-to-stop times made by build_eta_table.py (history ETA)
GTFS_DIR = "gtfs"                        # folder with routes.txt, trips.txt, stops.txt, stop_times.txt
TSTACK_URL = "https://dts-backend.transportstack.in/api/dataset/otd/get-file"      # key goes in the x-api-key header
TSTACK_PARAMS = {"agency": "delhi-buses", "category": "realtime_gtfs", "filename": "VehiclePositions.pb"}
OTD_URL = "https://otd.delhi.gov.in/api/realtime/VehiclePositions.pb"             # key goes in the URL (?key=...)
REFRESH_SECONDS = 15                     # feed updates about every 10 s; do not go lower than 10
START_LAT, START_LON = 28.6315, 77.2167  # Connaught Place
# =======================================================================

SECRETS = []               # api keys that must never be shown on screen


def redact(text):
    for k in SECRETS:
        if k and len(k) > 4:
            text = str(text).replace(k, "***")
    return str(text)


LABEL = {"otd": "OTD", "tstack": "Transport Stack"}


def key_ok(k):
    return bool(k) and not str(k).startswith("PASTE")


ZOOMS = [10, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400]   # metres per terminal column
DEFAULT_ZOOM = 3
OFF_ROUTE_M = 300          # a bus farther than this from its route line is flagged "off-route"
DWELL_S = 12               # seconds added per intermediate stop in the ETA estimate
ASSUMED_SPEED = 4.5        # m/s (about 16 km/h) when no speed can be found
STALE_S = 300


def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt0(v):
    f = to_float(v)
    return '-' if f is None else f'{f:.0f}'


def maps_url(lat, lon):
    """Google Maps link that drops a pin on this position."""
    return f"https://www.google.com/maps/search/?api=1&query={lat:.6f},{lon:.6f}"


def board_widths(W, has_real, use_ai):
    """Widths of the ROUTE and TOWARDS columns of the stop board for a terminal W columns wide.
    The other columns have a fixed width. At 120 columns the result is the old width (12 + 24 with the AI, 14 + 32 without).
    A wider terminal gives the extra room to TOWARDS first (headsigns are long: half of them have 20 characters or more) and a little to ROUTE.
    A narrower terminal takes room away from TOWARDS first, down to 12, then from ROUTE, down to 8."""
    base_rw, base_tw = (12, 24) if use_ai else (14, 32)
    fixed = 8 + 9 + 9 + 7 + 2 + 10 + 14 + 8 + (7 if has_real else 0) + (10 if use_ai else 0)    # ETA, other ETA, DIST, CALC, gap, ETA USES, VEHICLE, DIR, [REAL], [RANGE]
    extra = W - fixed - (base_rw + base_tw)
    if extra >= 0:
        add_r = min(extra // 4, 20 - base_rw)                 # route names are short (9 of 10 have up to 12 characters)
        add_t = min(extra - add_r, 58 - base_tw)              # 58 is enough for almost every headsign
        return base_rw + add_r, base_tw + add_t
    need = -extra
    cut_t = min(need, base_tw - 12)
    cut_r = min(need - cut_t, base_rw - 8)
    return base_rw - cut_r, base_tw - cut_t


def wrap_notes(text, W, max_lines=4):
    """The explanation text under the stop board, wrapped to the terminal width (at most max_lines lines)."""
    lines = textwrap.wrap(text, width=max(30, W - 2)) or [""]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: max(0, max(30, W - 2) - 3)] + "..."
    return lines


def hav(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def angdiff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


# ============================ STATIC GTFS ============================
class Pattern:
    """One ordered list of stops for a route and direction (the longest trip we found), and the line the bus follows.
    The line is the real road shape from shapes.txt (geometry "shape") or straight lines between the stops (geometry "stops", the fallback).
    Progress = metres along that line.  cum[k] = progress of stop k, seglen[k] = metres from stop k to stop k+1, total = length of the line."""
    def __init__(self, route_id, direction, headsign, stop_ids, stops, line=None, stop_prog=None):
        pts = [(s,) + tuple(stops[s]) for s in stop_ids if s in stops]
        self.route_id, self.direction, self.headsign = route_id, str(direction), headsign
        self.stop_ids = [p[0] for p in pts]
        self.names = [p[1] for p in pts]
        self.lat = np.array([p[2] for p in pts], float)                 # the stops
        self.lon = np.array([p[3] for p in pts], float)
        self.ok = len(pts) >= 2
        self.geometry = "stops"
        if self.ok:
            self.lat0, self.lon0 = float(self.lat.mean()), float(self.lon.mean())
            self.kx = 111320.0 * math.cos(math.radians(self.lat0))
            if line is not None and stop_prog is not None and len(line[0]) >= 2 and len(stop_prog) == len(pts):
                self.llat, self.llon = np.asarray(line[0], float), np.asarray(line[1], float)       # the road line
                self.cum = np.maximum.accumulate(np.asarray(stop_prog, float))
                self.geometry = "shape"
            else:
                self.llat, self.llon = self.lat, self.lon
            self.lx = (self.llon - self.lon0) * self.kx
            self.ly = (self.llat - self.lat0) * 110540.0
            self.lseg = np.hypot(np.diff(self.lx), np.diff(self.ly))
            self.lcum = np.concatenate([[0.0], np.cumsum(self.lseg)])
            self.total = float(self.lcum[-1])
            if self.geometry == "stops":
                self.cum = self.lcum.copy()
            self.seglen = np.diff(self.cum)

    def project(self, lat, lon):
        """Return (distance to line in m, progress along line in m, local heading in degrees)."""
        px, py = (lon - self.lon0) * self.kx, (lat - self.lat0) * 110540.0
        ax, ay, bx, by = self.lx[:-1], self.ly[:-1], self.lx[1:], self.ly[1:]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / np.where(l2 == 0, 1, l2), 0, 1)
        d = np.hypot(px - (ax + t * dx), py - (ay + t * dy))
        i = int(np.argmin(d))
        heading = (math.degrees(math.atan2(dx[i], dy[i])) + 360) % 360
        return float(d[i]), float(self.lcum[i] + t[i] * self.lseg[i]), heading

    def point_at(self, s):
        """(lat, lon, heading) of the point s metres along the line (used by the demo)."""
        k = max(0, min(int(np.searchsorted(self.lcum, s)) - 1, len(self.lseg) - 1))
        t = (s - self.lcum[k]) / max(self.lseg[k], 1e-6)
        t = min(max(t, 0.0), 1.0)
        lat = self.llat[k] + (self.llat[k + 1] - self.llat[k]) * t
        lon = self.llon[k] + (self.llon[k + 1] - self.llon[k]) * t
        return float(lat), float(lon), (math.degrees(math.atan2(self.lx[k + 1] - self.lx[k], self.ly[k + 1] - self.ly[k])) + 360) % 360


class Static:
    def __init__(self, stops, routes, trip_info, raw_patterns, shapes=None, use_shapes=True):
        self.stops = stops                                   # stop_id -> (name, lat, lon)
        self.routes = routes                                 # route_id -> short name
        self.short_to_id = {}
        for rid, sn in routes.items():
            self.short_to_id.setdefault(str(sn), rid)
        self.trip_info = trip_info                           # trip_id -> (route_id, direction)
        self.patterns = defaultdict(list)
        self.stop_routes = defaultdict(list)                 # stop_id -> [(pattern, index)]
        shapes = shapes or {}
        for rid, dr, hs, sids, *extra in raw_patterns:
            line = sp = None
            if use_shapes and extra and extra[0] in shapes:
                line, sp = shapes[extra[0]], extra[1]
            p = Pattern(rid, dr, hs, sids, stops, line, sp)
            if p.ok:
                self.patterns[rid].append(p)
                for k, sid in enumerate(p.stop_ids):
                    self.stop_routes[sid].append((p, k))
        self.n_shape = sum(1 for ps in self.patterns.values() for p in ps if p.geometry == "shape")
        self.n_patterns = sum(len(ps) for ps in self.patterns.values())
        self.stop_ids = list(stops)
        self.stop_lat = np.array([stops[s][1] for s in self.stop_ids], float)
        self.stop_lon = np.array([stops[s][2] for s in self.stop_ids], float)
        self.stop_names_l = [str(stops[s][0]).lower() for s in self.stop_ids]

    def label(self, rid):
        return str(self.routes.get(rid, rid))

    def resolve_route(self, route_val, trip_val):
        rv = None if route_val in (None, "") else str(route_val).strip()
        if rv in self.routes:
            return rv, True
        if rv in self.short_to_id:
            return self.short_to_id[rv], True
        if trip_val not in (None, "") and str(trip_val) in self.trip_info:
            return self.trip_info[str(trip_val)][0], True
        return None, False

    def search_stops(self, q, n=15):
        toks = q.lower().split()
        hits = [i for i, nm in enumerate(self.stop_names_l)
                if all(t in nm or t == str(self.stop_ids[i]).lower() for t in toks)]
        hits.sort(key=lambda i: len(self.stop_names_l[i]))
        return [self.stop_ids[i] for i in hits[:n]]

    def search_routes(self, q, n=15):
        q = q.lower()
        hits = [rid for rid, sn in self.routes.items() if q in str(sn).lower() or q in str(rid).lower()]
        hits.sort(key=lambda r: (str(self.routes[r]).lower() != q, len(str(self.routes[r])), str(self.routes[r])))
        return hits[:n]


CACHE_VERSION = 2                          # 2 = route lines from shapes.txt are in the cache


def eta_folder():
    """The eta/ folder (build_arrivals.py, live_eta.py ...), next to explorer/."""
    return str(Path(__file__).resolve().parent.parent / "eta")


def load_static(folder, use_shapes=True):
    folder = Path(folder)
    need = ["routes.txt", "trips.txt", "stops.txt", "stop_times.txt"]
    for f in need:
        if not (folder / f).exists():
            raise SystemExit(f"Missing {folder / f}. Put your GTFS .txt files in the '{folder}' folder (GTFS_DIR in the script).")
    sig = [(f, (folder / f).stat().st_mtime, (folder / f).stat().st_size) for f in need + (["shapes.txt"] if (folder / "shapes.txt").exists() else [])]
    cache = folder / ".bus_cache.pkl"
    if cache.exists():
        try:
            d = pickle.load(open(cache, "rb"))
            if d["sig"] == sig and d.get("ver") == CACHE_VERSION:
                return Static(d["stops"], d["routes"], d["trip_info"], d["raw_patterns"], d.get("shapes"), use_shapes)
        except Exception:
            pass
    print("First run: indexing GTFS (can take a few minutes for stop_times.txt)...")
    routes_df = pd.read_csv(folder / "routes.txt", dtype=str)
    rn = routes_df["route_short_name"] if "route_short_name" in routes_df else routes_df["route_id"]
    routes = dict(zip(routes_df["route_id"], rn.fillna(routes_df["route_id"])))
    sdf = pd.read_csv(folder / "stops.txt", dtype={"stop_id": str})
    sdf["stop_lat"] = pd.to_numeric(sdf["stop_lat"], errors="coerce")
    sdf["stop_lon"] = pd.to_numeric(sdf["stop_lon"], errors="coerce")
    sdf = sdf.dropna(subset=["stop_lat", "stop_lon"])
    stops = {r.stop_id: (str(r.stop_name), float(r.stop_lat), float(r.stop_lon)) for r in sdf.itertuples()}
    trips = pd.read_csv(folder / "trips.txt", dtype=str)
    if "direction_id" in trips:
        trips["dirkey"] = trips["direction_id"].fillna("0")
    elif "trip_headsign" in trips:
        trips["dirkey"] = trips["trip_headsign"].fillna("0")
    else:
        trips["dirkey"] = "0"
    sizes = pd.Series(dtype="float64")
    for ch in pd.read_csv(folder / "stop_times.txt", usecols=["trip_id"], dtype=str, chunksize=1_000_000):
        sizes = sizes.add(ch["trip_id"].value_counts(), fill_value=0)
    trips["ncount"] = trips["trip_id"].map(sizes).fillna(0)
    rep = trips.sort_values("ncount", ascending=False).drop_duplicates(["route_id", "dirkey"])
    rep = rep[rep["ncount"] >= 2].groupby("route_id").head(4)
    want = set(rep["trip_id"])
    parts = []
    for ch in pd.read_csv(folder / "stop_times.txt", usecols=["trip_id", "stop_id", "stop_sequence"], dtype=str, chunksize=1_000_000):
        parts.append(ch[ch["trip_id"].isin(want)])
    st = pd.concat(parts)
    st["stop_sequence"] = pd.to_numeric(st["stop_sequence"], errors="coerce")
    st = st.sort_values(["trip_id", "stop_sequence"])
    seq = st.groupby("trip_id")["stop_id"].apply(list).to_dict()
    raw = []
    for r in rep.itertuples():
        sids = seq.get(r.trip_id, [])
        hs = getattr(r, "trip_headsign", None)
        if not isinstance(hs, str) or not hs:
            hs = stops.get(sids[-1], ("?",))[0] if sids else "?"
        raw.append((r.route_id, r.dirkey, hs, sids))
    trip_info = {t: (r, d) for t, r, d in zip(trips["trip_id"], trips["route_id"], trips["dirkey"])}
    shapes, raw = road_shapes(folder, trips, rep, stops, raw)
    pickle.dump({"ver": CACHE_VERSION, "sig": sig, "stops": stops, "routes": routes, "trip_info": trip_info, "raw_patterns": raw, "shapes": shapes}, open(cache, "wb"))
    return Static(stops, routes, trip_info, raw, shapes, use_shapes)


def road_shapes(folder, trips, rep, stops, raw):
    """Read the road line (shapes.txt) of every pattern and work out the progress of each stop on it.
    Uses Pattern of eta/build_arrivals.py, so the explorer and the ETA scripts measure 'metres along the route' in the same way.
    A pattern without a shape stays on straight lines between stops. Returns (shapes {shape_id: (lat, lon)}, raw patterns with shape_id and stop progress)."""
    if not (folder / "shapes.txt").exists() or "shape_id" not in trips:
        print("      Note: no shapes.txt (or no shape_id in trips.txt): the route lines are straight lines between the stops.")
        return {}, raw
    try:
        if eta_folder() not in sys.path:
            sys.path.insert(0, eta_folder())
        import build_arrivals as ba
    except Exception as e:
        print(f"      Note: could not load eta/build_arrivals.py ({type(e).__name__}: {e}): the route lines are straight lines between the stops.")
        return {}, raw
    print("      reading shapes.txt (road lines) ...")
    ids = dict(zip(rep["trip_id"], rep["shape_id"]))
    want, parts = set(rep["shape_id"].dropna()), []
    for ch in pd.read_csv(folder / "shapes.txt", usecols=["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"], dtype=str, chunksize=1_000_000):
        parts.append(ch[ch["shape_id"].isin(want)])
    sh = pd.concat(parts)
    for c in ("shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"):
        sh[c] = pd.to_numeric(sh[c], errors="coerce")
    sh = sh.dropna().sort_values(["shape_id", "shape_pt_sequence"])
    full = {k: (g["shape_pt_lat"].values, g["shape_pt_lon"].values) for k, g in sh.groupby("shape_id")}
    shapes, out, n_ok = {}, [], 0
    for (rid, dr, hs, sids), r in zip(raw, rep.itertuples()):
        sid = ids.get(r.trip_id)
        item = (rid, dr, hs, sids)
        if sid in full and len(full[sid][0]) >= 2:
            bp = ba.Pattern(rid, "", sids, stops, full[sid])
            ok = bp.ok and bp.geometry == "shape"
            if ok:                                   # safety check: a stop hop much longer than the straight line means the stop landed on the wrong part of the shape
                sp = np.maximum.accumulate(np.asarray(bp.stop_prog, float))
                la, lo = np.array([stops[s][1] for s in bp.stop_ids], float), np.array([stops[s][2] for s in bp.stop_ids], float)
                st = np.hypot(np.diff(lo) * 111320.0 * math.cos(math.radians(la.mean())), np.diff(la) * 110540.0)
                ok = bool(np.all(np.diff(sp) <= 3 * st + 500)) and sp[-1] - sp[0] <= 1.8 * st.sum() + 500
            if ok:
                shapes.setdefault(sid, (full[sid][0].astype("float32"), full[sid][1].astype("float32")))
                item = (rid, dr, hs, sids, sid, np.asarray(bp.stop_prog, float))
                n_ok += 1
        out.append(item)
    print(f"      road line found for {n_ok} of {len(raw)} route patterns; the rest use straight lines between stops")
    return shapes, out


# ============================ LIVE FLEET ============================
class Bus:
    def __init__(self, key, row, lat, lon, ts):
        self.key, self.row, self.lat, self.lon, self.ts = key, row, lat, lon, ts
        self.hist = deque(maxlen=14)
        self.route_id = None
        self.route_ok = False
        self.assign = None
        self.assigned = False


class Assign:
    def __init__(self, pat, prog, perp, conf, heading, alts=None):
        self.pat, self.prog, self.perp, self.conf, self.heading = pat, prog, perp, conf, heading
        self.alts = alts or [(pat, prog, perp)]          # other directions that fit equally well


class HistTable:
    """Typical (median) travel time between two neighbouring stops of a route_id, learned from your own collected data
    by build_eta_table.py. The ETA of a live bus = sum of these times for the stops still ahead of it."""
    def __init__(self, seg, v_route, v_global, info=None):
        self.seg, self.v_route, self.v_global, self.info = seg, v_route, v_global, info or {}
        self.routes = {k[0] for k in seg}

    @classmethod
    def load(cls, path):
        path = Path(path)
        df = pd.read_csv(path, dtype={"route_id": str, "from_stop": str, "to_stop": str})
        seg = {(r, a, b): float(t) for r, a, b, t in zip(df["route_id"], df["from_stop"], df["to_stop"], df["median_s"])}
        info = {}
        try:
            info = json.loads(path.with_name(path.name.replace(".csv.gz", "_info.json")).read_text())
        except Exception:
            pass
        return cls(seg, info.get("v_route", {}), float(info.get("v_global", ASSUMED_SPEED)), info)

    @classmethod
    def demo(cls, static):
        """Made-up table for --demo (distance / 5 m/s + 20 s per stop), only to try the screens."""
        seg = {}
        for rid, pats in static.patterns.items():
            for p in pats:
                for k in range(len(p.stop_ids) - 1):
                    seg[(rid, p.stop_ids[k], p.stop_ids[k + 1])] = float(p.seglen[k] / 5.0 + 20.0)
        return cls(seg, {}, 5.0, {"days": ["demo"]})


class Fleet:
    def age(self, b):
        return max(0.0, time.time() - b.ts)

    def __init__(self, static, source_name="tstack", source_label="Transport Stack", eta_speed="reported", hist=None, eta_mode="speed"):
        self.static = static
        self.hist = hist                                   # HistTable or None
        self.eta_mode = eta_mode if hist is not None else "speed"      # "history" or "speed"
        self._hist_cache = {}
        self.source_name, self.source_label, self.eta_speed = source_name, source_label, eta_speed
        self.buses, self.by_route, self.rows = {}, {}, []
        self.snap, self.last_ok, self.last_err, self.header_ts = 0, None, None, None
        self.bad_snaps = 0                 # empty / suspiciously short feed answers that were ignored
        self.ai = None                     # live_eta.LiveETA (the AI ETA engine) or None
        self.ai_pred, self.ai_time, self.ai_err, self.ai_state = {}, 0.0, None, ""   # {(bus, route_id, stop_id): (h, eta, lo, hi)} from the last feed snapshot

    def update(self, rows, header_ts=None):
        now = time.time()
        new, by_route = {}, defaultdict(list)
        for r in rows:
            lat, lon = to_float(r.get("position.latitude")), to_float(r.get("position.longitude"))
            if lat is None or lon is None or (lat == 0 and lon == 0):
                continue
            key = str(r.get("vehicle.id") or r.get("vehicle.label") or r.get("entity_id"))
            ts = to_float(r.get("timestamp")) or now
            old = self.buses.get(key)
            b = Bus(key, r, lat, lon, ts)
            if old:
                b.hist = old.hist
            if not b.hist or ts > b.hist[-1][0]:
                b.hist.append((ts, lat, lon))
            b.route_id, b.route_ok = self.static.resolve_route(r.get("trip.route_id"), r.get("trip.trip_id"))
            new[key] = b
            if b.route_id:
                by_route[b.route_id].append(b)
        self.buses, self.by_route, self.rows = new, by_route, rows
        self.snap += 1
        self.last_ok, self.last_err, self.header_ts = now, None, header_ts

    def ai_step(self):
        """Feed the newest snapshot to the AI engine and predict the next 6 stops of every bus (runs in the fetch thread, once per snapshot).
        Any problem here is only noted (ai_err); the history ETA is used instead."""
        if self.ai is None:
            return
        now = time.time()
        try:
            self.ai.update(self.rows, now=now, source=self.source_name)
            d = self.ai.predict(now=now)
            pred, n_warm = {}, 0
            if len(d) and "eta_s" in d and "lo_s" in d:
                warm = d["warm"].values
                n_warm = int(warm.sum())
                for vid, route, sid, h, eta, lo, hi, w in zip(d["vehicle_id"].values, d["route_id"].values, d["stop_id"].values, d["h"].values,
                                                             d["eta_s"].values, d["lo_s"].values, d["hi_s"].values, warm):
                    if not w:
                        continue
                    k = (str(vid), str(route), str(sid))
                    if k not in pred or h < pred[k][0]:
                        pred[k] = (int(h), float(eta), float(lo), float(hi))
            st = self.ai.status(now)
            ev = st.get("events_10min", 0)
            if not pred:
                self.ai_state = f"warming up ({ev}/{self.ai_warm_min} events)" if ev < self.ai_warm_min else "no predictions yet"
            else:
                self.ai_state = "on"
            self.ai_pred, self.ai_time, self.ai_err = pred, now, None
        except Exception as e:
            self.ai_err = redact(f"AI ETA problem: {type(e).__name__}: {e}")[:160]
            self.ai_pred, self.ai_state = {}, "error"

    ai_warm_min = 100

    def ai_get(self, b, stop_id):
        """(eta, low, high) in seconds from now for bus b and a stop of its route, or None (not warm yet, more than 6 stops ahead, route not in the AI data...)."""
        if not self.ai_pred:
            return None
        p = self.ai_pred.get((b.key, str(b.row.get("trip.route_id") or "").strip(), str(stop_id)))
        if p is None:
            return None
        el = max(0.0, time.time() - self.ai_time)                       # time since the prediction was made
        return max(0.0, p[1] - el), max(0.0, p[2] - el), max(0.0, p[3] - el)

    def unresolved_buses(self):
        """Return all live buses that could not be matched to a route in static GTFS."""
        rows = [b for b in self.buses.values() if not b.route_id]
        rows.sort(key=lambda b: (
            b.row.get("trip.route_id") in (None, ""),
            str(b.row.get("trip.route_id") or ""),
            str(b.row.get("trip.trip_id") or ""),
            b.key,
        ))
        return rows

    # ---- which pattern/direction is the bus on? ----
    def assignment(self, b):
        if b.assigned:
            return b.assign
        b.assigned = True
        pats = self.static.patterns.get(b.route_id, []) if b.route_id else []
        if not pats:
            return None
        cands = [(*p.project(b.lat, b.lon), p) for p in pats]          # (perp, prog, heading, pat)
        tid = b.row.get("trip.trip_id")
        if tid not in (None, "") and str(tid) in self.static.trip_info:
            dr = str(self.static.trip_info[str(tid)][1])
            for c in cands:
                if c[3].direction == dr:
                    b.assign = Assign(c[3], c[1], c[0], "trip", c[2])
                    return b.assign
        cands.sort(key=lambda c: c[0])
        best = cands[0]
        conf = "only"
        if len(cands) > 1:
            conf = "guess"
            second = cands[1]
            if second[0] - best[0] < 60:                                   # both directions look equally close
                brg = to_float(b.row.get("position.bearing"))
                if brg:
                    best = min(cands[:2], key=lambda c: angdiff(brg, c[2]))
                    conf = "bearing"
                elif len(b.hist) >= 2:
                    old = b.hist[0]
                    scored = []
                    for c in cands[:2]:
                        _, pr0, _ = c[3].project(old[1], old[2])
                        scored.append((c[1] - pr0, c))
                    scored.sort(key=lambda s: -s[0])
                    if scored[0][0] > 30 and scored[1][0] <= 30:
                        best, conf = scored[0][1], "history"
            else:
                conf = "nearest"
        alts = [(c[3], c[1], c[0]) for c in cands if c[0] - cands[0][0] < 60] if conf == "guess" else None
        b.assign = Assign(best[3], best[1], best[0], conf, best[2], alts)
        return b.assign

    @staticmethod
    def _kmh(x):
        return None if x is None else x * 3.6

    def speed_calc(self, b):
        """Speed worked out from the bus's own recent positions, in m/s (None if no ping 20-180 s old). Not clipped."""
        t1, la1, lo1 = b.hist[-1]
        for t0, la0, lo0 in b.hist:
            dt = t1 - t0
            if 20 <= dt <= 180:
                return hav(la0, lo0, la1, lo1) / dt
        return None

    def speed_real(self, b):
        """Speed reported by the feed in m/s (None if missing). OTD always sends 0, so it is ignored there."""
        if self.source_name == "otd":
            return None
        return to_float(b.row.get("position.speed"))

    def speed(self, b):
        """(m/s used for the ETA, source). Default (--eta-speed reported): the speed reported by the feed, and the
        calculated speed when the feed has none. With --eta-speed calculated: the other way round.
        Always clipped to 2-14 m/s so a bus standing at a red light does not give an endless ETA."""
        calc, real = self.speed_calc(b), self.speed_real(b)
        order = ("calc", "real") if self.eta_speed == "calculated" else ("real", "calc")
        for i, name in enumerate(order):
            if name == "real" and real is not None and (i == 0 or real > 0.5):
                return min(max(real, 2.0), 14.0), "real"
            if name == "calc" and calc is not None:
                return min(max(calc, 2.0), 14.0), "calc"
        return ASSUMED_SPEED, "assumed"

    def hist_cum(self, pat):
        """(cumulative typical time at every stop of the pattern, which sections came from data). Missing sections: distance / route's typical speed."""
        c = self._hist_cache.get(id(pat))
        if c is None:
            h = self.hist
            v = h.v_route.get(pat.route_id) or h.v_global
            n = len(pat.stop_ids) - 1
            T = np.empty(n); real = np.zeros(n, bool)
            for k in range(n):
                t = h.seg.get((pat.route_id, pat.stop_ids[k], pat.stop_ids[k + 1]))
                if t is None:
                    T[k] = pat.seglen[k] / v
                else:
                    T[k], real[k] = t, True
            c = (np.concatenate([[0.0], np.cumsum(T)]), real)
            self._hist_cache[id(pat)] = c
        return c

    def eta_hist(self, pat, prog, k_target, age=0.0):
        """(ETA in seconds, share of the sections ahead that have real data) from the typical times, or None if the route is not in the table.
        The bus is placed between its two stops by its progress, so only the rest of the current section counts. age = seconds since its last ping."""
        if self.hist is None or pat.route_id not in self.hist.routes:
            return None
        C, real = self.hist_cum(pat)
        k0 = max(0, min(int(np.searchsorted(pat.cum, prog, side="right")) - 1, len(real)))
        eta = float(C[k_target] - np.interp(prog, pat.cum, C))
        sect = real[k0:k_target]
        return max(0.0, eta - age), (float(sect.mean()) if len(sect) else 1.0)

    def stop_board(self, stop_id):
        rows = []
        for pat, k in self.static.stop_routes.get(stop_id, []):
            target = pat.cum[k]
            for b in self.by_route.get(pat.route_id, []):
                a = self.assignment(b)
                if not a:
                    continue
                mine = [(pp, pr, pe) for pp, pr, pe in a.alts if pp is pat]
                if not mine or mine[0][2] > OFF_ROUTE_M or mine[0][1] > target + 40:
                    continue
                prog = mine[0][1]
                rem = max(0.0, target - prog)
                v, src = self.speed(b)
                between = int(np.searchsorted(pat.cum, target) - np.searchsorted(pat.cum, prog))
                eta_spd = max(0.0, rem / v + DWELL_S * max(0, between - 1) - self.age(b))   # bus moved since its last ping
                hh = self.eta_hist(pat, prog, k, self.age(b)) if self.hist is not None else None
                if self.eta_mode == "history" and hh is not None:
                    eta, alt, src = hh[0], eta_spd, ("history" if hh[1] >= 0.5 else "hist*")
                else:
                    eta, alt = eta_spd, (hh[0] if hh is not None else None)
                rng = None
                ai = self.ai_get(b, pat.stop_ids[k]) if self.ai is not None else None
                if ai is not None:                                        # AI ETA: replaces the main ETA, the history ETA moves to the other column
                    eta, rng, src = ai[0], (ai[1], ai[2]), "AI"
                    alt = hh[0] if hh is not None else alt
                rows.append({"rng": rng, "bus": b, "route": self.static.label(pat.route_id), "to": pat.headsign, "alt": alt,
                             "eta_s": eta, "dist": rem, "speed": v * 3.6, "src": src, "real": self._kmh(self.speed_real(b)), "calc": self._kmh(self.speed_calc(b)), "conf": "dir?" if a.conf == "guess" else a.conf})
        rows.sort(key=lambda r: r["eta_s"])
        return rows


# ============================ DATA SOURCES ============================
class LiveSource:
    """source = "tstack" (Delhi Transport Stack, key in the x-api-key header) or "otd" (OTD Delhi, key in the URL)."""
    def __init__(self, source, key):
        self.source, self.key = source, key
        SECRETS.append(key)

    def http_get(self):
        if self.source == "otd":
            r = requests.get(OTD_URL, params={"key": self.key}, timeout=20)
            who = "OTD (OTD_API_KEY)"
        else:
            r = requests.get(TSTACK_URL, params=TSTACK_PARAMS, headers={"x-api-key": self.key}, timeout=20)
            who = "Transport Stack (TSTACK_API_KEY)"
        if r.status_code in (401, 403):
            raise RuntimeError(f"HTTP {r.status_code}: the {who} key was rejected. Check the key in your .env file.")
        if r.status_code == 429:
            raise RuntimeError("HTTP 429: too many requests. Increase --refresh.")
        r.raise_for_status()
        if r.content[:1] in (b"{", b"<", b"["):
            raise RuntimeError("the server sent text instead of a feed: " + redact(r.content[:100].decode("utf-8", "replace")))
        return r.content

    def fetch(self):
        from google.transit import gtfs_realtime_pb2
        from google.protobuf.json_format import MessageToDict
        content = self.http_get()
        feed = gtfs_realtime_pb2.FeedMessage()
        feed.ParseFromString(content)
        rows = []
        for e in feed.entity:
            if e.HasField("vehicle"):
                row = flatten(MessageToDict(e.vehicle, preserving_proto_field_name=True))
                row["entity_id"] = e.id
                rows.append(row)
        return rows, (feed.header.timestamp if feed.header.HasField("timestamp") else None)


class FeedManager:
    """Calls ONE feed per refresh. The other feed is only a fallback:
    - 2 problems in a row (error, rejected key, empty or tiny file) on the active feed -> switch to the other feed
    - while on the fallback, every 4th refresh the main feed is tried once; if it works the app switches back."""
    def __init__(self, primary, keys, fleet, use_fallback=True):
        other = "tstack" if primary == "otd" else "otd"
        self.primary, self.other, self.fleet = primary, other, fleet
        self.sources = {primary: LiveSource(primary, keys[primary])}
        if use_fallback:
            self.sources[other] = LiveSource(other, keys[other])
        self.active, self.trying, self.fails, self.fb_cycles = primary, primary, 0, 0
        self.just_switched, self.note = False, ""

    def fetch(self):
        name = self.active
        if self.active != self.primary:
            self.fb_cycles += 1
            if self.fb_cycles % 4 == 0:
                name = self.primary                    # a quick check whether the main feed works again
        self.trying = name
        rows, hts = self.sources[name].fetch()         # problems are raised as errors
        self.fleet.source_name = name
        self.fleet.source_label = LABEL[name] + (" (fallback)" if name != self.primary else "")
        return rows, hts

    def mark(self, ok):
        name = self.trying
        if ok:
            if name == self.primary and self.active != self.primary:
                self.active, self.just_switched, self.note = self.primary, True, f"{LABEL[self.primary]} works again, switched back."
            self.fails = 0
            return
        if name != self.active:                        # a failed check of the main feed: stay on the fallback
            return
        self.fails += 1
        if self.fails >= 2 and len(self.sources) > 1:
            old, self.active = self.active, (self.other if self.active == self.primary else self.primary)
            self.fails, self.fb_cycles, self.just_switched = 0, 0, True
            self.note = f"{LABEL[old]} had problems, now using {LABEL[self.active]}."


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def demo_static():
    stops, routes, trip_info, raw = {}, {}, {}, []
    defs = {"534": ((28.60, 77.15), (28.66, 77.30)), "425": ((28.72, 77.22), (28.54, 77.22)), "DL7": ((28.58, 77.16), (28.68, 77.27))}
    for n, (a, b) in defs.items():
        routes["R" + n] = n
        for d, (p, q) in enumerate([(a, b), (b, a)]):
            sids = []
            for i in range(26):
                sid = f"{n}_{d}_{i}" if d == 0 else f"{n}_0_{25 - i}"
                t = i / 25
                if sid not in stops:
                    stops[sid] = (f"{n} Stop {sid.split('_')[-1]}", p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
                sids.append(sid)
            raw.append(("R" + n, str(d), f"{n} Terminal {'B' if d == 0 else 'A'}", sids))
            for j in range(4):
                trip_info[f"T{n}_{d}_{j}"] = ("R" + n, str(d))
    return Static(stops, routes, trip_info, raw)


class DemoSource:
    def __init__(self, static, with_speed=True):
        self.static, self.state, self.t, self.with_speed = static, [], time.time(), with_speed
        random.seed(3)
        i = 0
        for rid, pats in static.patterns.items():
            for p in pats:
                for j in range(9):
                    self.state.append({"id": f"DL1PC{1000 + i}", "pat": p, "pos": random.random() * p.total,
                                       "v": random.uniform(3, 9), "trip": j % 2 == 0, "j": j})
                    i += 1

    def fetch(self):
        now = time.time(); dt = min(now - self.t, 60); self.t = now
        rows = []
        for s in self.state:
            p = s["pat"]
            s["pos"] = (s["pos"] + s["v"] * max(dt, 15)) % p.total
            lat0, lon0, hd = p.point_at(s["pos"])
            lat, lon = lat0 + random.uniform(-1, 1) * 1e-4, lon0 + random.uniform(-1, 1) * 1e-4
            row = {"entity_id": s["id"], "vehicle.id": s["id"], "position.latitude": lat, "position.longitude": lon,
                   "position.speed": (s["v"] * random.uniform(0.8, 1.2) if self.with_speed else 0.0), "timestamp": str(int(now - random.randint(0, 20))),
                   "trip.route_id": p.route_id}
            if s["trip"]:
                row["trip.trip_id"] = f"T{p.route_id[1:]}_{p.direction}_{s['j'] % 4}"
            else:
                row["position.bearing"] = hd
            rows.append(row)
        return rows, int(now)


# ============================ SCREENS ============================
class GridScreen:
    """Text-only screen used for tests."""
    def __init__(self, h=40, w=120):
        self.h, self.w = h, w
        self.g = [[" "] * w for _ in range(h)]
        self.zones = []

    def size(self):
        return self.h, self.w

    def clear(self):
        self.g = [[" "] * self.w for _ in range(self.h)]
        self.zones = []

    def put(self, r, c, text, style="n"):
        if r < 0 or r >= self.h:
            return
        for i, ch in enumerate(str(text)):
            if 0 <= c + i < self.w:
                self.g[r][c + i] = ch

    def link(self, r, c, label, url):
        """Draw a label that opens `url` in the default browser when clicked."""
        self.put(r, c, label, "link")
        self.zones.append((r, c, len(label), url))

    def refresh(self):
        pass

    def dump(self):
        return "\n".join("".join(row).rstrip() for row in self.g)


class CursesScreen:
    def __init__(self, stdscr):
        self.s = stdscr
        self.zones = []
        curses.curs_set(0)
        stdscr.keypad(True)
        stdscr.timeout(250)
        try:
            curses.mousemask(curses.ALL_MOUSE_EVENTS)          # so that clicks on links reach the app
        except curses.error:
            pass
        self.styles = {"n": 0, "dim": curses.A_DIM, "bold": curses.A_BOLD, "rev": curses.A_REVERSE}
        if curses.has_colors():
            curses.start_color()
            try:
                curses.use_default_colors(); bg = -1
            except curses.error:
                bg = curses.COLOR_BLACK
            for i, col in enumerate([curses.COLOR_CYAN, curses.COLOR_GREEN, curses.COLOR_YELLOW,
                                     curses.COLOR_MAGENTA, curses.COLOR_RED, curses.COLOR_BLUE], 1):
                curses.init_pair(i, col, bg)
                self.styles[f"c{i - 1}"] = curses.color_pair(i) | curses.A_BOLD
            curses.init_pair(7, curses.COLOR_WHITE, curses.COLOR_BLUE)
            self.styles["hdr"] = curses.color_pair(7) | curses.A_BOLD
            self.styles["warn"] = self.styles["c4"]
            self.styles["ok"] = self.styles["c1"]
        else:
            for i in range(6):
                self.styles[f"c{i}"] = curses.A_BOLD
            self.styles.update(hdr=curses.A_REVERSE, warn=curses.A_BOLD, ok=0)
        self.styles["link"] = curses.A_UNDERLINE | self.styles.get("c0", curses.A_BOLD)

    def size(self):
        return self.s.getmaxyx()

    def clear(self):
        self.s.erase()
        self.zones = []

    def put(self, r, c, text, style="n"):
        h, w = self.s.getmaxyx()
        if r < 0 or r >= h or c >= w:
            return
        text = str(text)[: max(0, w - c - (1 if r == h - 1 else 0))]
        try:
            self.s.addstr(r, max(c, 0), text, self.styles.get(style, 0))
        except curses.error:
            pass

    def link(self, r, c, label, url):
        """Draw a label that opens `url` in the default browser when clicked."""
        self.put(r, c, label, "link")
        self.zones.append((r, c, len(label), url))

    def refresh(self):
        self.s.refresh()

    def getkey(self):
        return self.s.getch()


# ============================ APP / UI ============================
class App:
    def __init__(self, static, fleet, lat, lon):
        self.static, self.fleet = static, fleet
        self.clat, self.clon, self.z = lat, lon, DEFAULT_ZOOM
        self.mode = "map"
        self.sel = None                # selected bus key
        self.stop = None               # selected stop id
        self.route = None              # route filter (route_id)
        self.board_i = 0
        self.board_key = None          # bus key highlighted on the stop board (the highlight follows the bus, not the row number)
        self.board_scroll = 0
        self.unres_i = 0               # selected row in unresolved buses view
        self.unres_key = None          # plate of the highlighted unresolved bus (the highlight follows the bus, not the row number)
        self.scroll = 0
        self.search = {"kind": "stop", "q": "", "res": [], "i": 0}
        self.quit = False
        self.force = threading.Event()
        self.msg = ""

    # ---------- helpers ----------
    def style_for(self, rid):
        return f"c{sum(map(ord, str(rid))) % 6}"

    def view(self, scr):
        H, W = scr.size()
        mh = max(5, H - 1 - 1 - 8)
        return H, W, mh

    def tocell(self, lat, lon, W, mh):
        mpc = ZOOMS[self.z]
        kx = 111320.0 * math.cos(math.radians(self.clat))
        return (int(round(mh / 2 - (lat - self.clat) * 110540.0 / (mpc * 2))) + 1,
                int(round(W / 2 + (lon - self.clon) * kx / mpc)))

    def visible_buses(self, W, mh):
        out = []
        for b in self.fleet.buses.values():
            if self.route and b.route_id != self.route:
                continue
            r, c = self.tocell(b.lat, b.lon, W, mh)
            if 1 <= r <= mh and 0 <= c < W:
                out.append((b, r, c))
        return out

    def age(self, b):
        return max(0, time.time() - b.ts)

    # ---------- keys ----------
    def on_key(self, k, scr):
        H, W, mh = self.view(scr)
        if k in (-1, curses.KEY_RESIZE):
            return
        if k == curses.KEY_MOUSE:
            try:
                _, mx, my, _, bstate = curses.getmouse()
                if bstate & (curses.BUTTON1_CLICKED | curses.BUTTON1_PRESSED | curses.BUTTON1_RELEASED | curses.BUTTON1_DOUBLE_CLICKED):
                    self.click(mx, my, scr)
            except curses.error:
                pass
            return
        if self.mode == "search":
            return self.key_search(k)
        if self.mode == "help":
            self.mode = "map"
            return
        if self.mode in ("raw", "fields"):
            if k in (27, ord("q"), ord("\n"), curses.KEY_ENTER, ord("?")):
                self.mode = "map"; self.scroll = 0
            elif k == ord("g") and self.mode == "raw":
                self.open_here()
            elif k == ord("u") and self.mode == "fields":
                self.unres_i = 0; self.unres_key = None; self.scroll = 0; self.mode = "unresolved"
            elif k == ord("f") and self.mode == "fields":
                self.force.set()
            elif k in (curses.KEY_DOWN, ord("j")):
                self.scroll += 1
            elif k in (curses.KEY_UP, ord("k")):
                self.scroll = max(0, self.scroll - 1)
            elif k == curses.KEY_NPAGE:
                self.scroll += 10
            elif k == curses.KEY_PPAGE:
                self.scroll = max(0, self.scroll - 10)
            return
        if self.mode == "unresolved":
            rows = self.fleet.unresolved_buses()
            self.unres_sync(rows)
            if k in (27, ord("i")):
                self.mode = "fields"; self.scroll = 0
            elif k == ord("q"):
                self.mode = "map"; self.scroll = 0
            elif k in (curses.KEY_DOWN, ord("j")):
                self.unres_i = min(self.unres_i + 1, max(0, len(rows) - 1))
            elif k in (curses.KEY_UP, ord("k")):
                self.unres_i = max(0, self.unres_i - 1)
            elif k == curses.KEY_NPAGE:
                self.unres_i = min(self.unres_i + 10, max(0, len(rows) - 1))
            elif k == curses.KEY_PPAGE:
                self.unres_i = max(0, self.unres_i - 10)
            elif k in (ord("\n"), curses.KEY_ENTER) and rows:
                b = rows[min(self.unres_i, len(rows) - 1)]
                self.select_bus(b.key)
            elif k == ord("g"):
                self.open_here()
            elif k == ord("f"):
                self.force.set()
            if rows:                                   # remember the bus the cursor is on now
                self.unres_i = max(0, min(self.unres_i, len(rows) - 1)); self.unres_key = rows[self.unres_i].key
            return
        if self.mode == "board":
            rows = self.fleet.stop_board(self.stop)
            self.board_sync(rows)
            if k in (27, ord("q")):
                self.mode = "map"
            elif k in (curses.KEY_DOWN, ord("j")):
                self.board_i = min(self.board_i + 1, max(0, len(rows) - 1))
            elif k in (curses.KEY_UP, ord("k")):
                self.board_i = max(0, self.board_i - 1)
            elif k == curses.KEY_NPAGE:
                self.board_i = min(self.board_i + 10, max(0, len(rows) - 1))
            elif k == curses.KEY_PPAGE:
                self.board_i = max(0, self.board_i - 10)
            elif k == curses.KEY_HOME:
                self.board_i = 0
            elif k == curses.KEY_END:
                self.board_i = max(0, len(rows) - 1)
            elif k in (ord("\n"), curses.KEY_ENTER) and rows:
                b = rows[min(self.board_i, len(rows) - 1)]["bus"]
                self.sel = b.key; self.clat, self.clon = b.lat, b.lon; self.mode = "map"
            elif k == ord("m"):
                _, la, lo = self.static.stops[self.stop]; self.clat, self.clon = la, lo; self.mode = "map"
            elif k == ord("g"):
                self.open_here()
            elif k == ord("f"):
                self.force.set()
            if rows:
                self.board_i = max(0, min(self.board_i, len(rows) - 1))
                self.board_key = self._rk(rows[self.board_i])
            return
        # ---- map mode ----
        step_c = max(3, W // 8)
        mpc = ZOOMS[self.z]
        dlon = step_c * mpc / (111320.0 * math.cos(math.radians(self.clat)))
        dlat = max(2, mh // 6) * mpc * 2 / 110540.0
        if k == ord("q"): self.quit = True
        elif k == curses.KEY_LEFT or k == ord("h"): self.clon -= dlon
        elif k == curses.KEY_RIGHT or k == ord("l"): self.clon += dlon
        elif k == curses.KEY_UP or k == ord("k"): self.clat += dlat
        elif k == curses.KEY_DOWN or k == ord("j"): self.clat -= dlat
        elif k in (ord("+"), ord("=")): self.z = max(0, self.z - 1)
        elif k in (ord("-"), ord("_")): self.z = min(len(ZOOMS) - 1, self.z + 1)
        elif k == ord("0"): self.clat, self.clon, self.z = START_LAT, START_LON, DEFAULT_ZOOM
        elif k == ord("f"): self.force.set(); self.msg = "refreshing..."
        elif k == ord("b"):
            vis = sorted(self.visible_buses(W, mh), key=lambda t: (t[1] - mh / 2) ** 2 + ((t[2] - W / 2) / 2) ** 2)
            if vis:
                keys = [t[0].key for t in vis]
                self.sel = keys[(keys.index(self.sel) + 1) % len(keys)] if self.sel in keys else keys[0]
        elif k == ord("B"):
            self.sel = None
        elif k in (ord("\n"), curses.KEY_ENTER) and self.sel in self.fleet.buses:
            self.mode = "raw"; self.scroll = 0
        elif k == ord("s"):
            self.open_board(self.nearest_stop(self.clat, self.clon))
        elif k == ord("S") and self.sel in self.fleet.buses:
            self.open_board(self.next_stop_of(self.fleet.buses[self.sel]))
        elif k == ord("/"):
            self.search = {"kind": "stop", "q": "", "res": [], "i": 0}; self.mode = "search"
        elif k == ord("r"):
            self.search = {"kind": "route", "q": "", "res": [], "i": 0}; self.mode = "search"
        elif k == ord("v"):
            self.search = {"kind": "bus", "q": "", "res": [], "i": 0}; self.mode = "search"
        elif k == ord("x"):
            self.route = None; self.sel = None
        elif k == ord("g"): self.open_here()
        elif k == ord("i"): self.mode = "fields"; self.scroll = 0
        elif k == ord("?"): self.mode = "help"; self.scroll = 0

    def open_url(self, url):
        if time.time() - getattr(self, "_last_open", 0) < 0.8:          # one click can arrive as press + release
            return
        self._last_open = time.time()
        try:
            webbrowser.open(url)
            self.msg = "opened in your browser: " + url[-34:]
        except Exception as e:
            self.msg = f"could not open the browser: {e}"

    def click(self, x, y, scr):
        for r, c, n, url in getattr(scr, "zones", []):
            if y == r and c <= x < c + n:
                self.open_url(url)
                return True
        return False

    def unres_sync(self, rows):
        """Keep the highlight on the same bus when the live list changes (a bus above it appears or disappears)."""
        keys = [b.key for b in rows]
        if self.unres_key in keys:
            self.unres_i = keys.index(self.unres_key)
        self.unres_i = max(0, min(self.unres_i, len(rows) - 1)) if rows else 0
        self.unres_key = rows[self.unres_i].key if rows else None

    def open_here(self):
        """g key: Google Maps for the stop board's stop, else the selected bus, else the map centre."""
        if self.mode == "board" and self.stop:
            _, la, lo = self.static.stops[self.stop]
        elif self.mode == "unresolved":
            rows = self.fleet.unresolved_buses()
            if not rows:
                return
            self.unres_sync(rows)
            b = rows[self.unres_i]
            la, lo = b.lat, b.lon
        elif self.sel in self.fleet.buses:
            la, lo = self.fleet.buses[self.sel].lat, self.fleet.buses[self.sel].lon
        else:
            la, lo = self.clat, self.clon
        self.open_url(maps_url(la, lo))

    def nearest_stop(self, lat, lon):
        st = self.static
        d = (st.stop_lat - lat) ** 2 + ((st.stop_lon - lon) * math.cos(math.radians(lat))) ** 2
        return st.stop_ids[int(np.argmin(d))] if len(d) else None

    def next_stop_of(self, b):
        a = self.fleet.assignment(b)
        if not a:
            self.msg = "this bus is not matched to a route pattern"; return None
        k = int(np.searchsorted(a.pat.cum, a.prog - 1))
        return a.pat.stop_ids[min(k, len(a.pat.stop_ids) - 1)]

    @staticmethod
    def _rk(r):
        return (r["bus"].key, r["route"], r["to"])

    def board_sync(self, rows):
        """Keep the highlight on the same bus when the live list changes."""
        keys = [self._rk(r) for r in rows]
        if self.board_key in keys:
            self.board_i = keys.index(self.board_key)
        self.board_i = max(0, min(self.board_i, len(rows) - 1)) if rows else 0
        self.board_key = self._rk(rows[self.board_i]) if rows else None

    def open_board(self, sid):
        if sid:
            self.stop, self.board_i, self.mode = sid, 0, "board"
            self.board_key = None; self.board_scroll = 0
            _, la, lo = self.static.stops[sid]
            self.clat, self.clon = la, lo

    def search_buses(self, q, n=15):
        """Find buses by number plate: the whole plate, or just its last digits (spaces, dashes and case do not matter)."""
        norm = lambda t: re.sub(r"[^A-Z0-9]", "", str(t).upper())
        qn = norm(q)
        if not qn:
            return []
        exact, ends, inside = [], [], []
        for key in self.fleet.buses:
            kn = norm(key)
            if kn == qn: exact.append(key)
            elif kn.endswith(qn): ends.append(key)
            elif qn in kn: inside.append(key)
        return (exact + sorted(ends) + sorted(inside))[:n]

    def select_bus(self, key):
        """Select a bus found by the search: centre the map on it, so the bus panel at the bottom shows its info."""
        b = self.fleet.buses.get(key)
        self.mode = "map"
        if not b:
            self.msg = f"{key} is no longer in the feed"
            return
        self.sel = key
        self.clat, self.clon = b.lat, b.lon
        self.z = min(self.z, 3)                              # zoom in to at least 100 m per column
        if self.route and b.route_id != self.route:
            self.route = None                                # the route filter would hide the other buses around it
        self.msg = f"showing bus {key}"

    def key_search(self, k):
        s = self.search
        if k == 27:
            self.mode = "map"
        elif k in (curses.KEY_BACKSPACE, 127, 8):
            s["q"] = s["q"][:-1]
        elif k == curses.KEY_DOWN:
            s["i"] = min(s["i"] + 1, max(0, len(s["res"]) - 1))
        elif k == curses.KEY_UP:
            s["i"] = max(0, s["i"] - 1)
        elif k in (ord("\n"), curses.KEY_ENTER):
            if s["kind"] == "route" and not s["q"]:
                self.route = None; self.mode = "map"; return
            if s["res"]:
                pick = s["res"][min(s["i"], len(s["res"]) - 1)]
                if s["kind"] == "bus":
                    self.select_bus(pick)
                elif s["kind"] == "stop":
                    self.open_board(pick)
                else:
                    self.route = pick; self.mode = "map"
                    pats = self.static.patterns.get(pick, [])
                    if pats:
                        self.clat, self.clon = pats[0].lat0, pats[0].lon0
                        self.z = max(self.z, 5)
        elif 32 <= k < 127:
            s["q"] += chr(k); s["i"] = 0
        if s["kind"] == "bus":
            s["res"] = self.search_buses(s["q"])
        elif s["kind"] == "stop":
            s["res"] = self.static.search_stops(s["q"]) if s["q"] else []
        else:
            s["res"] = self.static.search_routes(s["q"]) if s["q"] else []

    # ---------- drawing ----------
    def draw(self, scr):
        scr.clear()
        H, W, mh = self.view(scr)
        if self.mode == "search": self.draw_search(scr, H, W)
        elif self.mode == "board": self.draw_board(scr, H, W)
        elif self.mode == "raw": self.draw_raw(scr, H, W)
        elif self.mode == "fields": self.draw_fields(scr, H, W)
        elif self.mode == "unresolved": self.draw_unresolved(scr, H, W)
        elif self.mode == "help": self.draw_help(scr, H, W)
        else: self.draw_map(scr, H, W, mh)
        scr.refresh()

    def header(self, scr, W, extra=""):
        f = self.fleet
        age = "-" if not f.last_ok else f"{time.time() - f.last_ok:.0f}s"
        txt = f" Delhi Live Bus Explorer [{f.source_label}] | buses {len(f.buses)} | updated {age} ago | zoom {ZOOMS[self.z]} m/col"
        if f.bad_snaps: txt += f" | empty feeds ignored: {f.bad_snaps}"
        txt += f" | ETA {f.eta_mode}" + (f" + AI ({f.ai_state})" if f.ai is not None and f.ai_state else "")
        if self.route: txt += f" | route {self.static.label(self.route)}"
        txt += extra
        scr.put(0, 0, txt.ljust(W), "hdr")

    def footer(self, scr, H, text):
        err = self.fleet.last_err or self.fleet.ai_err
        scr.put(H - 1, 0, (f" ERROR: {err}" if err else " " + text)[: 400], "warn" if err else "dim")

    def draw_map(self, scr, H, W, mh):
        self.header(scr, W)
        mpc = ZOOMS[self.z]
        # route overlay
        if self.route:
            for p in self.static.patterns.get(self.route, []):
                for i in range(len(p.lseg)):
                    n = max(1, min(300, int(p.lseg[i] / max(mpc * 0.7, 1))))
                    for j in range(n + 1):
                        t = j / n
                        r, c = self.tocell(p.llat[i] + (p.llat[i + 1] - p.llat[i]) * t, p.llon[i] + (p.llon[i + 1] - p.llon[i]) * t, W, mh)
                        if 1 <= r <= mh and 0 <= c < W: scr.put(r, c, ".", "dim")
                for la, lo in zip(p.lat, p.lon):
                    r, c = self.tocell(la, lo, W, mh)
                    if 1 <= r <= mh and 0 <= c < W: scr.put(r, c, "+", "dim")
        # stops
        if mpc <= 200:
            st = self.static
            span_lat = mh * mpc * 2 / 110540.0 / 2 + 0.002
            span_lon = W * mpc / (111320.0 * math.cos(math.radians(self.clat))) / 2 + 0.002
            idx = np.where((abs(st.stop_lat - self.clat) < span_lat) & (abs(st.stop_lon - self.clon) < span_lon))[0]
            for i in idx[:1500]:
                r, c = self.tocell(st.stop_lat[i], st.stop_lon[i], W, mh)
                if 1 <= r <= mh and 0 <= c < W:
                    scr.put(r, c, ".", "dim")
                    if mpc <= 50 and len(idx) < 60:
                        scr.put(r, c + 2, str(st.stops[st.stop_ids[i]][0])[:16], "dim")
        # buses
        vis = self.visible_buses(W, mh)
        if mpc >= 400:
            cells = defaultdict(list)
            for b, r, c in vis:
                cells[(r, c)].append(b)
            for (r, c), bl in cells.items():
                n = len(bl)
                scr.put(r, c, "*" if n == 1 else (str(n) if n < 10 else "#"), self.style_for(bl[0].route_id) if n == 1 else "bold")
        else:
            used = set()
            order = sorted(vis, key=lambda t: (t[1] - mh / 2) ** 2 + ((t[2] - W / 2) / 2) ** 2)
            for b, r, c in order:
                if b.key == self.sel: continue
                lab = self.static.label(b.route_id) if b.route_id else (str(b.row.get("trip.route_id") or "?"))
                lab = lab[:6]
                text = f"({lab})"
                c0 = c - len(text) // 2
                cells_needed = {(r, x) for x in range(c0 - 1, c0 + len(text) + 1)}
                style = "dim" if self.age(b) > STALE_S else self.style_for(b.route_id)
                if not (cells_needed & used) and c0 >= 0 and c0 + len(text) < W:
                    scr.put(r, c0, text, style); used |= cells_needed
                elif (r, c) not in used:
                    scr.put(r, c, "o", style); used.add((r, c))
        # selected bus
        if self.sel in self.fleet.buses:
            b = self.fleet.buses[self.sel]
            r, c = self.tocell(b.lat, b.lon, W, mh)
            lab = self.static.label(b.route_id) if b.route_id else "?"
            if 1 <= r <= mh and 0 <= c < W:
                scr.put(r, max(0, c - (len(lab) + 2) // 2), f"[{lab}]", "rev")
        # crosshair
        scr.put(1 + mh // 2, W // 2, "+", "bold")
        self.draw_panel(scr, H, W, mh, vis)
        self.footer(scr, H, self.msg or "arrows pan | +/- zoom | b next bus | Enter bus fields | s stop board | / find stop | v find bus | r route | x clear | i fields | g Google Maps | ? help | q quit")

    def next_etas(self, b, a, n=3):
        """ETAs of the next stops of a bus: [(stop name, seconds, source, share of sections with data or None, (low, high) seconds or None)].
        source "AI" = AI ETA with its 10-90% range (only the next 6 stops, only when the AI engine is warm); the others are the old ETAs."""
        f = self.fleet
        k = min(int(np.searchsorted(a.pat.cum, a.prog - 1)), len(a.pat.names) - 1)
        v, src = f.speed(b)
        out = []
        for kk in range(k, min(k + n, len(a.pat.names))):
            ai = f.ai_get(b, a.pat.stop_ids[kk]) if f.ai is not None else None
            if ai is not None:
                out.append((a.pat.names[kk], ai[0], "AI", None, (ai[1], ai[2])))
                continue
            hh = f.eta_hist(a.pat, a.prog, kk, f.age(b)) if f.eta_mode == "history" else None
            if hh is not None:
                out.append((a.pat.names[kk], hh[0], "history", hh[1], None))
            else:
                d = max(0, a.pat.cum[kk] - a.prog)
                out.append((a.pat.names[kk], max(0.0, d / v + DWELL_S * max(0, kk - k) - f.age(b)), src, None, None))
        return out

    @staticmethod
    def fmt_range(lo, hi):
        """10-90% range in whole minutes, e.g. '6-9'. Under one minute at the top it shows '<1'."""
        return "<1" if hi < 60 else f"{lo / 60:.0f}-{hi / 60:.0f}"

    def speed_text(self, b):
        """reported + calculated speed (Transport Stack), or calculated only (OTD)."""
        calc, real = self.fleet.speed_calc(b), self.fleet.speed_real(b)
        c = "-" if calc is None else f"{calc * 3.6:.0f} km/h"
        if self.fleet.source_name == "otd":
            return f"speed (calculated) {c}"
        r = "-" if real is None else f"{real * 3.6:.0f} km/h"
        return f"speed: reported {r} | calculated {c}"

    def draw_panel(self, scr, H, W, mh, vis):
        top = mh + 1
        scr.put(top, 0, "-" * W, "dim")
        f = self.fleet
        if self.sel in f.buses:
            b = f.buses[self.sel]
            a = f.assignment(b)
            v, src = f.speed(b)
            rid = self.static.label(b.route_id) if b.route_id else "unknown"
            head = f"BUS {b.key}   route {rid}" + (f"  ->  {a.pat.headsign}" if a else "")
            scr.put(top + 1, 1, head, "bold")
            scr.link(top + 1, len(head) + 4, "[open in Google Maps]", maps_url(b.lat, b.lon))
            brg = f"   bearing {fmt0(b.row.get('position.bearing'))}" if b.row.get("position.bearing") is not None else ""
            nxt = self.next_etas(b, a) if a else []
            if nxt and nxt[0][2] == "AI":
                eta_txt = "ETA by AI (range = 10-90%)"
            elif nxt and nxt[0][2] == "history":
                cov = min(x[3] for x in nxt if x[3] is not None)
                eta_txt = f"ETA from history ({100 * cov:.0f}% of the next sections have data)"
            else:
                eta_txt = f"ETA uses {v * 3.6:.0f} km/h ({src})"
            scr.put(top + 2, 1, f"pos {b.lat:.5f}, {b.lon:.5f}   {self.speed_text(b)}   {eta_txt}{brg}   ping age {self.age(b):.0f}s")
            if a:
                warn = "   OFF-ROUTE" if a.perp > OFF_ROUTE_M else ""
                scr.put(top + 3, 1, f"progress {100 * a.prog / max(a.pat.total, 1):.0f}% of route   {a.perp:.0f} m from route line   direction by: {a.conf}{warn}", "warn" if warn else "n")
                scr.put(top + 4, 1, "next stops:", "dim")
                x = 13
                nw = max(10, min(36, (W - 13) // max(1, len(nxt)) - 17))      # stop name length: 18 at 120 columns, more on a wider terminal, less on a narrow one
                for nm, eta, _, _, rg in nxt:
                    t = f"{nm[:nw]} {'due' if eta < 45 else f'{eta / 60:.0f}min'}" + (f" ({self.fmt_range(*rg)})" if rg else "") + "  "
                    scr.put(top + 4, x, t); x += len(t)
            else:
                scr.put(top + 3, 1, "not matched to a static route/trip (route_id or trip_id missing or not in GTFS)", "warn")
            scr.put(top + 5, 1, f"trip_id {b.row.get('trip.trip_id', '-')}   route_id {b.row.get('trip.route_id', '-')}   (Enter = all fields, S = stop board for next stop)", "dim")
        else:
            cnt = Counter(self.static.label(b.route_id) if b.route_id else "?" for b, _, _ in vis)
            scr.put(top + 1, 1, f"{len(vis)} buses in view. Routes: " + "  ".join(f"{k}({v})" for k, v in cnt.most_common(14)))
            unk = sum(1 for b, _, _ in vis if not b.route_id)
            if unk: scr.put(top + 2, 1, f"{unk} of them cannot be matched to a route (see 'i' for ID match rates)", "warn")
            scr.put(top + 3, 1, "Press b to select the bus nearest the centre (+), s for the nearest stop's board.", "dim")

    def draw_board(self, scr, H, W):
        sid = self.stop
        name, la, lo = self.static.stops[sid]
        self.header(scr, W, f" | STOP BOARD")
        routes = sorted({self.static.label(p.route_id) for p, _ in self.static.stop_routes.get(sid, [])})
        head = f"{name}   (stop {sid})   {la:.5f}, {lo:.5f}"
        scr.put(2, 1, head, "bold")
        scr.link(2, len(head) + 4, "[open in Google Maps]", maps_url(la, lo))
        scr.put(3, 1, f"{len(routes)} routes serve this stop: " + " ".join(routes[:40]), "dim")
        has_real = self.fleet.source_name != "otd"
        alt_name = "SPD ETA" if self.fleet.eta_mode == "history" else "HIST ETA"
        use_ai = self.fleet.ai is not None
        if use_ai:
            alt_name = "OTHER"
        RW, TW = board_widths(W, has_real, use_ai)       # width of the ROUTE and TOWARDS columns: grows or shrinks with the terminal width (text longer than this is cut)
        rng_head = f"{'RANGE min':>10}" if use_ai else ""
        scr.put(5, 1, f"{'ROUTE':<{RW}}{'TOWARDS':<{TW}}{'ETA':>8}{rng_head}{alt_name:>9}{'DIST':>9}" + (f"{'REAL':>7}" if has_real else "") + f"{'CALC':>7}  {'ETA USES':<10}{'VEHICLE':<14}{'DIR':<8}", "rev")
        scr.put(4, 1, "speeds in km/h:  REAL = reported by the feed" + (" | " if has_real else "") + "CALC = worked out from the bus's last positions | ETA USES = which one the ETA used" if has_real else "speeds in km/h:  CALC = worked out from the bus's last positions | ETA USES = how the ETA speed was found", "dim")
        rows = self.fleet.stop_board(sid)
        if not rows:
            scr.put(7, 1, "No tracked bus is approaching this stop right now (or buses cannot be matched to routes).", "warn")
        n_total = len(rows)
        self.board_sync(rows)
        nl = wrap_notes(self.board_notes(use_ai), W)     # explanation lines under the table (1-4 lines, depending on the width)
        vis_h = max(1, H - 8 - len(nl))
        if self.board_i < self.board_scroll:
            self.board_scroll = self.board_i
        elif self.board_i >= self.board_scroll + vis_h:
            self.board_scroll = self.board_i - vis_h + 1
        self.board_scroll = max(0, min(self.board_scroll, max(0, n_total - vis_h)))
        for i, r in enumerate(rows[self.board_scroll: self.board_scroll + vis_h]):
            idx = self.board_scroll + i
            eta = r["eta_s"]
            e = "due" if eta < 45 else f"{eta / 60:.0f} min"
            f1 = lambda x: "-" if x is None else f"{x:.0f}"
            al = "-" if r["alt"] is None else ("due" if r["alt"] < 45 else f"{r['alt'] / 60:.0f} min")
            rg = (f"{self.fmt_range(*r['rng']) if r['rng'] else '-':>10}") if use_ai else ""
            line = (f"{str(r['route'])[:RW - 2]:<{RW}}{str(r['to'])[:TW - 2]:<{TW}}{e:>8}{rg}{al:>9}{r['dist']:>8.0f}m" + (f"{f1(r['real']):>7}" if has_real else "")
                    + f"{f1(r['calc']):>7}  {r['src']:<10}{r['bus'].key:<14}{r['conf']:<8}")
            scr.put(6 + i, 1, line, "rev" if idx == self.board_i else self.style_for(r["route"]))
        if n_total:
            scr.put(H - 2 - len(nl), 1, f"Showing {self.board_scroll + 1}-{min(n_total, self.board_scroll + vis_h)} of {n_total} entries (updates live)", "bold")
        for i, t in enumerate(nl):
            scr.put(H - 1 - len(nl) + i, 1, t, "dim")
        self.footer(scr, H, "Up/Down/PgUp/PgDn choose bus | Enter show on map | m centre map on stop | g Google Maps | f refresh | Esc back")

    def board_notes(self, use_ai):
        """Explanation shown under the stop board (one paragraph; wrap_notes cuts it to the terminal width)."""
        f = self.fleet
        if use_ai:
            return ("AI = machine-learning ETA (next 6 stops). RANGE = 10-90%: about 8 of 10 buses arrive inside it. "
                    "OTHER = the other estimate (history ETA on AI rows; on the other rows, the speed or history ETA that is not shown in ETA). "
                    "No AI on a row = the stop is more than 6 stops away, or the AI is still warming up (a few minutes): the normal ETA is used.")
        if f.eta_mode == "history":
            return ("ETA (history) = typical past travel times of the stops still ahead of the bus, counted from its live position, minus the age of its last ping. "
                    "SPD ETA = the old speed-based estimate. hist* = few sections have data.")
        return ("ETA = remaining distance along the route / current speed + 12 s per stop - age of the last ping."
                + (" HIST ETA = from typical past travel times." if f.hist is not None else ""))

    def draw_unresolved(self, scr, H, W):
        self.header(scr, W, " | UNRESOLVED BUSES")
        rows = self.fleet.unresolved_buses()
        n_total = len(rows)
        with_rid = [b for b in rows if b.row.get("trip.route_id") not in (None, "")]
        no_rid = n_total - len(with_rid)
        head = f"Unresolved buses: {n_total}   (unmatched route_id: {len(with_rid)}, missing route_id: {no_rid})"
        scr.put(2, 1, head, "bold")
        self.unres_sync(rows)
        if rows:
            sel_b = rows[self.unres_i]
            scr.link(2, len(head) + 4, "[open in Google Maps]", maps_url(sel_b.lat, sel_b.lon))
        rcnt = Counter(str(b.row.get("trip.route_id")).strip() for b in with_rid)
        if rcnt:
            top_r = "  ".join(f"{k}({v})" for k, v in rcnt.most_common(18))
            scr.put(3, 1, f"Unmatched route_ids in feed ({len(rcnt)} distinct): {top_r}", "dim")
        else:
            scr.put(3, 1, "No unmatched route_id strings in the current snapshot.", "dim")
        has_real = self.fleet.source_name != "otd"
        scr.put(4, 1, "Live list of buses whose route_id and trip_id are not in your static GTFS routes.txt / trips.txt. Speeds in km/h.", "dim")
        VW, RW, TW, SW, CW, PW = 14, 14, 24, 11, 12, 21
        scr.put(5, 1, f"{'VEHICLE':<{VW}}{'RAW ROUTE_ID':<{RW}}{'RAW TRIP_ID':<{TW}}{'START':<{SW}}{'SCHEDULE':<{CW}}{'POSITION':<{PW}}"
                      + (f"{'REAL':>7}" if has_real else "") + f"{'CALC':>7}{'AGE':>8}", "rev")
        if not rows:
            scr.put(7, 1, "All buses in the feed are currently resolved to static GTFS routes!", "ok")
        else:
            vis_h = max(1, H - 9)
            if self.unres_i < self.scroll:
                self.scroll = self.unres_i
            elif self.unres_i >= self.scroll + vis_h:
                self.scroll = self.unres_i - vis_h + 1
            self.scroll = max(0, min(self.scroll, max(0, n_total - vis_h)))
            f1 = lambda x: "-" if x is None else f"{x:.0f}"
            for i, b in enumerate(rows[self.scroll: self.scroll + vis_h]):
                idx = self.scroll + i
                raw_rid = str(b.row.get("trip.route_id") or "-").strip() or "-"
                raw_tid = str(b.row.get("trip.trip_id") or "-").strip() or "-"
                st_time = str(b.row.get("trip.start_time") or "-").strip() or "-"
                sched = str(b.row.get("trip.schedule_relationship") or "-").strip() or "-"
                pos = f"{b.lat:.5f},{b.lon:.5f}"
                real_kmh = self.fleet._kmh(self.fleet.speed_real(b))
                calc_kmh = self.fleet._kmh(self.fleet.speed_calc(b))
                age_s = self.age(b)
                line = (f"{b.key[:VW - 1]:<{VW}}{raw_rid[:RW - 1]:<{RW}}{raw_tid[:TW - 1]:<{TW}}"
                        f"{st_time[:SW - 1]:<{SW}}{sched[:CW - 1]:<{CW}}{pos:<{PW}}"
                        + (f"{f1(real_kmh):>7}" if has_real else "")
                        + f"{f1(calc_kmh):>7}{f'{age_s:.0f}s':>8}")
                if idx == self.unres_i:
                    style = "rev"
                elif age_s > STALE_S:
                    style = "dim"
                elif raw_rid != "-":
                    style = self.style_for(raw_rid)
                else:
                    style = "warn"
                scr.put(6 + i, 1, line, style)
            scr.put(H - 3, 1, f"Showing {self.scroll + 1}-{min(n_total, self.scroll + vis_h)} of {n_total} unresolved buses (updates live). Press Enter to locate the selected bus on the map.", "dim")
        self.footer(scr, H, "Up/Down/PgUp/PgDn choose bus | Enter locate on map | g Google Maps | f refresh | i/Esc back to fields | q map")

    def draw_search(self, scr, H, W):
        s = self.search
        self.header(scr, W, " | SEARCH")
        title = {"stop": "Find stop (name or id)", "bus": "Find bus by number plate (whole plate or last digits, e.g. 5635)"}.get(s["kind"], "Route filter (number; empty + Enter clears)")
        scr.put(2, 1, f"{title}: {s['q']}_", "bold")
        if s["kind"] == "bus" and s["q"] and not s["res"]:
            scr.put(4, 2, f"No bus with '{s['q']}' in its number is in the feed right now (it may be off duty or not sending GPS).", "warn")
        for i, pick in enumerate(s["res"][: H - 6]):
            if s["kind"] == "bus":
                b = self.fleet.buses.get(pick)
                rid = (self.static.label(b.route_id) if b.route_id else "route unknown") if b else "-"
                txt = f"{pick:<14} route {rid:<14}" + (f"{b.lat:.4f}, {b.lon:.4f}   ping {self.age(b):.0f}s ago" + ("  (stale)" if self.age(b) > STALE_S else "") if b else "")
            elif s["kind"] == "stop":
                nm, la, lo = self.static.stops[pick]
                txt = f"{nm}  (id {pick})  {la:.4f}, {lo:.4f}"
            else:
                txt = f"{self.static.label(pick)}   (route_id {pick})   {len(self.static.patterns.get(pick, []))} patterns"
            scr.put(4 + i, 2, ("> " if i == s["i"] else "  ") + txt, "rev" if i == s["i"] else "n")
        self.footer(scr, H, "type to search | Up/Down choose | Enter select | Esc cancel")

    def draw_raw(self, scr, H, W):
        self.header(scr, W, " | BUS FIELDS")
        b = self.fleet.buses.get(self.sel)
        if not b:
            scr.put(2, 1, "bus no longer in feed"); return
        a = self.fleet.assignment(b); v, src = self.fleet.speed(b)
        scr.put(1, 1, f"position {b.lat:.5f}, {b.lon:.5f}", "bold")
        scr.link(1, 32, "[open in Google Maps]", maps_url(b.lat, b.lon))
        lines = [(f"-- raw fields from the {self.fleet.source_label} feed --", "bold")] + [(f"{k:<32} {val}", "n") for k, val in sorted(b.row.items())]
        lines += [("", "n"), ("-- derived by this app --", "bold"),
                  (f"{'route (resolved)':<32} {self.static.label(b.route_id) if b.route_id else 'NOT RESOLVED'}", "n"),
                  (f"{'speed reported by the feed':<32} " + ("not used (OTD always sends 0)" if self.fleet.source_name == "otd" else ("-" if self.fleet.speed_real(b) is None else f"{self.fleet.speed_real(b) * 3.6:.1f} km/h ({self.fleet.speed_real(b):.2f} m/s)")), "n"),
                  (f"{'speed calculated from positions':<32} " + ("- (needs an older ping 20-180 s back)" if self.fleet.speed_calc(b) is None else f"{self.fleet.speed_calc(b) * 3.6:.1f} km/h"), "n"),
                  (f"{'speed used for ETA':<32} {v * 3.6:.1f} km/h ({src})", "n"),
                  (f"{'ping age':<32} {self.age(b):.0f} s", "n"),
                  (f"{'positions remembered':<32} {len(b.hist)}", "n")]
        if a:
            lines += [(f"{'pattern direction / headsign':<32} {a.pat.direction} / {a.pat.headsign}", "n"),
                      (f"{'distance from route line':<32} {a.perp:.0f} m", "n"),
                      (f"{'progress along route':<32} {a.prog:.0f} m of {a.pat.total:.0f} m", "n"),
                      (f"{'direction decided by':<32} {a.conf}", "n")]
        self.scroll = min(self.scroll, max(0, len(lines) - (H - 3)))
        for i, (t, st) in enumerate(lines[self.scroll: self.scroll + H - 3]):
            scr.put(2 + i, 1, t, st)
        self.footer(scr, H, "Up/Down scroll | g Google Maps | Esc back")

    def feed_census(self):
        rows = self.fleet.rows
        n = len(rows) or 1
        present, zero, num, ex = Counter(), Counter(), Counter(), {}
        for r in rows:
            for k, v in r.items():
                present[k] += 1; ex.setdefault(k, v)
                x = to_float(v)
                if x is not None: num[k] += 1; zero[k] += (x == 0)
        return n, present, zero, num, ex

    def draw_fields(self, scr, H, W):
        self.header(scr, W, " | FEED FIELDS")
        n, present, zero, num, ex = self.feed_census()
        buses = list(self.fleet.buses.values())
        with_trip = [b for b in buses if b.row.get("trip.trip_id") not in (None, "")]
        trip_ok = sum(1 for b in with_trip if str(b.row["trip.trip_id"]) in self.static.trip_info)
        with_route = [b for b in buses if b.row.get("trip.route_id") not in (None, "")]
        route_ok = sum(1 for b in with_route if b.route_ok)
        resolved = sum(1 for b in buses if b.route_id)
        unresolved = len(buses) - resolved
        stale = sum(1 for b in buses if self.age(b) > STALE_S)
        lines = [(f"vehicles in latest snapshot: {len(self.fleet.rows)}   usable (valid position): {len(buses)}   stale (> {STALE_S}s): {stale}", "bold"),
                 (f"trip_id present: {len(with_trip)}  found in static trips.txt: {trip_ok} ({100 * trip_ok / max(1, len(with_trip)):.0f}%)", "warn" if with_trip and trip_ok / len(with_trip) < .5 else "n"),
                 (f"route_id present: {len(with_route)}  matched to static routes: {route_ok} ({100 * route_ok / max(1, len(with_route)):.0f}%)", "n"),
                 (f"buses resolved to a route (by either ID): {resolved} of {len(buses)}   (unresolved: {unresolved} -> press 'u' for live table)", "warn" if unresolved else "n"), ("", "n"),
                 (f"{'FIELD':<34}{'PRESENT':>9}{'ZERO':>8}   EXAMPLE", "rev")]
        for k in sorted(present):
            z = f"{100 * zero[k] / num[k]:.0f}%" if num[k] else "-"
            lines.append((f"{k:<34}{100 * present[k] / n:>8.0f}%{z:>8}   {str(ex[k])[:40]}", "n"))
        self.scroll = min(self.scroll, max(0, len(lines) - (H - 3)))
        for i, (t, st) in enumerate(lines[self.scroll: self.scroll + H - 3]):
            scr.put(2 + i, 1, t, st)
        self.footer(scr, H, f"Up/Down scroll | u unresolved buses ({unresolved}) | f refresh | Esc back   (do trip IDs match? is speed all zero?)")

    def draw_help(self, scr, H, W):
        self.header(scr, W, " | HELP")
        txt = ["MAP", "  arrows / hjkl   pan            + / -   zoom in / out        0   back to Connaught Place",
               "  b   select next bus near centre (+)     B  deselect       Enter  all fields of selected bus",
               "  s   stop board of the stop nearest the centre             S  board for the selected bus's next stop",
               "  /   search a stop by name/id      r   show only one route (also draws its line and stops)     x  clear",
               "  v   find a bus by its number plate: type the whole plate or only the last digits (for example 5635); Enter selects it",
               "  i   what fields does the feed fill, do IDs match (press u inside 'i' to list unresolved buses)   f  refresh now   q  quit",
               "  g   open the selected bus / stop / map centre in Google Maps (default browser). Or click the underlined [open in Google Maps].", "",
               "BUBBLES  (534) = bus on route 534.  o = bus whose label did not fit.  At far zoom: * one bus, 2..9 / # = many buses.",
               "         [534] highlighted = selected bus.   + in the middle = map centre.   . = bus stop (zoom in to see)", "",
               "STOP BOARD  upcoming buses sorted by ETA. Default ETA = typical past travel times of the stops ahead, from the bus's live position (history, needs",
               "  data/eta_table.csv.gz made by build_eta_table.py); SPD ETA = distance / speed. --eta speed switches back. Direction 'by' tells how the app",
               "  decided the bus direction: trip (trip_id matched), bearing, history (it moved that way), nearest, guess.",
               "  AI ETA (needs the models/ folder; --no-ai switches it off): shown for the next 6 stops of a bus as 'ETA' with a 10-90% RANGE; ETA USES = AI. OTHER column = history ETA.",
               "  After starting the app the AI needs a few minutes of live data (100 stop-to-stop events; the header shows the count); until then the normal ETA is used.", "",
               "Dim bubbles = no ping for more than 5 minutes.", "",
               "SPEED  REAL = speed reported by the feed (Delhi Transport Stack only; OTD always sends 0).  CALC = distance between the bus's recent positions / time (a 20-180 s average).",
               "       The speed ETA uses REAL by default (CALC when the feed has no speed), clipped to 7-50 km/h. Use --eta-speed calculated to use CALC instead.",
               "FEED   default = Delhi Transport Stack.  --using-otd = OTD as the main feed (calculated speed only).  Only ONE feed is called per refresh; the other one is a fallback",
               "       after 2 problems in a row (--no-fallback turns this off). Transport Stack pings are about 10 s older than OTD."]
        for i, t in enumerate(txt):
            scr.put(2 + i, 1, t)
        self.footer(scr, H, "any key: back")


def fetch_loop(source, fleet, app, interval):
    mark = getattr(source, "mark", lambda ok: None)
    while not app.quit:
        try:
            rows, hts = source.fetch()
            prev = len(fleet.rows)
            if not rows or (prev >= 200 and len(rows) < 0.2 * prev):
                # The server sometimes answers with an empty or tiny file. Keep the last good data
                # instead of wiping the map (this was the "0 buses" blank screen).
                fleet.bad_snaps += 1
                fleet.last_ok = fleet.last_ok or time.time()
                app.msg = f"Feed sent only {len(rows)} vehicles (before: {prev}). Kept the old data."
                mark(False)
            else:
                fleet.update(rows, hts)
                fleet.ai_step()                      # AI engine: new pings -> arrivals, recent-buses numbers, predictions (never stops the loop)
                app.msg = ""
                mark(True)
        except Exception as e:
            fleet.last_err = redact(f"{type(e).__name__}: {e}")[:200]
            mark(False)
        if getattr(source, "just_switched", False):
            source.just_switched = False
            app.msg = source.note
            app.force.set()                            # try the other feed right away
        app.force.wait(timeout=max(10, interval))
        app.force.clear()


def run(stdscr, app, source, interval):
    scr = CursesScreen(stdscr)
    threading.Thread(target=fetch_loop, args=(source, app.fleet, app, interval), daemon=True).start()
    while not app.quit:
        app.draw(scr)
        app.on_key(scr.getkey(), scr)


def load_ai(models_dir, gtfs_dir):
    """The AI ETA engine (live_eta.py + the files of train_eta_v2.py), or None with a clear note if something is missing. The explorer then works as before."""
    md = Path(models_dir)
    if not (md / "eta_v2_models.pkl").exists() or not (md / "eta_v2_tables.pkl").exists():
        print(f"Note: AI ETA is off because {md}/eta_v2_models.pkl or eta_v2_tables.pkl was not found (make them with: uv run python eta/train_eta_v2.py). Using history ETA.")
        time.sleep(1.5); return None
    try:
        if eta_folder() not in sys.path:
            sys.path.insert(0, eta_folder())                                         # live_eta.py and the scripts it uses are in the eta/ folder
        import live_eta
        t0 = time.time()
        eng = live_eta.LiveETA.load(models_dir=str(md), gtfs_dir=gtfs_dir)
    except (ImportError, SystemExit, Exception) as e:
        print(f"Note: AI ETA is off ({type(e).__name__}: {e}). Using history ETA.")
        time.sleep(2.0); return None
    print(f"AI ETA loaded in {time.time() - t0:.0f} s. It needs a few minutes of live data after the start (100 stop-to-stop events) before it shows numbers (use --no-ai to switch it off).")
    time.sleep(1.5)
    return eng


def main():
    ap = argparse.ArgumentParser(description="Delhi live bus explorer")
    ap.add_argument("--demo", action="store_true", help="use fake buses (no keys, no GTFS files needed)")
    ap.add_argument("--using-otd", action="store_true", help="use the OTD Delhi feed as the main feed instead of Delhi Transport Stack (calculated speed only)")
    ap.add_argument("--no-fallback", action="store_true", help="never switch to the other feed, even if the main feed has problems")
    ap.add_argument("--eta", choices=["history", "speed"], default="history", help="ETA method: history = typical past travel times (default, needs the table), speed = distance / speed")
    ap.add_argument("--eta-table", default=ETA_TABLE, help="table made by build_eta_table.py")
    ap.add_argument("--eta-speed", choices=["reported", "calculated"], default="reported", help="which speed the ETA uses (default: reported, calculated when the feed has none)")
    ap.add_argument("--no-shapes", action="store_true", help="draw routes and measure distances along straight lines between stops (old behaviour) instead of the road shape from shapes.txt")
    ap.add_argument("--no-ai", action="store_true", help="do not use the AI ETA (history / speed ETA only). Default: AI ETA is on when the models folder exists")
    ap.add_argument("--models", default=MODELS_DIR, help="folder with the AI ETA files made by train_eta_v2.py")
    ap.add_argument("--gtfs", default=GTFS_DIR)
    ap.add_argument("--refresh", type=int, default=REFRESH_SECONDS)
    a = ap.parse_args()
    keys = {"otd": OTD_API_KEY, "tstack": TSTACK_API_KEY}
    name = "otd" if a.using_otd else "tstack"
    label = LABEL[name] + (" demo" if a.demo else "")
    fleet = None
    if a.demo:
        static = demo_static(); source = DemoSource(static, with_speed=not a.using_otd)
        fleet = Fleet(static, name, label, a.eta_speed, HistTable.demo(static), a.eta)
    else:
        if not key_ok(keys[name]):
            var = "OTD_API_KEY" if a.using_otd else "TSTACK_API_KEY"
            raise SystemExit(f"No {LABEL[name]} API key found. Copy .env.example to .env and put your key in {var} (README, step 5)." + ("" if a.using_otd else "  (To use the OTD feed instead, run with --using-otd.)"))
        other = "tstack" if a.using_otd else "otd"
        use_fb = (not a.no_fallback) and key_ok(keys[other])
        static = load_static(a.gtfs, use_shapes=not a.no_shapes)
        hist = None
        if Path(a.eta_table).exists():
            hist = HistTable.load(a.eta_table)
            days = hist.info.get("days", [])
            print(f"ETA table loaded: {len(hist.seg):,} stop pairs on {len(hist.routes):,} route_ids" + (f", days {days[0]} .. {days[-1]}" if days else "") + f" (ETA method: {a.eta})")
            time.sleep(1.0)
        elif a.eta == "history":
            print(f"Note: {a.eta_table} not found, so the ETA uses speed. Make it with:  python eta/build_eta_table.py build")
            time.sleep(1.5)
        fleet = Fleet(static, name, label, a.eta_speed, hist, a.eta)
        if not a.no_ai:
            fleet.ai = load_ai(a.models, a.gtfs)
        source = FeedManager(name, keys, fleet, use_fb)
        if not a.no_fallback and not use_fb:
            print(f"Note: no {LABEL[other]} key pasted, so there is no fallback feed. Starting...")
            time.sleep(1.5)
    app = App(static, fleet, START_LAT, START_LON)
    curses.wrapper(run, app, source, a.refresh)


if __name__ == "__main__":
    main()
