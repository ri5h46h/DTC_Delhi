"""Tests for dashboard/core.py in demo mode (no keys, no GTFS files, no network).
Run from the project folder:   uv run python dashboard/test_core.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard import core  # noqa: E402

ok = 0


def check(cond, text):
    global ok
    assert cond, "FAILED: " + text
    ok += 1
    print("  ok  ", text)


d = core.Dash(demo=True)
d.start(background=False)

# ---- health / status
h = d.health()
check(h["stops"] > 50 and h["routes"] == 3 and h["demo"] and "stops" in h["network"] and h["eta_days"] == ["demo"], f"health: {h['network']}")
s = d.status()
check(s["enabled"] and s["model"]["buses_live"] > 0 and s["feed"]["snapshots"] == 1, f'status: {s["model"]["buses_live"]} buses after one refresh')
check(s["enabled"] and s["model"]["eta_model"]["state"] == "off" and not s["model"]["eta_model"]["loaded"], "status: AI is off in demo")
check(any("DEMO" in n for n in s["notes"]), "status: demo note is shown")

# ---- feed info for the top bar (source, fallback, countdown)
fd = s["feed"]
check(fd["source"] == "Transport Stack demo" and fd["fallback"] is False and fd["refresh_s"] == 15, "status: feed source, not fallback, refresh 15 s")
check(fd["next_in_s"] == 0, "status: countdown is 0 before the loop has started waiting")
d.ctl.force.set(); d.ctl.force.wait(15); d.ctl.force.clear()        # the same call fetch_loop makes after every refresh
nx = d.status()["feed"]["next_in_s"]
check(14 <= nx <= 15, f"status: countdown to the next refresh is about 15 s ({nx})")
d.fleet.source_name = "otd"; d.source.primary = "tstack"
check(d.status()["feed"]["fallback"] is True, "status: fallback is flagged when the other feed is used")
d.fleet.source_name = "tstack"; del d.source.primary

# ---- stop search
hits = d.search_stops("534 stop 3")
check(len(hits) >= 1 and "534" in hits[0]["name"] and isinstance(hits[0]["routes"], int) and hits[0]["route_labels"], f"search -> {hits[0]['name']}, routes is a number")
check(d.search_stops("zzzz nothing") == [], "search with no match -> empty list")

# ---- nearest stops
a = hits[0]
near = d.stops_near(a["lat"], a["lon"], n=5)
check(near and near[0]["stop_id"] == a["stop_id"] and near[0]["distance_m"] <= 5, "stops_near: the stop itself comes first")
check(d.stops_near(0.0, 0.0) == [], "stops_near far away -> empty list")

# ---- stop board: find a stop that has buses
best = None
for sid in list(d.static.stops)[:400]:
    b = d.stop_board(sid, max_buses=20)
    if b["buses"]:
        best = b
        break
check(best is not None, "stop board: found a stop with buses coming")
buses = best["buses"]
etas = [x["eta_s"] for x in buses]
check(etas == sorted(etas), "stop board: soonest bus first")
need = {"vehicle", "vehicle_id", "route", "route_id", "description", "headsign", "pattern", "eta_s", "eta_min", "eta_source",
        "eta_source_text", "range_s", "history_eta_s", "remaining_m", "stops_away", "lat", "lon", "ping_age_s", "standing",
        "direction_certain"}
check(all(need <= set(x) for x in buses), "stop board: every bus row has all fields")
check(all(x["stops_away"] is not None and x["stops_away"] >= 0 for x in buses), "stop board: stops_away is filled and not negative")
check(all(x["eta_source"] in ("history", "history_partial") for x in buses), "stop board: demo uses the history ETA")
check(all(x["range_s"] is None for x in buses), "stop board: no range without the AI")
check(all((x["stops_away"] == 0) == (x["remaining_m"] <= core.AT_STOP_M) for x in buses), "stops_away 0 only when at the stop")
# more distance should not mean fewer stops away on the same pattern
by_pat = {}
for x in buses:
    by_pat.setdefault(x["pattern"], []).append(x)
mono = all(sorted(v, key=lambda z: z["remaining_m"]) == sorted(v, key=lambda z: (z["stops_away"], z["remaining_m"])) for v in by_pat.values())
check(mono, "stops_away grows with distance on the same pattern")

# ---- filters
r0 = buses[0]
only = d.stop_board(best["stop"]["stop_id"], max_buses=20, route=r0["route"])
check(only["buses"] and all(x["route"] == r0["route"] for x in only["buses"]), "route filter by short name")
only2 = d.stop_board(best["stop"]["stop_id"], max_buses=20, route=r0["route_id"])
check(only2["buses"] and all(x["route_id"] == r0["route_id"] for x in only2["buses"]), "route filter by route_id")
check(d.stop_board(best["stop"]["stop_id"], max_buses=1)["buses"].__len__() == 1, "max_buses cuts the list")
try:
    d.stop_board("nope")
    check(False, "unknown stop must raise")
except core.NotFound:
    check(True, "unknown stop -> NotFound")

# ---- hackathon-shape details
check(all(isinstance(x["standing"], bool) for x in buses), "standing is true/false")
check(all(abs(x["eta_min"] - x["eta_s"] / 60) < 0.06 for x in buses), "eta_min matches eta_s")
check(s["model"]["unresolved_buses"] == 0 and s["model"]["buses_tracked"] == s["model"]["buses_live"], "status: no unresolved buses in demo")

# ---- stale buses are hidden
sid = best["stop"]["stop_id"]
n_before = len(d.stop_board(sid, max_buses=50)["buses"])
for b in d.fleet.buses.values():
    b.ts = time.time() - 400
check(len(d.stop_board(sid, max_buses=50)["buses"]) == 0 and n_before > 0, "buses with a ping older than 5 min are hidden")
d.fleet.update(d.source.fetch()[0])         # fresh data again
check(len(d.stop_board(sid, max_buses=50)["buses"]) > 0, "fresh pings bring the buses back")

# ---- AI rows (fake predictions: LightGBM cannot run here, so this only tests the plumbing)
f = d.fleet
row = d.stop_board(sid, max_buses=1)["buses"][0]
bus = f.buses[row["vehicle"]]
f.ai = object()
f.ai_time = time.time()
f.ai_pred = {(bus.key, str(bus.row.get("trip.route_id")).strip(), sid): (2, 120.0, 90.0, 170.0)}
ai_row = [x for x in d.stop_board(sid, max_buses=50)["buses"] if x["vehicle"] == row["vehicle"]][0]
check(ai_row["eta_source"] == "model" and ai_row["range_s"] is not None, "AI row: eta_source 'model' and a range")
check(ai_row["range_s"][0] <= ai_row["eta_s"] <= ai_row["range_s"][1], "AI row: ETA lies inside its range")
check(ai_row["history_eta_s"] is not None, "AI row: history ETA is kept beside it")
f.ai = None
f.ai_pred = {}

# ---- route line for the map
p = d.route_pattern(row["pattern"])
check(len(p["line"]) >= 2 and len(p["stops"]) >= 2 and p["route"] == row["route"], "route_pattern: line and stops")
try:
    d.route_pattern("bad")
    check(False, "bad pattern must raise")
except core.NotFound:
    check(True, "bad pattern -> NotFound")

# ---- traffic number (needs the AI engine, so here we only check the "not available" answers and a faked engine)
fac, ev, why = d.traffic_factor()
check(fac is None and why, f"traffic number: none without AI ({why})")
check(s["model"]["network_factor"] is None, "status: network_factor is None without AI")
class _AI:
    def status(self, now): return {"city_ratio_10min": 1.5342, "events_10min": 250}
f.ai = _AI(); f.ai_warm_min = 100
fac, ev, why = d.traffic_factor()
check(abs(fac - 1.5342) < 1e-9 and ev == 250, f"traffic number: faked engine gives x{fac} from {ev} events")
st = d.status()["model"]
check(st["network_factor"] == 1.534 and st["traffic_events"] == 250, "status: traffic number reaches the page (x1.534)")
f.ai_warm_min = 1000
check(d.traffic_factor()[0] is None, "traffic number: hidden while too few events")
f.ai = None

# ---- all buses, route view, one bus (the TUI map, "r" key and bus panel)
ab = d.all_buses()
check(ab["n_buses"] > 0 and ab["n_shown"] == ab["n_buses"] and ab["buses"][0]["vehicle"], f"all_buses: {ab['n_shown']} buses, all shown")
check({"vehicle", "lat", "lon", "route", "matched", "ping_age_s", "stale"} <= set(ab["buses"][0]), "all_buses: row fields")
one = d.all_buses("DL7")
check(0 < one["n_shown"] < ab["n_shown"] and all(b["route"] == "DL7" for b in one["buses"]), f"all_buses(route): only that route ({one['n_shown']})")
check(d.all_buses("dl 7")["n_shown"] == one["n_shown"], "all_buses: spaces and capital letters do not matter")
sr = d.search_routes("dl7")
check(sr and sr[0]["route"] == "DL7" and len(sr[0]["directions"]) == 2 and sr[0]["buses"] == one["n_shown"], "search_routes: name, 2 directions, bus count")
check(d.search_routes("zzzz") == [], "search_routes: no match gives an empty list")
rd = d.route_detail("DL7")
check(len(rd["directions"]) == 2 and rd["n_buses"] == one["n_shown"] and all(len(x["line"]) >= 2 and x["stops"] for x in rd["directions"]), "route_detail: 2 directions with line and stops, all buses")
check(rd["route_id"] == d.route_detail(rd["route_id"])["route_id"], "route_detail: route_id works as well as the name")
check(all(b["pattern"] for b in rd["buses"]) and all(0 <= b["progress_pct"] <= 100 for b in rd["buses"]), "route_detail: every bus has a direction and a progress")
pr = [b["progress_pct"] for b in rd["buses"] if b["pattern"] == rd["buses"][0]["pattern"]]
check(pr == sorted(pr), "route_detail: buses of one direction are in driving order")
bd = d.bus_detail(rd["buses"][0]["vehicle"])
check(bd["matched"] and bd["route"] == "DL7" and bd["headsign"] and bd["pattern"] in {x["pattern"] for x in rd["directions"]}, "bus_detail: route, headsign, pattern")
check(len(bd["next_stops"]) == 5 and bd["next_stops"][0]["eta_s"] <= bd["next_stops"][-1]["eta_s"], "bus_detail: 5 next stops, ETAs go up")
check(bd["from_line_m"] is not None and not bd["off_route"] and bd["direction_by"], "bus_detail: progress, distance to line, direction by")
check(bd["fields"] and all(isinstance(v, str) for v in bd["fields"].values()), "bus_detail: all feed fields as text")
for fn, what in ((lambda: d.all_buses("zzzz"), "unknown route in all_buses"), (lambda: d.bus_detail("nope"), "unknown bus"), (lambda: d.route_detail("zzz"), "unknown route")):
    try:
        fn(); check(False, what + " must raise")
    except core.NotFound:
        check(True, what + " -> NotFound")
# an unmatched bus (route not in the GTFS) must still give a panel
_b = next(iter(f.buses.values())); _rid = _b.route_id
_b.route_id = None; _b.assigned = False; _b.assign = None
ub = d.bus_detail(_b.key)
check(not ub["matched"] and ub["why_unmatched"] and ub["next_stops"] == [] and ub["fields"], "bus_detail: bus without a route still gives a panel")
check(d.all_buses()["n_unresolved"] >= 1, "all_buses: unresolved buses are counted")
_b.route_id = _rid; _b.assigned = False

# ---- bus search by plate (the 'v' key)
_k = next(iter(f.buses))
_tail = _k[-3:]
check(d.search_buses(_k)[0]["vehicle"] == _k, "search_buses: whole plate")
check(d.search_buses(_k.lower().replace("dl", "dl-"))[0]["vehicle"] == _k if _k.upper().startswith("DL") else True, "search_buses: capitals and dashes do not matter")
hits = d.search_buses(_tail)
check(_k in [x["vehicle"] for x in hits] and all(x["vehicle"].upper().endswith(_tail.upper()) or _tail.upper() in x["vehicle"].upper() for x in hits), f"search_buses: last digits '{_tail}' -> {len(hits)} bus(es)")
check(d.search_buses("zzzz9") == [] and d.search_buses("  -- ") == [], "search_buses: no match / empty gives []")
check(len(d.search_buses("1", limit=3)) <= 3, "search_buses: limit")
check({"vehicle", "route", "lat", "lon", "ping_age_s", "stale", "matched"} <= set(hits[0]), "search_buses: row fields")

# ---- stops in a map window (the stop dots when zoomed in)
_s = d.stops_near(28.61, 77.20, 1)[0]
w = d.stops_in(_s["lat"] - 0.002, _s["lon"] - 0.002, _s["lat"] + 0.002, _s["lon"] + 0.002)
check(any(x["stop_id"] == _s["stop_id"] for x in w["stops"]) and not w["truncated"], f"stops_in: window around a stop contains it ({len(w['stops'])} stops)")
check(all(_s["lat"] - 0.002 <= x["lat"] <= _s["lat"] + 0.002 for x in w["stops"]), "stops_in: only stops inside the window")
big = d.stops_in(28.0, 76.5, 29.0, 78.0, limit=5)
check(len(big["stops"]) == 5 and big["truncated"] and big["n_in_window"] > 5, "stops_in: limit keeps 5 and says truncated")
check(d.stops_in(10.0, 10.0, 10.1, 10.1)["stops"] == [], "stops_in: empty window gives []")

# ---- feed check (match rates) and unresolved buses
fc = d.feed_check()
check(fc["vehicles_in_snapshot"] == len(f.rows) and fc["usable_buses"] == len(f.buses), "feed_check: counts of vehicles and usable buses")
check(fc["resolved"] + fc["unresolved"] == fc["usable_buses"] and 0 <= fc["resolved_pct"] <= 100, "feed_check: resolved + unresolved = usable")
check(0 <= fc["trip_id"]["found"] <= fc["trip_id"]["present"] and 0 <= fc["route_id"]["found"] <= fc["route_id"]["present"], "feed_check: found <= present")
check(fc["fields"] and all({"field", "present_pct", "zero_pct", "example"} <= set(x) for x in fc["fields"]) and fc["fields"][0]["present_pct"] <= 100, "feed_check: field census rows")
check(d.unresolved_list()["n_unresolved"] == 0 and d.unresolved_list()["buses"] == [], "unresolved_list: demo has none")
# make 3 buses unresolved: two with an unknown route_id, one with no route_id at all
_bs = list(f.buses.values())[:3]
_save = [(b, b.route_id, b.route_ok, dict(b.row)) for b in _bs]
for i, b in enumerate(_bs):
    b.route_id, b.route_ok = None, False
    b.row["trip.route_id"] = "9999X" if i < 2 else ""
    b.row["trip.trip_id"] = "nope"
ul = d.unresolved_list()
check(ul["n_unresolved"] == 3 and ul["unmatched_route_id"] == 2 and ul["missing_route_id"] == 1, "unresolved_list: 2 unknown route ids + 1 without route id")
check(ul["top_unmatched_route_ids"] == [{"route_id": "9999X", "buses": 2}] and ul["distinct_unmatched_route_ids"] == 1, "unresolved_list: most common unknown route ids")
check({"vehicle", "raw_route_id", "raw_trip_id", "start_time", "schedule", "lat", "lon", "speed_calculated_kmh", "ping_age_s", "matched"} <= set(ul["buses"][0]) and ul["buses"][2]["raw_route_id"] is None, "unresolved_list: row fields")
fc2 = d.feed_check()
check(fc2["unresolved"] == fc["unresolved"] + 3 and fc2["resolved_pct"] < fc["resolved_pct"], "feed_check: unresolved buses lower the match rate")
for b, rid, rok, row in _save:
    b.route_id, b.route_ok = rid, rok
    b.row.clear(); b.row.update(row)

print(f"\nAll {ok} checks passed.")
