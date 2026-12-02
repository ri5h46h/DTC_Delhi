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

print(f"\nAll {ok} checks passed.")
