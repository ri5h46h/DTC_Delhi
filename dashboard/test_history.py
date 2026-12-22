"""Tests for the History tab and the route history card (dashboard/history.py and the /history/... endpoints of dashboard/app.py).
No keys, no GTFS files, no network and no web server are needed. Run from the project folder:   uv run python dashboard/test_history.py

The tables are made by the real analytics/monitor_analytics.py on a simulated service with known problems (the same simulation as its selftest),
so the column names are the real ones. The numbers of the page are compared with the numbers of that script.
If FastAPI is not installed (like in the sandbox) a tiny stand-in is used, only to call the endpoint functions directly.
"""
import contextlib
import io
import json
import sys
import tempfile
import time
import types
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analytics"))
import monitor_analytics as ma  # noqa: E402
from dashboard import core, history as hist  # noqa: E402

ok = 0


def check(cond, text):
    global ok
    assert cond, "FAILED: " + text
    ok += 1
    print("  ok  ", text)


def js(x):
    """Must be real JSON: no NaN, no numpy types."""
    return json.dumps(x, allow_nan=False)


tmp = Path(tempfile.mkdtemp(prefix="test_history_"))

# ------------------------------------------------------------------ no tables: nothing may break
print("no tables")
for folder in (tmp / "does_not_exist", tmp / "empty"):
    folder.mkdir(exist_ok=True) if folder.name == "empty" else None
    hx = hist.History(folder)
    s = hx.summary()
    check(s["available"] is False and "monitor_analytics.py run" in s["command"], f"{folder.name}: summary says not available and gives the command")
    check(hx.route("R1")["available"] is False, f"{folder.name}: route card says not available")
    check(hx.routes()["rows"] == [] and hx.hotspots()["rows"] == [] and hx.stops()["rows"] == [] and hx.halts()["available"] is False, f"{folder.name}: lists are empty")
    js(s)

# ------------------------------------------------------------------ tables made by the real script
print("tables of monitor_analytics.py (simulated service with known problems)")
truth = ma.simulate(tmp / "arr")
a, files, n0 = ma.load_arrivals(tmp / "arr", None, False)
with contextlib.redirect_stdout(io.StringIO()):
    res = ma.run_all(a, files, n0, tmp / "analytics", {}, {}, False, 30, 5)
hx = hist.History(tmp / "analytics")
h_, rt, st = res["h"], res["rt"].set_index("route_id"), res["st"]

s = hx.summary()
js(s)
check(s["available"] and all(s["files"][n] for n in ("route_headway", "route_reliability", "bunching_by_hour", "speed_by_hour", "stalls", "fleet_by_hour")), "summary: the tables are found")
check(s["days"]["n"] == 2 and s["days"]["first"] == "2026-11-02" and s["days"]["last"] == "2026-11-03", "summary: 2 days, first and last date")
t = s["tiles"]
check(t["headways"] == len(h_), f"headways measured = the script's number ({len(h_):,})")
check(abs(t["pct_bunched"] - round(100 * h_["bunched"].mean(), 1)) < 0.051, f"bunched % of all gaps = the script's number ({t['pct_bunched']}%)")
check(abs(t["pct_long_gap"] - round(100 * h_["gap"].mean(), 1)) < 0.051, f"long gaps % of all gaps = the script's number ({t['pct_long_gap']}%)")
check(t["halts"]["total"] == len(st) and t["halts"]["on_route"] == int((st["kind"] == "on route").sum()) and t["halts"]["terminal"] == int((st["kind"] == "terminal").sum()), "long halts: total, on route and terminal as in the script")
check(t["route_ids"] == 6 and t["ranked_routes"] == int((rt["bus_pairs"] >= 30).sum()), "route IDs and ranked routes")
check(sum(b["n"] for b in t["bands"]) == t["ranked_routes"] and [b["name"] for b in t["bands"]] == ["regular", "somewhat regular", "random-like", "clustered"], "spacing bands add up to the ranked routes")
sp = res["s"].assign(weekend=lambda d: (d["day"] + 3) % 7 >= 5).groupby(["weekend", "hour"])["kmh"].median()
check(all(abs(p["kmh"] - round(sp[(False, p["hour"])], 1)) < 0.051 for p in s["speed_by_hour"]["weekday"]) and len(s["speed_by_hour"]["weekday"]) > 0, "speed by hour (weekday) = the script's medians")
check(s["speed_by_hour"]["weekend"] == [], "no weekend hours in these 2 weekdays: an empty list, not an error")
check(len(s["bunching_by_hour"]) >= 1 and all(0 <= p["pct_bunched"] <= 100 for p in s["bunching_by_hour"]), "bunching by hour is a percentage")
check(all(p["days_with_data"] == 2 for p in s["fleet_by_hour"] if p["median_buses"] > 0) and len(s["fleet_by_hour"]) >= 4, "fleet by hour: hours that were collected")

# ranking
r = hx.routes("cv", limit=10)
js(r)
check(r["rows"][0]["route_id"] == "R_BUNCH" and r["rows"][0]["band"] == "clustered", "ranking by CV: the bunched route is first and 'clustered'")
check(hx.routes("bunched")["rows"][0]["route_id"] == "R_BUNCH", "ranking by bunching: R_BUNCH first")
check(hx.routes("regular")["rows"][0]["route_id"] != "R_BUNCH" and hx.routes("regular")["rows"][0]["cv"] <= hx.routes("regular")["rows"][-1]["cv"], "most regular first")
check(hx.routes("wait")["rows"][0]["excess_wait_min"] >= hx.routes("wait")["rows"][-1]["excess_wait_min"], "ranking by extra wait goes down")
check(len(hx.routes("cv", limit=2)["rows"]) == 2 and hx.routes("cv", limit=2)["n"] == 6, "limit cuts the list, n keeps the total")
check([x["route_id"] for x in hx.routes("cv", q="bun")["rows"]] == ["R_BUNCH"], "search text finds the route")
check([x["route"] for x in hx.routes("cv", q="r bunch", label=lambda r: r.replace("_", " "))["rows"]] == ["R BUNCH"], "search ignores spaces and uses the shown name")
check(all(x["openable"] is False for x in hx.routes("cv", known=lambda r: False)["rows"]) and all(x["openable"] for x in hx.routes("cv")["rows"]), "rows say if the route can be opened")
check(hx.routes("buffer")["rows"][0]["buffer_index"] >= hx.routes("buffer")["rows"][-1]["buffer_index"], "ranking by buffer index")
try:
    hx.routes("nonsense")
    check(False, "unknown sort is refused")
except ValueError:
    check(True, "unknown sort is refused (ValueError)")

# one route
c = hx.route("R_BUNCH")
js(c)
row = rt.loc["R_BUNCH"]
check(c["found"] and c["spacing"]["bus_pairs"] == int(row["bus_pairs"]) and abs(c["spacing"]["pct_bunched"] - round(row["pct_bunched"], 1)) < 0.051, "card: spacing numbers = the script's table")
check(c["spacing"]["ranked"] and c["spacing"]["cv_better_than_pct"] == 0 and c["spacing"]["bunched_better_than_pct"] == 0, "card: the worst route is better than 0% of the ranked routes")
good = hx.route("R_EVEN")["spacing"]
check(good["cv_better_than_pct"] is not None and good["cv_better_than_pct"] > c["spacing"]["cv_better_than_pct"], "card: a regular route is better than the bunched one")
check(c["reliability"]["enough"] and c["reliability"]["median_speed_kmh"] is not None, "card: reliability and speed are there")
check(c["benchmarks"]["random_pct_bunched"] == 16 and c["benchmarks"]["random_pct_long_gap"] == 25, "card: the random-arrival benchmarks")
cs = hx.route("R_STALL")
check(cs["halts"]["on_route"] == 1 and 12 <= cs["halts"]["longest_on_route_min"] <= 13.5 and cs["halts"]["min_minutes"] == 5, "card: the 12-minute halt of R_STALL")
csl = hx.route("R_SLOW")
check(csl["slow_windows"]["n"] >= 1 and csl["slow_windows"]["threshold"] == 1.6 and csl["slow_windows"]["worst"][0]["ratio"] >= 1.6, "card: the slow windows of R_SLOW")
check(len(c["slowest_sections"]) == 3 and c["slowest_sections"][0]["median_kmh"] <= c["slowest_sections"][1]["median_kmh"], "card: three slowest sections, slowest first")
none = hx.route("NOT_A_ROUTE")
check(none["available"] and none["found"] is False, "card: an unknown route ID says 'not seen', no error")
js(none)

# lists
hl = hx.halts()
js(hl)
check(hl["total"] == len(st) and hl["top_routes"][0]["route_id"] == "R_STALL" and sum(b["n"] for b in hl["by_length"]) == hl["on_route"], "halts: counts add up, R_STALL has the halt")
check(hl["top_slow_window_routes"][0]["route_id"] == "R_SLOW", "slow windows: R_SLOW is on top")
bs = hx.stops(3)
check(len(bs["rows"]) == 3 and bs["rows"][0]["passes_per_day"] >= bs["rows"][1]["passes_per_day"] and bs["n"] == 180, "busiest stops: sorted, 3 rows of 180")
js(bs)
check(hx.hotspots()["n"] == 0 and hx.hotspots()["rows"] == [], "no hotspots in this simulation: empty list")

# a changed or missing file
before = hx.routes("cv")["rows"][0]["pct_bunched"]
p = tmp / "analytics" / "route_headway.csv"
d = pd.read_csv(p)
d.loc[d["route_id"] == "R_BUNCH", "pct_bunched"] = 12.34
time.sleep(0.01)
d.to_csv(p, index=False)
check(hx.routes("cv")["rows"][0]["pct_bunched"] == 12.3 and before != 12.3, "a new analytics run is picked up without restarting")
(tmp / "analytics" / "stalls.csv").unlink()
s2 = hx.summary()
check(s2["available"] and s2["files"]["stalls"] is False and "halts" not in s2["tiles"] and hx.halts()["available"] is False, "a missing table only hides its part")
check("halts" not in hx.route("R_STALL") and hx.route("R_STALL")["found"], "card works without the halts table")
(tmp / "analytics" / "bunching_by_hour.csv").write_text("")                  # an empty (broken) file
s3 = hx.summary()
check(s3["available"] and len(s3["problems"]) == 1 and "bunching_by_hour" in s3["problems"][0] and "bunching_by_hour" not in s3, "a broken table is reported and skipped, the page still works")
js(s3)

# ------------------------------------------------------------------ with the dashboard's (demo) static data: names, road lines, stops
print("demo static data: names, lines, stops, endpoints")
fx = tmp / "demo_analytics"
fx.mkdir()
routes = ["R534", "R425", "RDL7", "R_OLD"]                       # R_OLD is in the tables but not in the (demo) GTFS
pd.DataFrame({"route_id": routes, "headways": [900, 700, 500, 300], "bus_pairs": [80, 60, 40, 35], "pct_bunched": [18.0, 9.0, 5.0, 12.0], "pct_long_gap": [20.0, 11.0, 8.0, 15.0], "cv": [1.1, 0.7, 0.4, 0.9],
              "avg_wait_min": [9.0, 7.0, 6.0, 8.0], "even_wait_min": [6.0, 6.0, 5.5, 6.0], "excess_wait_min": [3.0, 1.0, 0.5, 2.0], "median_headway_min": [12.0, 12.0, 11.0, 12.0], "buses": [10, 9, 8, 7]}).to_csv(fx / "route_headway.csv", index=False)
pd.DataFrame({"route_id": routes, "sections": [20, 20, 20, 20], "buffer_index": [0.5, 0.4, 0.3, 0.45], "median_speed_kmh": [12.0, 15.0, 18.0, 14.0], "observations": [900, 800, 700, 600]}).to_csv(fx / "route_reliability.csv", index=False)
pd.DataFrame({"route_id": ["R534", "R534", "R425"], "stop_idx": [3, 7, 4], "median_kmh": [4.0, 6.0, 5.0], "observations": [90, 80, 70], "stop_id": ["534_0_4", "534_0_8", "425_0_5"],
              "prev_stop_id": ["534_0_3", "534_0_7", "425_0_4"], "from_stop": ["534 Stop 3", "534 Stop 7", "425 Stop 4"], "to_stop": ["534 Stop 4", "534 Stop 8", "425 Stop 5"]}).to_csv(fx / "slowest_sections.csv", index=False)
pd.DataFrame({"prev_stop_id": ["534_0_3", "nowhere_a"], "stop_id": ["534_0_4", "nowhere_b"], "median_kmh": [5.5, 6.5], "observations": [300, 250], "routes": [3, 4],
              "from_stop": ["534 Stop 3", "A"], "to_stop": ["534 Stop 4", "B"]}).to_csv(fx / "congestion_hotspots.csv", index=False)
pd.DataFrame({"stop_id": ["534_0_0", "nowhere_a"], "passes": [3100, 2000], "buses": [50, 40], "routes": [4, 3], "stop_name": ["534 Stop 0", "A"], "passes_per_day": [100.0, 65.0]}).to_csv(fx / "busiest_stops.csv", index=False)

d = core.Dash(demo=True, monitor_every=1, monitor_dir=tmp / "live")
d.start(background=False)
hx2 = hist.History(fx)
lab, known = hist.label_fn(d), (lambda r: r in d.static.routes)
check(lab("R534") == "534" and lab("R_OLD") == "R_OLD", "route names come from the static GTFS (unknown IDs keep their ID)")
rows = {x["route_id"]: x for x in hx2.routes("cv", label=lab, known=known)["rows"]}
check(rows["R534"]["route"] == "534" and rows["R534"]["openable"] and rows["R_OLD"]["openable"] is False, "ranking: names shown, a route outside the current GTFS cannot be opened")
check([x["route_id"] for x in hx2.routes("cv", q="534", label=lab)["rows"]] == ["R534"], "search by the short name '534'")
cd = hx2.route("R534", lab, hist.route_line_fn(d))
check(len(cd["slowest_sections"]) == 2 and all(s["line"] and len(s["line"]) >= 2 for s in cd["slowest_sections"]), "card: slowest sections come with a road line for the map")
hs = hx2.hotspots(10, hist.pair_line_fn(d))
check(hs["rows"][0]["line"] and len(hs["rows"][0]["line"]) >= 2, "hotspot between two stops of a route: a line along its road")
check(hs["rows"][1]["line"] is None, "hotspot with stops that are not in the GTFS: no line, no error")
sts = hx2.stops(5, hist.stop_fn(d))
check(sts["rows"][0]["lat"] is not None and sts["rows"][1]["lat"] is None, "busiest stops get a position only when the stop is known")
js(cd), js(hs), js(sts)

# ------------------------------------------------------------------ the endpoint functions of app.py
if "fastapi" not in sys.modules:
    try:
        import fastapi  # noqa: F401
    except ImportError:                                           # stand-in, only to import app.py and call its functions
        fa = types.ModuleType("fastapi")

        class HTTPException(Exception):
            def __init__(self, status_code, detail=None):
                self.status_code, self.detail = status_code, detail

        class FastAPI:
            def __init__(self, *a, **k):
                pass

            def get(self, *a, **k):
                return lambda f: f

            post = get

        fa.FastAPI, fa.HTTPException, fa.Query = FastAPI, HTTPException, (lambda default=None, *a, **k: default)
        resp = types.ModuleType("fastapi.responses")
        resp.FileResponse = lambda *a, **k: None
        sys.modules["fastapi"], sys.modules["fastapi.responses"] = fa, resp
        print("  (FastAPI is not installed here: a stand-in is used to call the endpoint functions)")
from dashboard import app as appmod  # noqa: E402

appmod.state["dash"], appmod.state["history"] = d, hist.History(fx)
check(appmod.history_summary()["available"], "GET /history/summary")
rs = appmod.history_routes("cv", "", 10)
check(rs["rows"][0]["route"] == "534" and rs["rows"][-1]["openable"] is False or any(not x["openable"] for x in rs["rows"]), "GET /history/routes: names and 'openable'")
try:
    appmod.history_routes("nonsense", "", 10)
    check(False, "GET /history/routes with a wrong sort is a 400")
except Exception as e:
    check(getattr(e, "status_code", None) == 400, "GET /history/routes with a wrong sort is a 400, not a crash")
check(appmod.history_route("R534")["route_id"] == "R534" and appmod.history_route("534")["route_id"] == "R534", "GET /history/route: by route ID and by name")
check(appmod.history_route("R_OLD")["found"] is True and appmod.history_route("never_seen")["found"] is False, "GET /history/route: a route outside the GTFS still shows its history; an unseen one says so")
check(len(appmod.history_hotspots(10)["rows"]) == 2 and len(appmod.history_stops(10)["rows"]) == 2, "GET /history/hotspots and /history/stops")
check(appmod.history_halts()["available"] is False, "GET /history/halts without a stalls table: not available, no error")
appmod.state["history"] = hist.History(tmp / "nothing_here")
check(appmod.history_summary()["available"] is False and appmod.history_route("R534")["available"] is False, "endpoints without any table: 'not available' answers")

# ------------------------------------------------------------------ where bunching and long halts happen (map layers)
print("places of long halts and bunching")
sys.path.insert(0, str(ROOT / "analysis"))
import bunching_places as bpl  # noqa: E402

pl = tmp / "places"
pl.mkdir()
stp = pd.DataFrame({"prev_stop_id": ["534_0_3"] * 5 + ["534_0_9"] * 3 + ["nowhere_a"] * 2 + ["534_0_0"] * 6,
                    "stop_id": ["534_0_4"] * 5 + ["534_0_10"] * 3 + ["nowhere_b"] * 2 + ["534_0_1"] * 6,
                    "route_id": ["R534"] * 5 + ["R425"] * 3 + ["R_OLD"] * 2 + ["R534"] * 6,
                    "vehicle_id": ["b1", "b1", "b2", "b3", "b3", "b4", "b4", "b5", "b6", "b6", "b7", "b7", "b7", "b7", "b7", "b7"],
                    "kind": ["on route"] * 10 + ["terminal"] * 6, "took_min": [8, 9, 12, 7, 20, 6, 6, 15, 30, 9, 10, 11, 12, 13, 14, 60]})
stp.to_csv(pl / "stalls.csv", index=False)
hp_ = hist.History(pl)
r = hp_.halt_places(10, False, hist.stop_fn(d), hist.pair_line_fn(d))
check(r["available"] and r["n_halts"] == 10 and r["n"] == 3 and r["rows"][0]["n"] == 5, "halt places: route ends are left out, the busiest pair is first")
top = r["rows"][0]
check(top["buses"] == 3 and top["routes"] == 1 and top["median_min"] == 9 and top["longest_min"] == 20 and top["at_route_end"] is False, "halt places: buses, routes, median and longest minutes")
check(top["line"] and len(top["line"]) >= 2 and top["from_stop"] and top["to_stop"], "halt places: names and a road line for the map")
check([x["n"] for x in r["rows"]] == sorted([x["n"] for x in r["rows"]], reverse=True), "halt places: the biggest number of halts first")
check(any(x["line"] is None for x in r["rows"]), "halt places: a pair that is not in the GTFS has no line but is still listed")
re_ = hp_.halt_places(10, True)
check(re_["n_halts"] == 16 and re_["n"] == 4 and re_["rows"][0]["n"] == 6 and re_["rows"][0]["at_route_end"] is True, "halt places: with route ends the terminal queue comes first and is marked")
check(len(hp_.halt_places(1)["rows"]) == 1, "halt places: limit")
none_ = hist.History(tmp / "nothing_here").halt_places()
check(none_["available"] is False, "halt places: no stalls table, not available")
js(r)

by = pd.DataFrame({"stop_id": ["s1", "s2", "s3", "534_0_5"], "stop_name": ["One", "Two", "Three", ""], "routes": [3, 5, 2, 4], "headways": [500, 150, 60, 400], "bunched": [90, 50, 30, 40],
                   "long_gaps": [50, 20, 5, 40], "headways_mid": [450, 140, 55, 380], "bunched_mid": [60, 45, 25, 36],
                   "pct_bunched": [18.0, 33.3, 50.0, 10.0], "pct_bunched_mid": [13.3, 32.1, 45.5, 9.5]})
by.to_csv(pl / "bunching_by_stop.csv", index=False)
hb_ = hist.History(pl)
b1 = hb_.bunch_places(10, False, hist.stop_fn(d))
check(b1["available"] and [x["stop_id"] for x in b1["rows"]] == ["s1", "s2", "534_0_5"] and b1["min_headways"] == 100, "bunch places: ranked by bunched gaps, the stop with under 100 gaps is left out")
check(b1["rows"][0]["bunched"] == 60 and b1["rows"][0]["headways"] == 450, "bunch places: without route ends the 'mid' columns are used")
b2 = hb_.bunch_places(10, True, hist.stop_fn(d))
check(b2["rows"][0]["bunched"] == 90 and b2["rows"][0]["headways"] == 500, "bunch places: with route ends all gaps are used")
check(b2["overall_pct"] == round(100 * (90 + 50 + 30 + 40) / (500 + 150 + 60 + 400), 1), "bunch places: the overall % covers all stops of the table (also those with few gaps)")
js(b1)
nb_ = hist.History(tmp / "nothing_here").bunch_places()
check(nb_["available"] is False and "bunching_places.py" in nb_["command"], "bunch places: no table, not available, gives the command")
os_ = hist.History(tmp / "demo_analytics").bunch_places()
check(os_["available"] is False, "bunch places: other tables present but not this one, not available")

appmod.state["history"] = hb_
check(appmod.history_bunch_places(10, False)["available"] and appmod.history_halt_places(10, False)["available"], "GET /history/bunch_places and /history/halt_places")
check(appmod.history_halt_places(10, True)["ends"] is True, "endpoint: the 'ends' switch is passed on")
appmod.state["history"] = hist.History(tmp / "nothing_here")
check(appmod.history_bunch_places(10, False)["available"] is False and appmod.history_halt_places(10, False)["available"] is False, "endpoints without the tables: not available, no error")

# the script that makes the stop table: its totals must be the totals of monitor_analytics
out_ = tmp / "bp_out"
bp_df = bpl.by_stop(h_, a, {})
check(int(bp_df["headways"].sum()) == len(h_) and int(bp_df["bunched"].sum()) == int(h_["bunched"].sum()), "bunching_places.py: totals of the stop table = totals of monitor_analytics")
check((bp_df["headways_mid"] <= bp_df["headways"]).all() and (bp_df["bunched_mid"] <= bp_df["bunched"]).all(), "bunching_places.py: 'mid' counts are never more than all counts")
check(set(bp_df.columns) >= {"stop_id", "stop_name", "routes", "headways", "bunched", "pct_bunched", "headways_mid", "bunched_mid", "pct_bunched_mid"}, "bunching_places.py: columns")

print(f"\nALL {ok} CHECKS PASSED")
