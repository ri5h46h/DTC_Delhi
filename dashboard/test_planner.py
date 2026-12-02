"""Tests for the journey planner in demo mode (no keys, no GTFS files, no network).
Run from the project folder:   uv run python dashboard/test_planner.py
LightGBM / the real AI tables cannot run in the sandbox, so the traffic number and the time-of-day factors are faked here
to test the plumbing only; the real numbers have to be checked on the Mac.
"""
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard import core  # noqa: E402
from dashboard.planner import BOARD_MARGIN_S, Headways  # noqa: E402

ok = 0


def check(cond, text):
    global ok
    assert cond, "FAILED: " + text
    ok += 1
    print("  ok  ", text)


def buses(opt):
    return [l for l in opt["legs"] if l["type"] == "bus"]


def leg_minutes(opt):
    return sum(l["minutes"] if l["type"] == "walk" else l["wait_min"] + l["ride_min"] for l in opt["legs"])


d = core.Dash(demo=True)
d.start(background=False)
S = d.static.stops
ll = lambda sid: (S[sid][1], S[sid][2])

# ---- a direct trip, now
r = d.plan(ll("534_0_2"), ll("534_0_20"), "now")
json.dumps(r)                                                  # everything must be plain JSON
check(len(r["options"]) >= 1, "direct trip: at least one option")
o = r["options"][0]
b = buses(o)
check(o["transfers"] == 0 and len(b) == 1 and b[0]["route"] == "534", "direct trip: one 534 bus, no transfer")
check(abs(leg_minutes(o) - o["total_min"]) < 0.3, f"total {o['total_min']} min = walking + waiting + riding ({leg_minutes(o):.1f})")
check(b[0]["stops"] == 18 and b[0]["ride_min"] > 0, "direct trip: 18 stops, ride time > 0")
check(len(b[0]["path"]) >= 2 and b[0]["path"][0] != b[0]["path"][-1], "bus leg has a path for the map")
check(b[0]["from_stop_id"] in S and b[0]["to_stop_id"] in S and b[0]["route_id"] == "R534", "bus leg has stop ids and route_id (the page needs them)")
check(o["arrive"] > r["depart"] or o["arrive"] < "01:00", "arrival time is after departure")
check(r["bucket"].endswith(("weekday", "weekend")), f"bucket label: {r['bucket']}")

# ---- live waiting time (now) versus usual waiting time (later)
check(b[0]["wait_source"] == "live" and b[0]["next_vehicle"], f"now: wait comes from a live bus ({b[0]['next_vehicle']})")
check(b[0]["wait_min"] >= BOARD_MARGIN_S / 60 - 0.05, "live wait respects the 15 s margin to reach the stop")
check(all(x["pattern"] == b[0]["pattern"] for x in b[0]["live_buses"]) and len(b[0]["live_buses"]) >= 1, "live buses shown are on the same route direction")
later = d.plan(ll("534_0_2"), ll("534_0_20"), "09:30")
lb = buses(later["options"][0])[0]
check(lb["wait_source"] == "usual" and "live_buses" not in lb and lb["wait_min"] == 10.0, "later time: usual wait (demo = 10 min), no live buses")
check(later["depart"] == "09:30" and later["live"]["reason"].startswith("live data is used only"), "later time: live data not used, with a reason")

# ---- a trip that needs a transfer (534 -> 425 cross near the middle)
r2 = d.plan(ll("534_0_1"), ll("425_0_24"), "now", max_transfers=2)
json.dumps(r2)
tr = [o for o in r2["options"] if o["transfers"] >= 1]
check(len(r2["options"]) >= 1, "transfer trip: options found")
check(any(o["transfers"] >= 1 for o in r2["options"]), "transfer trip: an option with a change exists")
if tr:
    ob = buses(tr[0])
    check(len(ob) == 2 and ob[0]["route"] == "534" and ob[1]["route"] == "425", "transfer: first 534, then 425")
    check(any(l["type"] == "walk" and l["what"] == "walk to transfer stop" for l in tr[0]["legs"]), "transfer: a walk between the two stops")
    check(abs(leg_minutes(tr[0]) - tr[0]["total_min"]) < 0.3, "transfer: total = sum of legs")
totals = [o["total_min"] for o in r2["options"]]
check(totals == sorted(totals) and len(totals) <= 3, "options are sorted, at most 3")
check(all(o["transfers"] <= 2 for o in r2["options"]), "never more than max_transfers changes")
direct_only = d.plan(ll("534_0_1"), ll("425_0_24"), "now", max_transfers=0)
check(all(o["transfers"] == 0 for o in direct_only["options"]), "max_transfers=0 -> direct buses only")

# ---- places and errors
check(d.parse_place("stop:534_0_2") == ll("534_0_2"), "parse_place: stop:<id>")
check(d.parse_place("28.61,77.21") == (28.61, 77.21), "parse_place: lat,lon")
for bad, exc in (("stop:nope", core.NotFound), ("hello", core.BadRequest), ("10,10", core.BadRequest)):
    try:
        d.parse_place(bad)
        check(False, f"{bad} must raise")
    except exc:
        check(True, f"parse_place({bad!r}) -> {exc.__name__}")
try:
    d.plan(ll("534_0_2"), ll("534_0_20"), "25:99")
    check(False, "bad time must raise")
except core.BadRequest:
    check(True, "bad time -> BadRequest")
far = d.plan((30.5, 77.0), (30.6, 77.1), "now")
check(isinstance(far["options"], list), "far away: no crash")

# ---- traffic number (faked) scales the ride time
base_ride = buses(o)[0]["ride_min"]
d.traffic_factor = lambda: (1.5, 800, None)
f = d.plan(ll("534_0_2"), ll("534_0_20"), "now")
fb = buses(f["options"][0])[0]
check(f["live"]["applied"] and f["live"]["network_factor"] == 1.5, "traffic number applied: live.network_factor = 1.5")
check(abs(fb["ride_min"] / base_ride - 1.5) < 0.05, f"ride time x1.5 ({base_ride} -> {fb['ride_min']})")
d.traffic_factor = lambda: (None, 40, "live data is still warming up (40/100 events)")
w = d.plan(ll("534_0_2"), ll("534_0_20"), "now")
check(not w["live"]["applied"] and "warming up" in w["live"]["reason"], "not warm: not applied, reason given")

# ---- time-of-day factors and the quiet-hour comparison (faked tables)
hour = int(w["depart"][:2])
fake_tod = {(wk, h): v for wk in (0, 1) for h, v in ((hour, 1.2), (3, 0.8))}
d.fleet.ai = SimpleNamespace(L=SimpleNamespace(tod=fake_tod), status=lambda now=None: {"events_10min": 0, "city_ratio_10min": float("nan")})
q = d.plan(ll("534_0_2"), ll("534_0_20"), "now")
qo = q["options"][0]
check(q["live"].get("time_of_day_factor") == 1.2, "time-of-day factor 1.2 found for this hour")
check(qo["quiet_hour_min"] < qo["total_min"] and qo["slower_than_quiet_min"] > 0, f"quiet hour is quicker ({qo['quiet_hour_min']} < {qo['total_min']})")
check(qo["quiet_hour_bucket"].startswith("03:00-04:00"), f"quietest hour named: {qo['quiet_hour_bucket']}")
d.fleet.ai = None

# ---- Headways: from a small file made like build_headways.py does
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    pd.DataFrame({"route_id": ["A", "A", "A", "B"], "daytype": ["weekday"] * 4, "hour": [8, 9, 10, 9],
                  "trips_per_hour": [3.0, 3.0, 3.0, 0.4], "days": [5] * 4}).to_csv(t / "headways.csv.gz", index=False)
    (t / "headways_info.json").write_text(json.dumps({"covered_hours": {"weekday": [8, 9, 10], "weekend": []}, "files": 5}))
    h = Headways(t / "headways.csv.gz")
    check(abs(h.wait_s("A", 9, False) - 600.0) < 1e-6, "3 trips/hour -> usual wait 10 min")
    check(h.wait_s("B", 9, False) is None, "under 0.5 trips/hour -> route counts as not running")
    check(h.wait_s("C", 9, False) is None, "collected hour without any trip of the route -> not running")
    check(h.wait_s("C", 4, False) == 900.0, "hour that was never collected -> default 15 min")
    check(h.wait_s("A", 9, True) == 900.0, "weekend not collected -> default 15 min")
check(Headways(None).wait_s("X", 9, False) == 900.0, "no table at all -> default 15 min")

# ---- the same plan call twice reuses the network and stays fast
t0 = time.time()
for _ in range(5):
    d.plan(ll("534_0_2"), ll("534_0_20"), "now")
check((time.time() - t0) / 5 < 1.0, f"demo plan takes {(time.time() - t0) / 5 * 1000:.0f} ms")

print(f"\nAll {ok} checks passed.")
