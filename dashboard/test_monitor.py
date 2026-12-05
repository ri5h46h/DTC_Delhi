"""Tests for the live monitor (dashboard/monitor.py) in demo mode: no keys, no GTFS files, no network.
Run from the project folder:   uv run python dashboard/test_monitor.py
Problems are INJECTED (a bunched pair, a long gap, a halted bus, a slow route) and must be found, like the selftest of
analytics/monitor_analytics.py. The AI engine cannot run in the sandbox, so its route numbers are faked here to test the
plumbing only; real behaviour has to be checked on the Mac with the live feed.
"""
import csv
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard import core, monitor  # noqa: E402
from dashboard.monitor import Monitor  # noqa: E402
from dashboard.planner import Headways  # noqa: E402

ex = core.ex
ok = 0


def check(cond, text):
    global ok
    assert cond, "FAILED: " + text
    ok += 1
    print("  ok  ", text)


tmp = Path(tempfile.mkdtemp(prefix="test_monitor_"))
d = core.Dash(demo=True, monitor_every=1, monitor_dir=tmp / "live")
d.start(background=False)
f, m = d.fleet, d.monitor
now = time.time()

# ---- usual gap from the trips-per-hour table
h = Headways(None)
h.tph = {("R1", "weekday", 8): 6.0, ("R1", "weekday", 9): 6.0, ("R1", "weekday", 10): 6.0, ("R2", "weekday", 9): 0.2}
h.covered = {"weekday": {8, 9, 10}, "weekend": set()}
check(abs(h.gap_s("R1", 9, False) - 600) < 1e-6, "gap_s: 6 trips per hour = 10 min between buses")
check(h.gap_s("R2", 9, False) is None, "gap_s: under 0.5 trips per hour = unknown")
check(h.gap_s("R1", 9, True) is None, "gap_s: no weekend data = unknown")
check(Headways(None, demo_wait_s=300).gap_s("x", 9, False) == 600, "gap_s: demo table")

# ---- the recorder
row = m.sample(now)
check(set(monitor.COLUMNS) <= set(row) and row["buses"] == len(f.buses), f"sample: one row with {row['buses']} buses")
check(row["moving"] + row["standing"] + row["stale"] == row["buses"], "sample: moving + standing + stale = buses")
check(row["traffic"] is None and row["resolved_pct"] == 100.0, "sample: no traffic number without the AI, all buses matched")
p = m._file(now)
check(p.exists() and len(list(csv.DictReader(open(p)))) == 1, "recorder: a row is written to the daily file")
m.sample(now + 60)
hist = m.history(60)
check(hist["n"] == 2 and list(hist["series"]) == monitor.COLUMNS and len(hist["series"]["t"]) == 2, "history: columns of equal length")
check(m.history(5)["n"] >= 0 and m.history(10000)["minutes"] == 1440, "history: minutes are limited to 24 hours")
m2 = Monitor(d, 60, tmp / "live")
check(m2.load(now + 120) == 2 and len(m2.rows) == 2 and m2.rows[0]["traffic"] is None, "recorder: the history is read back after a restart")
bad = tmp / "afile"
bad.write_text("x")
m3 = Monitor(d, 60, bad / "sub")
m3.sample(now)
check(m3.write_error and len(m3.rows) == 1, "recorder: an unwritable folder is reported, the row stays in memory")
f.snap += 1
m.anchor.clear()
m._last_sample = 0
r = m.tick(now + 200)
check(r is not None and len(m.anchor) == len(f.buses), "tick: new snapshot fills the halt tracker and records a row")
m.every_s = 60
check(m.tick(now + 201) is None, "tick: no second row within the interval")
m.every_s = 1

# ---- pulse numbers: a standing bus
b0 = next(iter(f.buses.values()))
b0.hist = deque([(b0.ts - 130, b0.lat, b0.lon), (b0.ts, b0.lat, b0.lon)])
check(m.measure(now)["standing"] >= 1, "measure: a bus that did not move for 2 minutes counts as standing")

# ---- bunching and long gaps, with fake positions on a long enough route direction
pat = next(p for ps in d.static.patterns.values() for p in ps if p.total > 5200)
rid = pat.route_id
vehicles = list(f.buses.values())[:3]
A, B, C = vehicles
for b in f.buses.values():
    b.ts = now - 1000                                            # all other buses: not heard from, so they cannot disturb the scenario
for b in vehicles:
    b.route_id, b.ts = rid, now - 10
fake = {}
p0 = 1500.0


def place(b, prog):
    fake[b.key] = ex.Assign(pat, prog, 5.0, "trip", 0.0)


place(A, p0); place(B, p0 + 100); place(C, p0 + 3100)
orig_assignment = f.assignment
f.assignment = lambda b: fake.get(b.key) or orig_assignment(b)
dt_ab = m._time_gap_s(pat, p0, p0 + 100)[0]
dt_bc = m._time_gap_s(pat, p0 + 100, p0 + 3100)[0]
usual = max(dt_ab * 4 + 5, dt_bc / 2.5)                       # AB < 25% of usual, BC > 2x usual
m.headways = SimpleNamespace(loaded=True, gap_s=lambda r, hh, w: usual if r == rid else None)
bn = m.bunching(now)
check(bn["available"] and bn["routes_checked"] >= 1, "bunching: the route is checked")
check(len(bn["bunched"]) == 1 and {bn["bunched"][0]["rear"], bn["bunched"][0]["front"]} == {A.key, B.key}, "bunching: the injected bunched pair is found")
check(len(bn["long_gaps"]) == 1 and {bn["long_gaps"][0]["rear"], bn["long_gaps"][0]["front"]} == {B.key, C.key}, "bunching: the injected long gap is found")
r0 = bn["bunched"][0]
check(r0["ratio"] < 0.25 and r0["gap_m"] == 100 and r0["route"] == d.static.label(rid) and len(r0["rear_pos"]) == 2, "bunching: row has ratio, metres, route name, positions")
# rules that must keep a bus out
place(B, p0 + 1000)                                            # no longer close to A
check(not m.bunching(now)["bunched"], "bunching: buses far enough apart are not bunched")
place(B, p0 + 100)
fake[B.key] = ex.Assign(pat, p0 + 100, 5.0, "guess", 0.0)
check(not m.bunching(now)["bunched"], "bunching: a bus whose direction is only a guess is ignored")
fake[B.key] = ex.Assign(pat, p0 + 100, 500.0, "trip", 0.0)
check(not m.bunching(now)["bunched"], "bunching: an off-route bus is ignored")
place(B, p0 + 100); B.ts = now - 400
check(not m.bunching(now)["bunched"], "bunching: a bus not heard from for minutes is ignored")
B.ts = now - 10
place(A, 50.0); place(B, 120.0)
check(not m.bunching(now)["bunched"], "bunching: buses in the terminal area are ignored")
place(A, p0); place(B, p0 + 100)
m.headways = SimpleNamespace(loaded=True, gap_s=lambda r, hh, w: None)
check(m.bunching(now)["routes_checked"] == 0, "bunching: a route without a usual gap is not judged")
m.headways = Headways(str(tmp / "none.csv.gz"))
check(m.bunching(now)["available"] is False and "build_headways" in m.bunching(now)["reason"], "bunching: no gap table -> says how to make it")

# ---- halted buses
m.anchor[A.key] = (A.lat, A.lon, A.ts - 420)                    # 7 minutes in the same place, mid route
place(A, 3000.0)
m.anchor[B.key] = (B.lat, B.lon, B.ts - 400)                    # 6.7 minutes, but at the start of the route
place(B, 80.0)
m.anchor[C.key] = (C.lat, C.lon, C.ts - 100)                    # only 100 s
place(C, 3000.0)
hl = m.halted(now)
check([x["vehicle"] for x in hl["halted"]] == [A.key] and abs(hl["halted"][0]["minutes"] - 7.0) < 0.1, "halted: 7 min mid-route found")
check(hl["n_at_route_ends"] == 1, "halted: a bus waiting at the route start is counted apart (terminal queue), not listed")
A.ts = now - 400
m.anchor[A.key] = (A.lat, A.lon, A.ts - 420)
real_age = f.age
f.age = lambda b: 500.0 if b is A else real_age(b)
check(A.key not in [x["vehicle"] for x in m.halted(now)["halted"]], "halted: a bus not heard from any more is not listed")
f.age = real_age
A.ts = now - 10

# ---- slow routes (faked AI numbers)
f.ai_warm_min = 1


class Store:
    def __init__(self, r, n): self.r, self.n = r, n
    def window(self, ts, w): return self.r, self.n


rid2 = next(iter(d.static.patterns))
f.ai = SimpleNamespace(status=lambda t: {"city_ratio_10min": 1.1, "events_10min": 300}, last_now=now,
                       events=SimpleNamespace(route={"slow1": Store(1.9, 14), "slow2": Store(1.4, 8), "fine": Store(1.0, 30),
                                                     "few": Store(3.0, 2), "nan": Store(float("nan"), 20)}))
sr = m.slow_routes(now)
check(sr["available"] and [x["route_id"] for x in sr["routes"]] == ["slow1", "slow2"], "slow routes: ranked, only above 1.25 and with enough events")
check(sr["routes_with_data"] == 3 and sr["routes"][0]["ratio"] == 1.9 and sr["routes"][0]["events"] == 14 and sr["city_ratio"] == 1.1, "slow routes: counts, ratio, city number")
f.ai_warm_min = 1000
check(not m.slow_routes(now)["available"] and "warming" in m.slow_routes(now)["reason"], "slow routes: not available until the AI is warm")
f.ai = None
check(not m.slow_routes(now)["available"] and "AI engine" in m.slow_routes(now)["reason"], "slow routes: not available without the AI engine")

# ---- everything for the pane
f.assignment = orig_assignment
lv = d.monitor_live()
check({"now", "slow_routes", "bunching", "halted", "recorder", "live"} <= set(lv), "monitor_live: all parts are there")
check(d.monitor_live() is lv, "monitor_live: cached until the next feed snapshot")
f.snap += 1
check(d.monitor_live() is not lv, "monitor_live: refreshed after a new snapshot")
check(d.monitor_history(30)["n"] >= 1, "monitor_history: works through the engine")
check(str(tmp) in lv["recorder"]["folder"] or "dash_live_monitor" in lv["recorder"]["folder"], "recorder: demo and tests never write into data/live_monitor")

print(f"\nAll {ok} checks passed.")
