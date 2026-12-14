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
vehicles = list(f.buses.values())[:5]
A, B, C, D, E = vehicles
for b in f.buses.values():
    b.ts = now - 1000                                            # all other buses: not heard from, so they cannot disturb the scenario
for b in (A, B, C):
    b.route_id, b.ts = rid, now - 10
for b in (D, E):
    b.route_id = rid                                             # D and E join later (platoon tests)
fake = {}
p0 = 1500.0


def place(b, prog):
    fake[b.key] = ex.Assign(pat, prog, 5.0, "trip", 0.0)


def snap_(t=now):
    """A new feed snapshot arrives: the bunching check counts it as one more update."""
    f.snap += 1
    return m.bunching(t)


place(A, p0); place(B, p0 + 100); place(C, p0 + 3100)
orig_assignment = f.assignment
f.assignment = lambda b: fake.get(b.key) or orig_assignment(b)
dt_ab = m._time_gap_s(pat, p0, p0 + 100)[0]
dt_bc = m._time_gap_s(pat, p0 + 100, p0 + 3100)[0]
usual = max(dt_ab * 4 + 5, dt_bc / 2.5)                       # AB < 25% of usual, BC > 2x usual
m.headways = SimpleNamespace(loaded=True, gap_s=lambda r, hh, w: usual if r == rid else None)
bn = snap_()
check(bn["available"] and bn["routes_checked"] >= 1, "bunching: the route is checked")
check(bn["bunched"] == [] and bn["n_pending"] == 1 and bn["hold_updates"] == 2, "bunching: close in only ONE feed update = not yet counted (pending)")
bn = snap_()
check(len(bn["bunched"]) == 1 and {bn["bunched"][0]["rear"], bn["bunched"][0]["front"]} == {A.key, B.key}, "bunching: close in 2 updates in a row = found")
check(bn["bunched"][0]["size"] == 2 and bn["bunched"][0]["held_updates"] == 2 and bn["n_bunched_buses"] == 2, "bunching: a pair on its own is a group of 2")
check(len(bn["long_gaps"]) == 1 and {bn["long_gaps"][0]["rear"], bn["long_gaps"][0]["front"]} == {B.key, C.key}, "bunching: the injected long gap is found")
r0 = bn["bunched"][0]
check(r0["ratio"] < 0.25 and r0["gap_m"] == 100 and r0["route"] == d.static.label(rid) and len(r0["rear_pos"]) == 2, "bunching: row has ratio, metres, route name, positions")
check(0 <= r0["severity"] <= 1 and r0["since"] <= now and [x["vehicle"] for x in r0["buses"]] == [A.key, B.key], "bunching: severity, start time and the buses of the group")
check(len(r0["path"]) >= 2 and all(len(q) == 2 for q in r0["path"]) and len(bn["long_gaps"][0]["path"]) >= 2, "bunching: the road line between the buses is sent")
check(m.bunching(now) is not None and m.bunching(now)["bunched"][0]["held_updates"] == 2, "bunching: asking again in the same update does not count it twice")

# a pair that separates and comes back must start counting again
place(B, p0 + 1000)
check(not snap_()["bunched"], "bunching: buses far enough apart are not bunched")
place(B, p0 + 100)
check(not snap_()["bunched"], "bunching: close again after being apart = counting starts again from 1")
check(len(snap_()["bunched"]) == 1, "bunching: ... and counts after the second update")

# platoons: three buses in a row are ONE group of 3; two separate pairs are two groups
place(C, p0 + 200)
bn = snap_(); bn = snap_()
check(len(bn["bunched"]) == 1 and bn["bunched"][0]["size"] == 3 and bn["n_bunched_buses"] == 3, "platoon: 3 close buses in a row are one group of 3")
check([x["vehicle"] for x in bn["bunched"][0]["buses"]] == [A.key, B.key, C.key] and bn["bunched"][0]["gap_m"] == 200, "platoon: buses listed from the rear to the front, length 200 m")
place(C, p0 + 1500)
for b in (D, E):
    b.ts = now - 10
place(D, p0 + 3000); place(E, p0 + 3100)
bn = snap_(); bn = snap_()
check(sorted(g["size"] for g in bn["bunched"]) == [2, 2] and bn["n_bunched"] == 2, "platoon: a bus that is not close between them splits the groups: two groups of 2")
place(D, p0 + 3000); place(E, p0 + 3040); place(C, p0 + 3020)
bn = snap_(); bn = snap_()
check(any(g["size"] == 3 and {x["vehicle"] for x in g["buses"]} == {C.key, D.key, E.key} for g in bn["bunched"]), "platoon: a group grows when another bus catches up")
for b in (D, E):
    b.ts = now - 1000
place(A, p0); place(B, p0 + 100); place(C, p0 + 3100)
snap_(); bn = snap_()
check(len(bn["bunched"]) == 1 and bn["bunched"][0]["size"] == 2, "platoon: back to one pair")

# rules that must keep a bus out
fake[B.key] = ex.Assign(pat, p0 + 100, 5.0, "guess", 0.0)
snap_(); check(not snap_()["bunched"], "bunching: a bus whose direction is only a guess is ignored")
fake[B.key] = ex.Assign(pat, p0 + 100, 500.0, "trip", 0.0)
snap_(); check(not snap_()["bunched"], "bunching: an off-route bus is ignored")
place(B, p0 + 100); B.ts = now - 400
snap_(); check(not snap_()["bunched"], "bunching: a bus not heard from for minutes is ignored")
B.ts = now - 10
place(A, 50.0); place(B, 120.0)
snap_(); check(not snap_()["bunched"], "bunching: buses in the terminal area are ignored")
place(A, p0); place(B, p0 + 100)
m.headways = SimpleNamespace(loaded=True, gap_s=lambda r, hh, w: None)
check(snap_()["routes_checked"] == 0, "bunching: a route without a usual gap is not judged")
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

# ---- standing buses (5+ minutes within 30 m) are left out of bunching and long gaps, and only counted
m.anchor.clear()
m.headways = SimpleNamespace(loaded=True, gap_s=lambda r, hh, w: usual if r == rid else None)     # the gap table of the bunching tests again
for b in (A, B, C):
    b.ts = now - 10
place(A, p0); place(B, p0 + 100); place(C, p0 + 3100)
snap_(); bn = snap_()
check(len(bn["bunched"]) == 1 and bn["n_standing_left_out"] == 0, "standing: a normal bunched pair is still found, nobody left out")
check(bn["stand_min_minutes"] == 5 and bn["stand_radius_m"] == 30, "standing: the answer says the rule (5 min, 30 m)")
m.anchor[B.key] = (B.lat, B.lon, B.ts - 240)                    # 4 minutes in the same place
bn = snap_()
check(len(bn["bunched"]) == 1 and bn["n_standing_left_out"] == 0, "standing: 4 minutes is not enough, the pair stays bunched")
m.anchor[B.key] = (B.lat, B.lon, B.ts - 330)                    # 5.5 minutes
bn = snap_()
check(not bn["bunched"] and bn["n_standing_left_out"] == 1, "standing: 5.5 min in the same place -> not bunched, counted as left out")
check(all(B.key not in (g["rear"], g["front"]) for g in bn["long_gaps"]), "standing: a standing bus is not part of any long gap either")
check(B.key in [x["vehicle"] for x in m.halted(now)["halted"]], "standing: the Halted list still shows it (same rule)")
m.anchor[B.key] = (B.lat, B.lon, B.ts)                          # it moved: the tracker starts again
snap_(); bn = snap_()
check(len(bn["bunched"]) == 1 and bn["n_standing_left_out"] == 0, "standing: a bus that moves again is back in the check")
m.anchor[A.key] = (A.lat, A.lon, A.ts - 330)
m.anchor[B.key] = (B.lat, B.lon, B.ts - 330)
place(A, p0); place(B, p0 + 100)
bn = snap_()
check(not bn["bunched"] and bn["n_standing_left_out"] == 2, "standing: both buses of a pair standing -> both counted")
place(A, 50.0); place(B, 120.0)
bn = snap_()
check(bn["n_standing_left_out"] == 0, "standing: buses waiting in the terminal area are not counted here (they are skipped before)")
m.anchor.pop(B.key)
check(m.standing_s(B) == 0.0, "standing: a bus the tracker has not seen yet counts as not standing")
m.anchor.clear()
place(A, p0); place(B, p0 + 100)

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

# ---- hotspots and "now vs usual" speed (faked stop-to-stop times of the AI engine)
import threading  # noqa: E402
pat0 = next(pp for pp in d.static.patterns[rid2] if len(pp.stop_ids) >= 12)
ba_pat = SimpleNamespace(stop_ids=pat0.stop_ids, stop_prog=pat0.cum)
long_k = [k for k in range(3, len(pat0.stop_ids) - 4) if pat0.cum[k + 1] - pat0.cum[k] >= 150]
check(len(long_k) >= 4, f"test setup: the demo route has {len(long_k)} usable stretches of 150 m or more")
kA, kB, kC, kD = long_k[:4]
segs = deque()
def seg(k, vid, ratio, dur=100.0, t=now - 300, rid=rid2): segs.append((t, rid, k, dur, ratio, vid))
for i in range(5): seg(kA, f"bus{i}", 2.0, dur=160.0)                    # a real hotspot: 5 buses, 2x slower
for i in range(3): seg(kB, f"bus{i}", 2.5)                               # only 3 measurements: too few
for i in range(6): seg(kC, "same_bus", 2.0)                              # many measurements but one bus
for i, r in enumerate([3.0, 3.0, 1.0, 1.0, 1.0]): seg(kD, f"bus{i}", r)  # mean 1.8 but median 1.0: one pair of very slow buses only
for i in range(8): seg(1, f"bus{i}", 3.0)                                # near the start of the route: terminal area, left out
for i in range(6): seg(kA, f"old{i}", 3.0, t=now - 3000)                 # older than 20 minutes: not counted
for i in range(10): seg(long_k[-1], f"fast{i}", 0.8, dur=30.0)           # fast, not a hotspot
f.ai_warm_min = 1
f.ai = SimpleNamespace(status=lambda t: {"city_ratio_10min": 1.25, "events_10min": 300}, last_now=now, lock=threading.RLock(),
                       pats={rid2: ba_pat}, events=SimpleNamespace(route={}, segs=segs))
hs = m.hotspots(now)
check(hs["available"] and hs["n_hotspots"] == 1, f"hotspots: only the stretch with 5 buses and a high mean AND median is found ({hs['n_hotspots']})")
h0 = hs["hotspots"][0]
check(h0["events"] == 5 and h0["buses"] == 5 and h0["ratio"] == 2.0, "hotspots: counts and mean ratio of the stretch")
check(h0["from_stop"] == pat0.names[kA] and h0["to_stop"] == pat0.names[kA + 1], "hotspots: the names of the two stops")
check(abs(h0["vs_city"] - 1.6) < 0.01, "hotspots: compared with the city number (2.0 / 1.25)")
check(len(h0["line"]) >= 2 and h0["lat"] is not None, "hotspots: a line for the map and a middle point")
m_ = pat0.cum[kA + 1] - pat0.cum[kA]
check(abs(h0["speed_kmh"] - m_ / 160 * 3.6) < 0.1 and abs(h0["usual_kmh"] - m_ / 80 * 3.6) < 0.1, "hotspots: speed now and usual speed of the stretch (normal time = time / ratio)")
check(h0["length_m"] == int(m_) and h0["routes"] and h0["route_id"] == rid2, "hotspots: length, routes and route id (for 'open route')")
f.ai_warm_min = 1000
check(not m.hotspots(now)["available"] and "warming" in m.hotspots(now)["reason"], "hotspots: not available until the AI is warm")
f.ai_warm_min = 1
segs_2 = deque(s for s in segs if s[2] != kA)
f.ai.events.segs = segs_2
check(m.hotspots(now)["n_hotspots"] == 0, "hotspots: none when no stretch qualifies")

# the line of a stretch follows the road shape when the route has one
stops_s = {"S0": ("A", 28.600, 77.200), "S1": ("B", 28.600, 77.210), "S2": ("C", 28.600, 77.220)}
line_lat = [28.600, 28.604, 28.604, 28.600, 28.600]                      # a bend between stop S0 and S1, then straight on
line_lon = [77.200, 77.203, 77.207, 77.210, 77.220]
shape_pat = ex.Pattern("SH", "0", "head", ["S0", "S1", "S2"], stops_s, line=(line_lat, line_lon), stop_prog=[0.0, 1.0, 2.0])
real_prog = [shape_pat.project(stops_s[s][1], stops_s[s][2])[1] for s in ("S0", "S1", "S2")]            # progress of each stop along the road line
shape_pat = ex.Pattern("SH", "0", "head", ["S0", "S1", "S2"], stops_s, line=(line_lat, line_lon), stop_prog=real_prog)
check(shape_pat.geometry == "shape", "test setup: a pattern with a road shape")
d.static.patterns["SH"].append(shape_pat)
d.static.stops.update(stops_s)
ln = m._stretch_line("SH", "S0", "S1")
check(ln is not None and len(ln) >= 3 and ln[0] == [28.6, 77.2], f"stretch line: follows the road shape ({len(ln)} points, starts at stop A)")
check(m._stretch_line("SH", "S1", "S2")[-1] == [28.6, 77.22], "stretch line: the second stretch ends at its last stop")
check(m._stretch_line("nope", "S0", "S1") == [[28.6, 77.2], [28.6, 77.21]] and m._stretch_line("nope", "x", "y") is None,
      "stretch line: straight line between the stops when the route is unknown, nothing when the stops are unknown")
del d.static.patterns["SH"]
for s_ in stops_s:
    del d.static.stops[s_]

# now vs usual speed
sp_path = tmp / "speed_by_hour.csv"
hr, wk = m._when(now)
sp_path.write_text("daytype,hour,median_kmh,p25_kmh,p75_kmh,observations,days\n" + f"{'weekend' if wk else 'weekday'},{hr},20.0,14.0,26.0,9000,6\n")
m.speed_table = monitor.SpeedTable(sp_path)
check(m.speed_table.loaded and m.speed_table.get(wk, hr)["median"] == 20.0 and m.speed_table.get(not wk, hr) is None, "usual speed: table read, other day type unknown")
segs3 = deque()
L = pat0.cum[kA + 1] - pat0.cum[kA]
for i in range(60): segs3.append((now - 100, rid2, kA, L / (15 / 3.6), 1.0, f"b{i}"))      # 60 stop pairs at 15 km/h
for i in range(5): segs3.append((now - 100, rid2, 1, 10.0, 1.0, f"e{i}"))                  # near the route start: left out
segs3.append((now - 100, rid2, kA, L / (200 / 3.6), 1.0, "gps"))                            # 200 km/h: an error, left out
f.ai.events.segs = segs3
sn = m.speed_now(now)
check(sn["available"] and sn["n"] == 60 and abs(sn["now_kmh"] - 15.0) < 0.1, f"speed now: median of the 60 valid stop pairs = {sn['now_kmh']} km/h")
check(sn["usual_kmh"] == 20.0 and sn["pct_vs_usual"] == -25.0 and sn["p25_kmh"] == 14.0 and sn["table_days"] == 6, "speed now: 25% below the usual 20 km/h")
f.ai.events.segs = deque(list(segs3)[:10])
sn = m.speed_now(now)
check(not sn["available"] and sn["now_kmh"] is None and "only 10" in sn["reason"], "speed now: too few stop pairs = not available, with the reason")
f.ai.events.segs = segs3
m.speed_table = monitor.SpeedTable(None)
sn = m.speed_now(now)
check(sn["available"] and sn["now_kmh"] == 15.0 and sn["usual_kmh"] is None and "build_speed_by_hour" in sn["reason"], "speed now: no usual table = the speed is shown, with a hint")
m.speed_table = monitor.SpeedTable(sp_path)

# the new numbers are recorded every minute
row = m.sample(now + 200)
check(row["sect_kmh"] == 15.0 and row["usual_kmh"] == 20.0 and row["hotspots"] == 0, "recorder: speed now, usual speed and hotspot count are in the row")
check(m.measure(now)["bunched"] is None or isinstance(m.measure(now)["bunched"], int), "recorder: the bunched count is a number, or empty when unknown")

# a file of the previous version (13 columns) is upgraded, not broken
old = tmp / "old_live"
old.mkdir()
mo = Monitor(d, 60, old)
pf = mo._file(now)
old_cols = monitor.COLUMNS[:13]
pf.write_text(",".join(old_cols) + "\n" + ",".join(str(x) for x in [now - 600, 100, 80, 20, 0, 0, 100.0, 10, 20, "", 0, 18.0, 0]) + "\n")
mo.sample(now)
rows_ = list(csv.DictReader(open(pf)))
check(len(rows_) == 2 and list(rows_[0]) == monitor.COLUMNS, "old file: the header is upgraded to the new columns")
check(rows_[0]["buses"] == "100" and rows_[0]["sect_kmh"] == "" and rows_[1]["buses"] == str(len(f.buses)), "old file: old rows are kept (new cells empty), the new row is added")
mo2 = Monitor(d, 60, old)
check(mo2.load(now + 5) == 2 and mo2.rows[0]["sect_kmh"] is None, "old file: it is read back after the upgrade")
f.ai = None

# ---- everything for the pane
f.assignment = orig_assignment
lv = d.monitor_live()
check({"now", "slow_routes", "bunching", "halted", "hotspots", "speed", "recorder", "live"} <= set(lv), "monitor_live: all parts are there")
check(not lv["hotspots"]["available"] and not lv["speed"]["available"], "monitor_live: hotspots and speed are 'not available' without the AI engine")
check(d.monitor_live() is lv, "monitor_live: cached until the next feed snapshot")
f.snap += 1
check(d.monitor_live() is not lv, "monitor_live: refreshed after a new snapshot")
check(d.monitor_history(30)["n"] >= 1, "monitor_history: works through the engine")
check(str(tmp) in lv["recorder"]["folder"] or "dash_live_monitor" in lv["recorder"]["folder"], "recorder: demo and tests never write into data/live_monitor")

print(f"\nAll {ok} checks passed.")
