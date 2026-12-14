"""Tests for the collector inside the dashboard (dashboard/collect.py, page /collector) with fake feeds: no keys, no network.
Run from the project folder:   uv run python dashboard/test_collector.py
The real feed, real API keys and the real protobuf decoding cannot run in the sandbox: the parts around them are tested with
fake downloads. Check on the Mac with the live feed (README, collector page).
"""
import csv
import gzip
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard import collect, core  # noqa: E402

ex, oc = core.ex, collect.oc
ok = 0


def check(cond, text):
    global ok
    assert cond, "FAILED: " + text
    ok += 1
    print("  ok  ", text)


def read_gz(path):
    with gzip.open(path, "rt", newline="") as fh:
        return list(csv.reader(fh))


def new_dash(folder):
    d = core.Dash(demo=True, refresh=10, collect_dir=folder)
    d.start(background=False)
    return d


def turn_on(svc, **kw):
    s = svc.start(**kw)
    for _ in range(100):
        if svc.ready:
            break
        time.sleep(0.05)
    return s


day = oc.ist_date(time.time())
tmp = Path(tempfile.mkdtemp(prefix="test_collector_"))

# ---- the switch is OFF by default and nothing is written while it is off
f1 = tmp / "a"
d = new_dash(str(f1))
svc = d.collector
check(svc is not None and type(d.source).__name__ == "TapDemoSource", "the dashboard's feed source is tapped")
for _ in range(3):
    d.source.fetch()
check(not svc.on and not svc.recording and svc.col is None, "default: switch OFF")
check(not (f1 / "clean").exists() and not (f1 / oc.LOCK_NAME).exists(), "OFF: no file and no lock are created")
st = svc.state()
check(st["on"] is False and st["totals"] is None and st["files"]["clean"] is None and "asked only once" in st["reuse_note"], "state while off (and the 'asked only once' note)")
check(d.status()["recording"] is False and d.status()["collector"] is True, "status: not recording")

# ---- turn ON: the downloads of the dashboard are saved
turn_on(svc)
check(svc.on and svc.ready and svc.recording and (f1 / oc.LOCK_NAME).exists(), "ON: recording, lock file created")
check(d.status()["recording"] is True, "status: recording")
for _ in range(3):
    d.source.fetch()
st = svc.state()
rows = read_gz(f1 / "clean" / f"{day}.csv.gz")
check(rows[0] == oc.COLUMNS and len(rows) - 1 == st["totals"]["saved"] > 0, f"clean file has the TUI header and {len(rows) - 1} rows (same count as the page)")
hl = list(csv.DictReader(open(f1 / "health" / f"{day}.csv")))
check(len(hl) == 3 and list(hl[0].keys()) == oc.HEALTH_COLUMNS and hl[0]["http_status"] == "200", "health file: one row per poll, same columns as the TUI collector")
check([x["name"] for x in st["last"]["stages"]] == ["FETCH", "DECODE", "VALIDATE", "SAVE", "HEALTH"] and all(x["explain"] for x in st["last"]["stages"]), "last poll: the 5 stages with their explanations")
check(sum(k["count"] for k in st["skipped"]) > 0 and all(k["reason"] for k in st["skipped"]), "skip reasons are listed with their text")
check(st["totals"]["polls"] == 3 and st["feed"]["text"].startswith("Transport Stack"), "totals and the feed that is in use")

# ---- pause / resume / raw / stop
n0 = svc.state()["totals"]["polls"]
svc.pause()
d.source.fetch()
check(svc.state()["totals"]["polls"] == n0 and svc.state()["paused"] and not svc.recording, "paused: downloads are not saved")
svc.pause(False)
d.source.fetch()
check(svc.state()["totals"]["polls"] == n0 + 1, "resumed: saving again")
svc.set_raw(True)
d.source.fetch()
check(svc.col.save_raw is True, "raw switch reaches the collector (demo downloads have no raw file to keep)")
svc.stop()
polls = svc.state()["totals"]["polls"]
d.source.fetch()
check(not svc.on and not (f1 / oc.LOCK_NAME).exists() and svc.state()["totals"]["polls"] == polls, "OFF again: lock removed, nothing more is saved")

# ---- same rules as the terminal collector: the same download gives the same saved rows
rows_in = d.source.fetch()[0]
f = {"rows": rows_in, "status": 200, "bytes": 1000, "latency": 0.1, "header_ts": None, "raw": None, "source": "tstack"}
a, b = tmp / "tui", tmp / "web"
src = {"tstack": oc.FakeSource("tstack", [])}
col_a = oc.Collector(oc.FeedManager("tstack", src), None, a, 15)
col_a.feeds.fetch = lambda: dict(f)                      # the terminal collector's own poll, with this download
col_a.feeds.trying = "tstack"
col_a.cycle()
col_b = oc.Collector(oc.FeedManager("tstack", src), None, b, 15)
col_b.ingest(dict(f))                                    # what the dashboard does with the same download
ra, rb = read_gz(a / "clean" / f"{day}.csv.gz"), read_gz(b / "clean" / f"{day}.csv.gz")
skip = {oc.COLUMNS.index("fetched_at"), oc.COLUMNS.index("age_s")}
same = len(ra) == len(rb) and all([v for i, v in enumerate(x) if i not in skip] == [v for i, v in enumerate(y) if i not in skip] for x, y in zip(ra, rb))
check(len(ra) > 1 and same and col_a.rejects == col_b.rejects, f"terminal collector and dashboard save the same rows and skip the same ({len(ra) - 1} rows)")

# ---- continue the files of the terminal collector (same day), one header, no double saving
f2 = tmp / "b"
tui = oc.Collector(oc.FeedManager("tstack", {"tstack": oc.FakeSource("tstack", [])}), None, f2, 15)
tui.ingest(dict(f))
saved_tui = len(read_gz(f2 / "clean" / f"{day}.csv.gz")) - 1
d2 = new_dash(str(f2))
os.utime(f2 / "clean" / f"{day}.csv.gz", (time.time() - 120,) * 2)          # the terminal collector stopped two minutes ago
turn_on(d2.collector)
check(d2.collector.col.last_seen and len(d2.collector.col.last_seen) > 0, "start: remembers the buses the terminal collector already saved today")
d2.collector.col.ingest(dict(f))                                              # the very same pings again
rows2 = read_gz(f2 / "clean" / f"{day}.csv.gz")
check(len(rows2) - 1 == saved_tui and sum(1 for r in rows2 if r == oc.COLUMNS) == 1, "the same pings are not saved twice, and the file still has one header")
g = [dict(x) for x in rows_in]
for x in g:
    x["timestamp"] = str(int(float(x.get("timestamp", time.time())) + 5))
d2.collector.col.ingest({**f, "rows": g})
check(len(read_gz(f2 / "clean" / f"{day}.csv.gz")) - 1 > saved_tui, "new pings are appended to the same file")
d2.collector.stop()

# ---- only one collector at a time
f3 = tmp / "c"
d3 = new_dash(str(f3))
f3.mkdir(exist_ok=True)
(f3 / oc.LOCK_NAME).write_text(json.dumps({"pid": os.getppid(), "who": "the TUI collector", "started": time.time()}))
s3 = d3.collector.start()
check(not s3["on"] and "already saving" in (s3["error"] or "") and "TUI collector" in s3["error"], "refused while another collector holds the lock")
(f3 / oc.LOCK_NAME).write_text(json.dumps({"pid": 999999, "who": "dead", "started": time.time()}))
check(turn_on(d3.collector)["on"], "a lock left by a dead process is ignored")
d3.collector.stop()
f4 = tmp / "d"
(f4 / "clean").mkdir(parents=True)
(f4 / "clean" / f"{day}.csv.gz").write_bytes(b"x")                              # written just now by an older collector without a lock
d4 = new_dash(str(f4))
s4 = d4.collector.start()
check(not s4["on"] and "probably running" in (s4["error"] or ""), "refused when today's file was just written by a collector without a lock")

# ---- real feed sources are tapped, failures reach the health file, nothing breaks the dashboard
fm = ex.FeedManager("tstack", {"tstack": "k1", "otd": "k2"}, ex.Fleet.__new__(ex.Fleet), True)
fake = type("D", (), {})()
fake.source, fake.demo, fake.using_otd, fake.refresh, fake.gtfs, fake.ctl = fm, False, False, 15, "x", None
f5 = tmp / "e"
svc5 = collect.attach(fake)
svc5.data_dir = f5
check(all(isinstance(s, collect.TapLiveSource) for s in fm.sources.values()) and set(fm.sources) == {"tstack", "otd"}, "attach: both feed sources of the feed manager are tapped")
real_http, real_fetch = ex.LiveSource.http_get, ex.LiveSource.fetch
try:
    box = {"fail": False}

    def fake_http(self):
        if box["fail"]:
            raise RuntimeError("HTTP 429: too many requests. Increase --refresh.")
        return b"PB-BYTES"

    def fake_fetch(self):                                      # the explorer's fetch, without the protobuf decoding
        self.http_get()
        return [dict(x) for x in rows_in], 1234

    ex.LiveSource.http_get, ex.LiveSource.fetch = fake_http, fake_fetch
    fm.sources["tstack"].fetch()
    check(not f5.exists(), "feed source, switch OFF: the download is returned and nothing is saved")
    fake.collector = svc5
    svc5.col = oc.Collector(svc5.feeds, None, f5, 15, save_raw=True)
    svc5.on = svc5.ready = True
    rows_back, hts = fm.sources["tstack"].fetch()
    check(rows_back and hts == 1234, "feed source: the dashboard still gets its rows and header time unchanged")
    check(svc5.col.stats["ok"] == 1 and svc5.col.stats["saved"] > 0, "feed source: the download reached the collector")
    raws = list((f5 / "raw").glob("*/*.pb.gz"))
    check(len(raws) == 1 and gzip.open(raws[0]).read() == b"PB-BYTES", "raw switch: the untouched download is kept in data/raw/")
    box["fail"] = True
    try:
        fm.sources["tstack"].fetch()
        raised = False
    except RuntimeError:
        raised = True
    hrows = list(csv.DictReader(open(f5 / "health" / f"{day}.csv")))
    check(raised and svc5.col.stats["failed"] == 1 and "429" in hrows[-1]["error"], "a failed download: the error still reaches the dashboard, and the health file gets the error row")
finally:
    ex.LiveSource.http_get, ex.LiveSource.fetch = real_http, real_fetch

fm.active = "otd"
svc5.feeds.refresh()
svc5.feeds._last_active = "tstack"
svc5.feeds.refresh()
check(svc5.feeds.just_switched and "now using" in svc5.feeds.note and svc5.feeds.state_text().startswith("OTD (FALLBACK"), "a switch to the fallback feed is noticed from the dashboard's feed manager")

# ---- a broken collector must never stop the dashboard
d6 = new_dash(str(tmp / "f"))
turn_on(d6.collector)
d6.collector.col.ingest = lambda f: 1 / 0
d6.source.fetch()
check(any("Unexpected error" in e["msg"] for e in d6.collector.state()["events"]), "an error inside the collector is logged on the page and does not reach the dashboard")
d6.collector.stop()
d7 = core.Dash(demo=True, collect_dir=str(tmp / "g"))
d7.start(background=False)
d7.source = None
d7.collector.dash = d7
d7.live_error = "no TSTACK key"
s7 = d7.collector.start()
check(not s7["on"] and "no TSTACK key" in s7["error"], "no live feed (no key): says so instead of turning on")

# ---- the refresh time can be changed while running, for the dashboard and the collector together
import threading  # noqa: E402
d8 = new_dash(str(tmp / "h"))
check(d8.refresh == 10 and d8.set_refresh(25) == 25 and d8.refresh == 25, "set_refresh: new refresh time is used")
check(d8.set_refresh(3) == 10 and d8.set_refresh(9999) == 300 and d8.set_refresh(14.6) == 15, "set_refresh: kept between 10 and 300 seconds")
turn_on(d8.collector)
d8.set_refresh(40)
d8.source.fetch()
check(d8.collector.state()["refresh_s"] == 40 and d8.collector.col.interval == 40, "collector page and collector follow the same refresh time")
d8.collector.stop()
fo = core._Force()
val = {"s": 100}
fo.interval_fn = lambda: val["s"]
done = {}
th = threading.Thread(target=lambda: done.update(t=(lambda r: (time.time(), r))(fo.wait(100))))
t0 = time.time(); th.start()
time.sleep(0.8); val["s"] = 2                                              # a shorter time is used by the wait that is already running
th.join(6)
check(not th.is_alive() and 1.5 < done["t"][0] - t0 < 3.5 and done["t"][1] is False, f"a running wait uses the new refresh time at once ({done['t'][0] - t0:.1f} s instead of 100 s)")
fo2 = core._Force()
fo2.interval_fn = lambda: 100
th2 = threading.Thread(target=lambda: done.update(r=fo2.wait(100)))
th2.start(); time.sleep(0.6); fo2.set(); th2.join(3)
check(not th2.is_alive() and done["r"] is True, "fetch now still wakes the wait at once")

print(f"\nAll {ok} checks passed.")
