"""
collect.py - the collector inside the web dashboard (page /collector).

It does NOT download anything itself. The dashboard already downloads the live feed every few seconds for its map; this file
only listens to those downloads (a "tap" on the feed source) and, when the switch on the collector page is ON, hands every
download to the SAME Collector class that the terminal collector (collector/otd_collector.py) uses. So the rules, the files
(data/clean, data/health, data/raw), the skip reasons and the health columns are exactly the same as in the terminal collector,
and the feed is asked only once per refresh, with the switch on or off.

  TapLiveSource / TapDemoSource   the dashboard's feed sources, with a copy of every download sent to the service
  TapFeeds                        what the Collector needs to know about the feed (main or fallback), taken from the dashboard
  CollectorService                the switch: start, stop, pause, resume, state as JSON for the page
  attach(dash)                    swaps the dashboard's feed sources for the tap versions (called once from Dash.start)

The switch is OFF whenever the dashboard starts. Only one collector may write into a data folder at a time (a lock file,
see acquire_lock in otd_collector.py), so the terminal collector and this one cannot save the same pings twice.
Nothing here may ever stop the dashboard: every error is caught and shown on the collector page.
"""
import atexit
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
for _p in (ROOT, ROOT / "explorer", ROOT / "collector"):          # the same way as dashboard/core.py finds the explorer (one module object, not two copies)
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import otd_collector as oc  # noqa: E402
import delhi_bus_tui as ex  # noqa: E402

REUSE_NOTE = ("The collector does not download anything itself: it saves the same downloads the dashboard already makes for its map, "
              "so the feed is asked only once per refresh, with the switch on or off.")


class TapLiveSource(ex.LiveSource):
    """The explorer's LiveSource, unchanged, plus a copy of each download for the collector service."""
    def __init__(self, source, key, service):
        super().__init__(source, key)
        self.service, self._raw, self._latency = service, None, 0.0

    def http_get(self):
        t0 = time.time()
        content = super().http_get()                  # raises for a rejected key, HTTP 429, text instead of a feed ...
        self._raw, self._latency = content, time.time() - t0
        return content

    def fetch(self):
        self._raw = None
        try:
            rows, hts = super().fetch()
        except Exception as e:
            self.service.on_error(e, self.source)
            raise
        self.service.on_download(self.source, rows, hts, self._latency, self._raw)
        return rows, hts


class TapDemoSource(ex.DemoSource):
    """The demo source (made-up buses), tapped the same way. There is no raw file and no HTTP in demo mode."""
    service = None
    name = "tstack"

    def fetch(self):
        rows, hts = super().fetch()
        if self.service is not None:
            self.service.on_download(self.name, rows, hts, 0.0, None)
        return rows, hts


class TapFeeds:
    """What the Collector class asks its 'feeds' object (primary, active, trying, mark ...), answered from the dashboard's feed manager."""
    def __init__(self, dash):
        self.dash = dash
        self.trying, self.just_switched, self.note = self.primary, False, ""
        self._last_active = None

    @property
    def primary(self):
        return getattr(self.dash.source, "primary", "otd" if self.dash.using_otd else "tstack")

    @property
    def active(self):
        return getattr(self.dash.source, "active", self.primary)

    @property
    def sources(self):
        return getattr(self.dash.source, "sources", None) or {self.primary: None}

    def refresh(self):
        a = self.active
        if self._last_active is not None and a != self._last_active:
            self.just_switched = True
            self.note = f"{oc.LABEL[self._last_active]} had problems, now using {oc.LABEL[a]}." if a != self.primary \
                else f"{oc.LABEL[self.primary]} works again, switched back to it."
        self._last_active = a

    def mark(self, ok):                               # the dashboard's own feed manager does the marking
        pass

    def state_text(self):
        if self.active == self.primary:
            return f"{oc.LABEL[self.active]} (main)" + ("" if len(self.sources) > 1 else ", no fallback")
        return f"{oc.LABEL[self.active]} (FALLBACK, {oc.LABEL[self.primary]} had problems)"


class CollectorService:
    def __init__(self, dash, data_dir=None):
        self.dash = dash
        self.data_dir = Path(data_dir) if data_dir else ROOT / ("data_demo" if dash.demo else "data")
        self.col = None
        self.feeds = TapFeeds(dash)
        self.on = False              # the switch
        self.ready = False           # false while the memory of already saved pings is being read
        self.paused = False
        self.error = None            # why the switch could not be turned on
        self.save_raw = False
        self.started = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ the switch
    @property
    def recording(self):
        return self.on and self.ready and not self.paused

    def start(self, save_raw=False):
        with self._lock:
            if self.on:
                return self.state()
            self.error = None
            if getattr(self.dash, "source", None) is None:
                self.error = self.dash.live_error or "the dashboard has no live feed (no API key found), so there is nothing to save."
                return self.state()
            problem = oc.acquire_lock(self.data_dir, "the web dashboard (collector page)")
            if problem:
                self.error = "Not started: " + problem
                return self.state()
            atexit.register(oc.release_lock, self.data_dir)
            self.col = oc.Collector(self.feeds, None, self.data_dir, max(oc.MIN_INTERVAL, self.dash.refresh), save_raw=bool(save_raw))
            self.save_raw, self.paused, self.ready, self.on, self.started = bool(save_raw), False, False, True, time.time()
            self.feeds._last_active = None
            self.feeds.just_switched = False
            threading.Thread(target=self._prepare, args=(self.col,), daemon=True).start()
            return self.state()

    def _prepare(self, col):
        """Slow part, in the background: the GTFS ids (for the match columns) and the memory of what today's file already holds."""
        try:
            col.static = oc.load_static(self.dash.gtfs) if not self.dash.demo else None
        except Exception as e:
            col.log(f"Could not read the GTFS ids (the match columns will stay empty): {e}", "warn")
        try:
            col.seed_last_seen()
        except Exception as e:
            col.log(f"Could not read today's file: {e}", "warn")
        col.log(f"Recording ON: saving the dashboard's downloads into {self.data_dir}/ (same rules as the terminal collector).")
        if self.col is col and self.on:
            self.ready = True

    def stop(self):
        with self._lock:
            if self.on and self.col is not None:
                self.col.log("Recording OFF.")
            self.on, self.ready, self.paused = False, False, False
            oc.release_lock(self.data_dir)

    def pause(self, paused=True):
        if self.on and self.col is not None:
            self.paused = bool(paused)
            self.col.log("Paused (downloads are not saved)." if paused else "Resumed.")

    def set_raw(self, on):
        self.save_raw = bool(on)
        if self.col is not None:
            self.col.save_raw = bool(on)
            self.col.log("Saving the untouched downloads in data/raw: " + ("ON" if on else "OFF"))

    def fetch_now(self):
        self.dash.ctl.force.set()                     # the dashboard's own refresh trigger

    # ------------------------------------------------------------ downloads of the dashboard arrive here
    def on_download(self, src, rows, hts, latency, raw):
        if not self.recording:
            return
        try:
            self.feeds.trying = src
            self.feeds.refresh()
            now = time.time()
            self.col.interval = max(oc.MIN_INTERVAL, self.dash.refresh)
            self.col.ingest({"rows": rows, "status": 200, "bytes": len(raw) if raw else 0, "latency": latency,
                             "header_ts": hts, "raw": raw, "source": src})
            self.col.next_at = now + self.col.interval
        except Exception as e:                        # the dashboard's map must never suffer from the collector
            try:
                self.col.log("Unexpected error while saving: " + oc.redact(f"{type(e).__name__}: {e}")[:150], "err")
            except Exception:
                pass
        finally:
            self.feeds.just_switched = False

    def on_error(self, e, src):
        if not self.recording:
            return
        try:
            self.feeds.trying = src
            self.feeds.refresh()
            self.col.ingest_error(e, src)
        except Exception:
            pass
        finally:
            self.feeds.just_switched = False

    # ------------------------------------------------------------ for the page
    def state(self):
        c, now = self.col, time.time()
        out = {"available": True, "on": self.on, "ready": self.ready, "paused": self.paused, "recording": self.recording, "error": self.error,
               "demo": self.dash.demo, "folder": str(self.data_dir), "save_raw": self.save_raw, "reuse_note": REUSE_NOTE,
               "refresh_s": max(oc.MIN_INTERVAL, self.dash.refresh), "started": self.started,
               "running_min": None if not (self.on and self.started) else int((now - self.started) // 60),
               "next_in_s": round(self.dash._next_in(now), 1), "feed": None, "last": None, "totals": None, "skipped": [], "events": [],
               "files": self._files(), "lock": self._lock_info()}
        if c is None:
            return out
        out["feed"] = {"text": self.feeds.state_text(), "fallback": self.feeds.active != self.feeds.primary}
        rep = c.report
        if rep:
            out["last"] = {"time": oc.ist_clock(rep["time"]), "ok": rep["ok"], "kept": rep["kept"], "total": rep["total"], "flagged": rep["flagged"],
                           "stages": [{"name": n, "status": s, "detail": d, "explain": oc.EXPLAIN.get(n, "")} for n, s, d in rep["stages"]]}
        s = c.stats
        est = c.per_day_estimate()
        out["totals"] = {"polls": s["polls"], "ok": s["ok"], "failed": s["failed"], "empty": s["empty"], "saved": s["saved"],
                         "buses": len(c.vehicles), "disk_mb": round(s["bytes"] / 1e6, 1), "per_day_gb": None if not est else round(est / 1e9, 2),
                         "by_feed": {k: {"polls": c.polls_by_source[k], "rows": c.rows_by_source[k], "label": oc.LABEL[k]} for k in ("tstack", "otd")}}
        out["skipped"] = [{"key": k, "count": v, "reason": oc.REASONS[k]} for k, v in c.rejects.most_common()]
        if c.flags:
            out["flagged"] = {"count": sum(c.flags.values()), "reason": f"kept but flagged: moved faster than {oc.JUMP_KMH} km/h"}
        out["events"] = [{"time": oc.ist_clock(t), "level": lvl, "msg": msg} for t, lvl, msg in list(c.events)[-30:][::-1]]
        return out

    def _files(self):
        """Today's files in the data folder (they may have been started by the terminal collector earlier today)."""
        day = oc.ist_date(time.time())
        res = {"date": day}
        for sub, name in (("clean", f"{day}.csv.gz"), ("health", f"{day}.csv")):
            p = self.data_dir / sub / name
            try:
                res[sub] = {"path": f"{self.data_dir.name}/{sub}/{name}", "mb": round(p.stat().st_size / 1e6, 2), "modified": oc.ist_clock(p.stat().st_mtime)}
            except OSError:
                res[sub] = None
        return res

    def _lock_info(self):
        try:
            import json
            return json.loads((self.data_dir / oc.LOCK_NAME).read_text())
        except Exception:
            return None


def attach(dash):
    """Called once from Dash.start(): creates the (switched off) service and puts the taps into the dashboard's feed source."""
    svc = CollectorService(dash, getattr(dash, "collect_dir", None))
    src = dash.source
    if src is None:
        dash.collector = svc
        return svc
    if isinstance(src, ex.DemoSource):
        tap = TapDemoSource.__new__(TapDemoSource)
        tap.__dict__.update(src.__dict__)
        tap.service, tap.name = svc, "otd" if dash.using_otd else "tstack"
        dash.source = tap
    elif hasattr(src, "sources"):
        for name, s in list(src.sources.items()):
            if isinstance(s, ex.LiveSource):
                src.sources[name] = TapLiveSource(s.source, s.key, svc)
    dash.collector = svc
    return svc
