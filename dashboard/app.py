"""
app.py - the dashboard API (FastAPI) and the web page.

Start it from the project folder (the one that has explorer/, eta/, gtfs/), the same way as the hackathon project:
    uv run uvicorn dashboard.app:app --reload              live (keys in .env, gtfs/ folder, models/ and data/eta_table.csv.gz)
    DASH_DEMO=1 uv run uvicorn dashboard.app:app --reload  fake buses, no keys and no GTFS files needed
or with options (--demo, --no-ai, --using-otd ...):   uv run python dashboard/run.py --demo
Then open  http://127.0.0.1:8000/       (the web page)
and        http://127.0.0.1:8000/docs   (every endpoint, try them by hand)

All the work is done in dashboard/core.py. This file only turns it into web endpoints.
"""
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402

from dashboard import history as hist  # noqa: E402
from dashboard.core import BadRequest, Dash, NotFound  # noqa: E402

AREA = (26.5, 31.2, 75.5, 78.6)       # lat min, lat max, lon min, lon max (wider than Delhi on purpose: inter-state routes)
state = {"dash": None, "history": None}


def _flag(name):
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes")


@asynccontextmanager
async def lifespan(app):
    # settings come from environment variables, which dashboard/run.py sets from its options
    state["dash"] = Dash(
        demo=_flag("DASH_DEMO"), using_otd=_flag("DASH_USING_OTD"), use_ai=not _flag("DASH_NO_AI"),
        use_shapes=not _flag("DASH_NO_SHAPES"), eta=os.getenv("DASH_ETA", "history"),
        refresh=int(os.getenv("DASH_REFRESH", "15")),
        gtfs=os.getenv("DASH_GTFS") or None, models=os.getenv("DASH_MODELS") or None,
        eta_table=os.getenv("DASH_ETA_TABLE") or None, headways=os.getenv("DASH_HEADWAYS") or None,
        monitor_every=float(os.getenv("DASH_MONITOR_EVERY") or 60), monitor_dir=os.getenv("DASH_MONITOR_DIR") or None)
    state["dash"].start()
    # the History tab only reads the tables of analytics/monitor_analytics.py; in demo mode it looks in data_demo/ (never in the real data/)
    folder = os.getenv("DASH_ANALYTICS") or (ROOT / ("data_demo" if state["dash"].demo else "data") / "analytics")
    state["history"] = hist.History(folder)
    yield
    state["dash"].stop()


DESCRIPTION = """
Delhi bus dashboard (M.Tech dissertation): **stop board** and **journey planner**.

Stop board: for every bus coming to a stop, the ETA (AI estimate with a 10-90% range when the AI is warm, otherwise typical
past travel times), stops away, vehicle number and where the bus is.

Journey planner: up to 3 options (walk, bus, transfer, walk). Ride times come from our own collected data (history table,
road shapes). For trips starting **now** they are scaled by the live traffic number and the waiting time is the time until
the next live bus. Main endpoint: `GET /journeys?from=28.6139,77.2090&to=stop:<stop_id>&depart=now`

No lateness against the timetable is claimed anywhere, because trip ids do not link reliably to the timetable.
"""

app = FastAPI(title="Delhi bus dashboard", version="0.1", description=DESCRIPTION, lifespan=lifespan)


def dash():
    return state["dash"]


def _ask(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotFound as e:
        raise HTTPException(404, str(e))
    except BadRequest as e:
        raise HTTPException(400, str(e))


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "dashboard" / "web" / "index.html")


@app.get("/collector", include_in_schema=False)
def collector_page():
    return FileResponse(ROOT / "dashboard" / "web" / "collector.html")


def _collector():
    c = dash().collector
    if c is None:
        raise HTTPException(404, "the collector is not available in this dashboard (see the notes in /live/status)")
    return c


@app.get("/collector/state", summary="The collector page: switch, last poll, totals, skip reasons, event log, today's files")
def collector_state():
    return _collector().state()


@app.post("/collector/start", summary="Turn recording ON (it is OFF whenever the dashboard starts): save the dashboard's downloads like the terminal collector")
def collector_start(raw: bool = Query(False, description="also keep every untouched download in data/raw/ (large)")):
    return _collector().start(save_raw=raw)


@app.post("/collector/stop", summary="Turn recording OFF")
def collector_stop():
    c = _collector()
    c.stop()
    return c.state()


@app.post("/collector/pause", summary="Pause or resume saving without turning the collector off")
def collector_pause(paused: bool = Query(True)):
    c = _collector()
    c.pause(paused)
    return c.state()


@app.post("/collector/raw", summary="Save the untouched downloads in data/raw/ (on or off)")
def collector_raw(on: bool = Query(...)):
    c = _collector()
    c.set_raw(on)
    return c.state()


@app.post("/collector/fetch", summary="Ask the dashboard for a new download now")
def collector_fetch():
    c = _collector()
    c.fetch_now()
    return c.state()


@app.get("/health", summary="What is loaded (stops, routes, history table)")
def health():
    return dash().health()


@app.get("/live/status", summary="Live feed, AI ETA state and notes (used by the status pill)")
def live_status():
    return dash().status()


@app.post("/live/refresh", summary="Change the time between two feed requests (dashboard and collector together; 10 to 300 s)")
def live_refresh(seconds: int = Query(..., ge=10, le=300)):
    return {"refresh_s": dash().set_refresh(seconds)}


@app.get("/live/stop", summary="Buses coming to one stop, soonest first")
def live_stop(stop_id: str = Query(..., description="GTFS stop_id"),
              max_buses: int = Query(8, ge=1, le=30),
              route: Optional[str] = Query(None, description="only this route: route_id or short name, e.g. 534"),
              route_id: Optional[str] = Query(None, description="same as route (the name the web page uses)"),
              pattern: Optional[str] = Query(None, description="only this direction, as 'route_id|direction' (from a journey leg)")):
    return _ask(dash().stop_board, stop_id, max_buses, route or route_id, pattern)


@app.get("/stops", summary="Find stops by name (every word must appear in the name)")
def stops(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=50)):
    return dash().search_stops(q, limit)


@app.get("/stops/near", summary="Stops close to a point, nearest first")
def stops_near(lat: float = Query(..., ge=AREA[0], le=AREA[1]), lon: float = Query(..., ge=AREA[2], le=AREA[3]),
               n: int = Query(8, ge=1, le=20), max_m: int = Query(1500, ge=100, le=5000)):
    return dash().stops_near(lat, lon, n, max_m)


@app.get("/stops/in", summary="Stops inside a map window (the page uses it when zoomed in)")
def stops_in(south: float = Query(..., ge=AREA[0], le=AREA[1]), north: float = Query(..., ge=AREA[0], le=AREA[1]),
             west: float = Query(..., ge=AREA[2], le=AREA[3]), east: float = Query(..., ge=AREA[2], le=AREA[3]),
             limit: int = Query(1500, ge=1, le=3000)):
    return dash().stops_in(south, west, north, east, limit)


@app.get("/route/pattern", summary="Road line and stops of one route direction (for the map)")
def route_pattern(pattern: str = Query(..., description="'<route_id>|<direction>', given in every bus row of /live/stop")):
    return _ask(dash().route_pattern, pattern)


@app.get("/buses", summary="All live buses (small rows for the map)",
         description="Every bus of the feed with position, route and ping age. route = route short name or route_id (e.g. 764UP): only that route. "
                     "matched=false means the bus could not be linked to a route of the static GTFS.")
def buses(route: Optional[str] = Query(None, description="route short name or route_id, e.g. 764UP")):
    return _ask(dash().all_buses, route)


@app.get("/feed/check", summary="Do the IDs of the feed match our static GTFS? (match rates and field census)")
def feed_check():
    return _ask(dash().feed_check)


@app.get("/buses/unresolved", summary="Live buses that cannot be matched to a route of the static GTFS")
def buses_unresolved():
    return _ask(dash().unresolved_list)


@app.get("/monitor/live", summary="Live monitoring: slow routes, bunching, long gaps, halted buses, numbers of now",
         description="Everything the Analytics Monitor shows besides the charts. Bunched = two neighbouring buses of the same route and "
                     "direction closer in time than 25% of the usual gap. Long gap = more than 2x the usual gap (only 'possible': a bus "
                     "missing from the feed looks like a gap). Halted = within 30 m for 5 minutes or more, away from the route ends.")
def monitor_live():
    return _ask(dash().monitor_live)


@app.get("/monitor/history", summary="Live monitoring history: one row per minute (city pulse), up to 24 hours")
def monitor_history(minutes: int = Query(180, ge=5, le=1440)):
    return _ask(dash().monitor_history, minutes)


def history():
    return state["history"]


@app.get("/history/summary", summary="History tab: numbers and charts of all collected days (from data/analytics/)",
         description="Reads the tables made by analytics/monitor_analytics.py (the same numbers as the report). Nothing is calculated from raw data. "
                     "`available` is false when data/analytics/ has no tables yet; `command` then says how to make them.")
def history_summary():
    return _ask(history().summary)


@app.get("/history/routes", summary="History tab: routes ranked by spacing, bunching, extra waiting time or predictability",
         description="Only routes with at least 30 different bus pairs are ranked (buffer index: at least 10 stop pairs). `q` matches the route name or ID.")
def history_routes(sort: str = Query("cv", description="cv, bunched, regular, wait, headway or buffer"), q: str = Query(""), limit: int = Query(10, ge=1, le=200)):
    try:
        st = dash().static
        return history().routes(sort, q, limit, label=hist.label_fn(dash()), known=(lambda r: r in st.routes) if st is not None else None)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/history/route", summary="One route's history card: spacing, bunching, reliability, slow windows, long halts, slowest sections",
         description="Used by the card in the Buses tab. `found` is false when the route ID was not seen in the collected days.")
def history_route(route_id: str = Query(..., min_length=1)):
    rid = route_id.strip()
    if dash().static is not None and rid not in dash().static.routes:        # a name such as '764 up' is accepted too
        hit = dash()._routes_matching(rid)
        if hit:
            rid = hit[0]
    return _ask(history().route, rid, hist.label_fn(dash()), hist.route_line_fn(dash()))


@app.get("/history/hotspots", summary="History tab: stop pairs that are slow on 3 or more routes (all collected days)")
def history_hotspots(limit: int = Query(10, ge=1, le=100)):
    return _ask(history().hotspots, limit, hist.pair_line_fn(dash()))


@app.get("/history/stops", summary="History tab: busiest stops (passes per day in the collected hours)")
def history_stops(limit: int = Query(10, ge=1, le=100)):
    return _ask(history().stops, limit, hist.stop_fn(dash()))


@app.get("/history/bunch_places", summary="History tab: stops with most bunched gaps (needs data/analytics/bunching_by_stop.csv)",
         description="Made by `uv run python analysis/bunching_places.py`. `ends=false` leaves out the first and last 3 stops of a route (terminal queues). "
                     "Stops with fewer than 100 measured gaps are not listed.")
def history_bunch_places(limit: int = Query(10, ge=1, le=100), ends: bool = Query(False)):
    return _ask(history().bunch_places, limit, ends, hist.stop_fn(dash()))


@app.get("/history/halt_places", summary="History tab: stop pairs where most long halts happened",
         description="`ends=false` leaves out halts at the first and last 3 stops of a route (terminal queues are normal).")
def history_halt_places(limit: int = Query(10, ge=1, le=100), ends: bool = Query(False)):
    return _ask(history().halt_places, limit, ends, hist.stop_fn(dash()), hist.pair_line_fn(dash()))


@app.get("/history/halts", summary="History tab: long halts by kind and length, routes with most halts and slow windows")
def history_halts():
    return _ask(history().halts, hist.label_fn(dash()))


@app.get("/buses/search", summary="Find a bus by its number plate (whole plate or last digits)")
def buses_search(q: str = Query(..., min_length=1, description="e.g. DL1PC1042 or 1042"), limit: int = Query(10, ge=1, le=30)):
    return _ask(dash().search_buses, q, limit)


@app.get("/bus", summary="One bus: route, direction, speed, progress, next stops with ETA, all feed fields")
def bus(vehicle: str = Query(..., description="vehicle key as shown in /buses, e.g. DL1PC1042")):
    return _ask(dash().bus_detail, vehicle)


@app.get("/routes", summary="Search routes by name")
def routes(q: str = Query(..., min_length=1, description="e.g. 764 or 764UP"), limit: int = Query(10, ge=1, le=30)):
    return _ask(dash().search_routes, q, limit)


@app.get("/route/detail", summary="One route: both directions with road line and stops, plus every live bus on it")
def route_detail(route_id: str = Query(..., description="route_id or short name, e.g. 764UP")):
    return _ask(dash().route_detail, route_id)


@app.get("/plan", summary="Journey options between two points (used by the web page)")
def plan(from_lat: float = Query(..., ge=AREA[0], le=AREA[1]), from_lon: float = Query(..., ge=AREA[2], le=AREA[3]),
         to_lat: float = Query(..., ge=AREA[0], le=AREA[1]), to_lon: float = Query(..., ge=AREA[2], le=AREA[3]),
         depart: str = Query("now", description="HH:MM in IST (24-hour), or 'now'"),
         max_transfers: int = Query(2, ge=0, le=3),
         live: bool = Query(True, description="use live traffic and live buses (only for 'now')")):
    return _ask(dash().plan, (from_lat, from_lon), (to_lat, to_lon), depart, max_transfers, 3, live)


@app.get("/journeys", summary="Journey options between two places",
         description="Returns up to 3 options, quickest first. Each option has legs (walk / bus) with ride and wait minutes, "
                     "the road-following path as [lat, lon] points, a confidence label, and (for depart=now) the live buses "
                     "coming to each boarding stop with vehicle number and ETA. Places: 'lat,lon' or 'stop:<stop_id>'.")
def journeys(from_: str = Query(..., alias="from", description="'lat,lon' or 'stop:<stop_id>'", examples=["28.6139,77.2090"]),
             to: str = Query(..., description="'lat,lon' or 'stop:<stop_id>'", examples=["28.5355,77.2640"]),
             depart: str = Query("now", description="'now' or HH:MM in IST (24-hour)"),
             max_transfers: int = Query(2, ge=0, le=3),
             live: bool = Query(True, description="use live data (only applies when depart=now)"),
             max_options: int = Query(3, ge=1, le=5)):
    a, b = _ask(dash().parse_place, from_, "from"), _ask(dash().parse_place, to, "to")
    res = _ask(dash().plan, a, b, depart, max_transfers, max_options, live)
    return {"from": {"lat": a[0], "lon": a[1]}, "to": {"lat": b[0], "lon": b[1]}, **res}
