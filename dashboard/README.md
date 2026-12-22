# Dashboard (version 1: bus map, stop board, journey planner)

A small web dashboard on top of our own parts. Nothing in `explorer/` or `eta/` is changed.
The features of the terminal explorer are moved here one by one. Monitoring and analytics screens come later.

| Part | File | What it does |
|---|---|---|
| Engine | `core.py` | Uses the explorer (road shapes, history table, AI ETA, feed with fallback). Gives the stop board, the traffic number and the feed status as plain data, in the same JSON shapes as the hackathon API |
| Planner | `planner.py` | Journey search (walk, bus, transfer, walk): up to 3 options, fewest minutes first |
| Bus gaps | `build_headways.py` | Makes a small table `data/headways.csv.gz` (buses per hour per route) from our collected runs. Used for the wait when no live bus is known |
| API | `app.py` | FastAPI wrapper: `/buses`, `/buses/search`, `/bus`, `/stops/in`, `/feed/check`, `/buses/unresolved`, `/routes`, `/route/detail`, `/live/stop`, `/stops`, `/stops/near`, `/route/pattern`, `/plan`, `/journeys`, `/monitor/live`, `/monitor/history`, `/history/summary`, `/history/routes`, `/history/route`, `/history/hotspots`, `/history/stops`, `/history/halts`, `/history/bunch_places`, `/history/halt_places`, `/live/status`, `/health`, docs at `/docs` |
| Page | `web/index.html` | The hackathon page (same look), Leaflet map, tabs: Buses (opens first), Plan a trip, Stop board, Feed check, History, and the Analytics Monitor (button on the map) |
| Start | `run.py` | `--demo`, `--no-ai`, `--using-otd`, `--no-shapes`, `--gtfs`, `--models`, `--eta-table`, `--headways`, `--monitor-every`, `--refresh`, `--port` |
| Live monitor | `monitor.py` | Saves one measurement of the whole feed every minute (`data/live_monitor/<date>.csv`) and finds slow road stretches (hotspots), slow routes, bunched buses, long gaps and halted buses; compares the speed now with the usual speed of the hour |
| History | `history.py` | The History tab and the history card of a route. Only READS the tables of `analytics/monitor_analytics.py` in `data/analytics/` (the same numbers as the report). Writes nothing |
| Usual speed | `build_speed_by_hour.py` | Makes `data/speed_by_hour.csv` (median speed per hour, weekday / weekend) from our collected days. Used for "now vs usual" |
| Collector page | `collect.py`, `web/collector.html` | Saves the dashboard's own downloads into `data/clean`, `health`, `raw` with the same rules as the terminal collector (switch, OFF by default) |
| Tests | `test_core.py`, `test_planner.py`, `test_monitor.py`, `test_collector.py`, `test_history.py` | 77, 41, 85, 37 and 80 checks (no keys, no network) |

## Buses tab (like the map, `r` key and bus panel of the terminal explorer)

- Opens first: every bus of the feed as a dot (green = matched to a route, orange = cannot be matched, grey = last ping older than 5 min). Hover shows route, vehicle and ping age.
- Type a route (e.g. `764UP`, spaces and capital letters do not matter): only that route stays on the map, with its road line (one colour per direction), all its stops, and its buses with the route number. The side pane lists the buses per direction in driving order with progress and the ETA to their next stop. `✕ All buses` goes back.
- Click any bus (on the map or in the list): the dot becomes a red bubble that glides to its new place on every update (all other dots glide too). In a route view the clicked bubble turns red. Hover a stop to see its name.
- The side pane shows what the terminal's bus panel shows: route and direction, position, calculated speed (the speed the feed reports is shown only for information), last ping, progress along the route, distance to the route line, how the direction was found, OFF-ROUTE warning, trip id, route id, the next 5 stops with ETA (AI range when the AI is warm), and a fold-out list of all feed fields. The bus's route line and stops are drawn and its next stops are marked orange.
- **Bus number** box (the `v` key of the terminal): type the whole number plate or just its last digits (spaces, dashes and capitals do not matter) and pick a bus to open its panel. If a route is open and the bus is on another route, the route filter is dropped so the bus stays visible.
- **Bus stops** are shown only when zoomed in to street level (zoom 15 or more), only those in view (at most 1500), as small grey rings under the bus dots, so the city view stays clear. Hover = stop name, click = the Stop board of that stop. They are hidden while a route or a bus is selected (those draw their own stops).
- Refreshes with every new feed update.

## Feed check tab (the `i` and `u` views of the terminal explorer)

- **ID match rates:** how many buses send a trip_id / route_id and how many of those ids exist in our static GTFS, and how many buses end up placed on a route (by either id). Bars turn orange below 80% and red below 50%.
- **Unresolved buses:** buses that cannot be placed on a route (they are left out of the stop board, route views and the planner). Shows the unknown route ids with counts, and one card per bus with raw route_id, trip_id, start time, schedule and speeds. The same buses are the orange dots on the map. Click a card or a dot to open that bus in the Buses tab. The orange "unresolved buses" text in the header opens this tab.
- **What the feed fills:** for every feed field, how often it is filled and how often it is zero, with an example (fold-out table).
- Refreshes with every new feed update.

## Analytics Monitor (button "Open Analytics Monitor" on the map, below the update pill)
Opens in the side pane. The button turns into "Close Analytics Monitor" and goes back to the tab you were on. The map shows all buses as grey dots plus the problems found.

- **Tiles:** buses running (moving / standing / no signal), traffic number, average speed, share of buses placed on a route.
- **Charts** (range 1 h / 3 h / 12 h / 24 h, hover for exact values): traffic number, buses on the road, average speed of moving buses, feed health (age of the last ping, median and 90th percentile).
- **Hotspots (slow road stretches):** one stop to the next, all routes pooled. A stretch is a hotspot when at least 4 stop-to-stop times from 3 or more different buses in the last 20 minutes are on average 50% slower than normal (and the median at least 30% slower, so one pair of very slow buses is not enough). The first and last 3 stops of a route are left out. Shown as a purple line on the road with its ratio on the map, and in a list with speed now against usual speed, length, buses and routes. Needs the AI engine to be warm.
- **Speed vs usual:** the median speed of the stop pairs buses finished in the last 20 minutes (it includes standing at stops, same rules as `analytics/monitor_analytics.py`) against the usual speed of this hour, weekday or weekend. A tile and a chart (dashed line = usual). The usual speed comes from `data/speed_by_hour.csv`: make it once with `uv run python dashboard/build_speed_by_hour.py`. Without it the speed is still shown, without the usual line.
- **Slow routes now:** routes whose buses take longer than usual between stops (needs the AI engine to be warm).
- **Bunched buses (groups):** buses of one route and direction closer than 25% of the usual gap, and only after this was true in **2 feed updates in a row** (one update can be GPS noise). Neighbouring bunched buses are chained into one group, so 3 buses in a row are one group of 3, and a pair on its own is a group of 2. On the map (pink): the real road stretch between the first and last bus, thicker and stronger for worse bunching, a label such as `764UP · 3 buses within 2.1 min (usual 9)`, and route-number bubbles on the buses. Zoomed out you only see one small badge per group (`764UP x3`). The list shows the worst 10 (button: show all); click a row to highlight that group and dim the others. A chart "Bunched groups over time" shows the count per minute. **Standing buses are left out:** a bus that has stayed within 30 m for 5 minutes or more (parked after its trip, on a break) is not used for bunching or long gaps and is only counted ("N standing buses are left out"). This looks at position over time only, never at route_id or trip_id changes, because the feed changes these labels late or not at all. It is the same rule as the Halted list, so a left-out bus can be found there. Two limits: right after the dashboard starts it needs 5 minutes to know who is standing, and a bus that has just parked still shows for its first 5 minutes. Saved bunching history from before this change still contains parked buses. **Possible long gaps:** neighbours more than 2x the usual gap apart (blue dashed). Both need `data/headways.csv.gz`. A gap can also mean a bus is missing from the feed, so it says "possible".
- **Halted buses:** in the same 30 m for 5 minutes or more, not at the start or end of the route (those are terminal queues and are counted separately).
- The speed field of the feed is not used. Gaps are calculated from positions only. Nothing is compared with the timetable.
- The dashboard only reads the live feed. Unless you turn the collector switch on (below), it writes only `data/live_monitor/` (about 100 KB per day) and never touches `data/clean`, `health` or `raw`. Demo mode writes to a temporary folder.

## History tab (all collected days) and the history card of a route

The Analytics Monitor is LIVE (the last minutes and hours). The **History** tab is the opposite: the numbers of **all collected days**, read from the tables that `analytics/monitor_analytics.py` saved in `data/analytics/`. They are the same numbers as in the report (Chapter 6), so the dashboard and the report always agree. Nothing is calculated again and nothing is written.

Make or refresh the tables once (after new days are added):

```
uv run python analytics/monitor_analytics.py run
```

The page reads them again by itself when a file changes (no restart). Without the tables the tab only says so and shows this command. Other folder: set `DASH_ANALYTICS=/path/to/analytics`. Demo mode looks in `data_demo/analytics`, never in `data/`.

- **Tiles:** days collected, bus gaps measured, % bunched, % long gaps (with the "random arrivals" benchmark of about 16% and 25%), long halts, slow road stretches.
- **How regular is the spacing:** ranked routes (at least 30 different bus pairs) grouped by CV: regular, somewhat regular, random-like, clustered.
- **Charts by hour** (hover for values, a table of the same numbers below): speed weekday / weekend, bunching and long gaps, and **which hours were collected** (so nobody reads a hole in the data as "no buses").
- **Routes:** order by least regular, most bunching, most extra waiting time, most regular, least predictable or shortest gap (a drop-down in the page's own look); search by route name; "open route" goes to the Buses tab.
- **The map has three layers** (switch "On the map" at the top of the tab): **Slow stretches** (purple lines, the worst 10 stop pairs that are slow on 3 or more routes), **Bunching** (pink circles on the stops with most bunched gaps, a bigger circle means more) and **Long halts** (red lines on the stop pairs where most long halts happened). Each layer has its own list below with the same top 10; click a row to zoom, click again to unselect. A line under the switch says what the colour means.
- **Where bunching happens:** the analytics tables only know bunching per route and per hour, not per stop. A small extra script makes the stop table once (it only adds `data/analytics/bunching_by_stop.csv`, the other tables and numbers are not touched; it uses the same bunching rule and checks that its totals are equal to those of `monitor_analytics.py`):

  ```
  uv run python analysis/bunching_places.py
  ```

  Stops with fewer than 100 measured gaps are not listed (a busy stop has more gaps, so the percentage is shown too). Without the table the tab says so and shows this command.
- **Where long halts happen:** from `stalls.csv`: stop pairs grouped, with the number of halts, median and longest minutes, routes and different buses. If only one or two buses halt at one place again and again, it is probably a break or parking place.
- **Route ends:** queues of buses at the first and last 3 stops of a route are normal, so they are left out of the bunching and halt layers. The button under the switch counts them in again (and says so).
- **Slow road stretches:** stop pairs that are slow on 3 or more routes. The worst 10 are on the map in purple; click a row to zoom.
- **Busiest stops:** click a stop to open its stop board.
- **Long halts and slow windows:** counts by length, and the routes with most of them.

**History card of a route.** Open a route in the Buses tab (type it, or click "open route" anywhere): at the bottom, below the live buses, is a card with its usual gap, % bunched, % long gaps, extra waiting time, median speed and buffer index, a one-line verdict (for example "clustered, the most bunched of all", with the number of ranked routes), and a fold-out with its slow windows, long halts and its 3 slowest stretches (click one to see it on the map). A route with fewer than 30 bus pairs is not ranked; the card says so. A route that was never seen in the collected days says that, without an error. The card is loaded once per route and kept for 10 minutes.

Limits (also stated on the page): nothing is compared with the timetable; only the collected hours are covered; gaps longer than 45 minutes are dropped by `monitor_analytics.py`, so routes with rare buses are under-counted; per-route speed by hour is not in the tables, so the card shows one median speed.

## Collector page (`/collector`, link "Collector" in the header)

A separate page, same look and theme. A **switch (OFF every time the dashboard starts)** turns saving on. It does **not** download anything itself: it saves the same downloads the dashboard already makes for its map, so the feed is asked only once per refresh, with the switch on or off (no extra API requests, no rate-limit risk).

- It uses the very same `Collector` class as `collector/otd_collector.py`: the same checks and skip reasons, the same files (`data/clean/<date>.csv.gz`, `data/health/<date>.csv`, optional `data/raw/` with "Keep raw files"), the same columns. The page shows what the terminal collector shows: the feed in use (main or fallback), the 5 stages of the last poll with explanations, totals, skip reasons, the event log, today's files.
- **Same files as the terminal collector.** If the terminal collector saved in the morning, the dashboard continues the same day file in the evening (rows are added at the end, one header), and the other way round. When the switch is turned on, the dashboard first reads today's file to remember which pings are already saved, so nothing is saved twice.
- **Only one collector at a time.** A lock file `data/.collector.lock` (process id) is taken by whoever starts first; the second one refuses and says who is saving. A lock left by a process that no longer exists is ignored. An older terminal collector without the lock is noticed by today's file having been written to in the last 45 seconds: stop it, wait a minute, then try again.
- The poll interval is the dashboard's refresh time (`--refresh`, default 15 s, not below 10). Change it while running with the small **− / +** control (5 s steps, 10 to 300 s): under the "Open Analytics Monitor" button of the main page, or on the collector page. It changes the downloads of the dashboard and the collector together. Pause, Resume and Fetch now are on the collector page.
- Recording is done by the server, not by the browser tab: closing the tab does not stop it, stopping the dashboard does. A red dot next to "Collector" in the header shows that it is recording. The switch is not remembered after a restart.
- Demo mode saves into `data_demo/`, never into `data/`.
- A problem inside the collector is shown on its page and can never stop the dashboard.

## How the planner works (short)

- Network: stops, route patterns (road shapes), and the typical stop-to-stop times of our history table.
- Search: one round per bus, so 0 transfers, then 1, then 2. Walking links of up to 400 m let you change between nearby stops.
  Start and end walks up to 1 km (if no stop is that near, the 3 nearest stops are used).
- Leave **now**: ride times are scaled by the live traffic number, and the wait is the time until the next live bus
  (at most 3 times the usual gap). Leave **at HH:MM**: ride times come from the time-of-day factor of the AI tables, and the wait
  is half the usual gap between buses of that route in that hour (15 min if the gap table is missing).
- Each option shows a confidence label from the share of stop pairs that have real data (high >= 80%, medium >= 50%).
- An option that is not at least 1 minute better than a simpler one is dropped.
- No lateness against the timetable is claimed anywhere.

## Traffic number

`traffic x1.534` in the page header = average of (observed / normal) stop-to-stop time of all buses in the last 10 minutes,
from `eta/live_eta.py`. 1 = normal, above 1 = slower. It appears after 100 measurements (about 5-10 minutes after start)
and only when the AI engine (`models/`) is loaded. It is the same idea as in the hackathon project, but calculated from our own model data.

## Run (from the project folder)

    uv add fastapi uvicorn                           # once
    uv run python dashboard/build_headways.py        # once, and again when new runs are collected (small output file)
    uv run python dashboard/build_speed_by_hour.py   # once, and again when new runs are collected (usual speed by hour)
    uv run python dashboard/test_core.py             # tests (no keys needed)
    uv run python dashboard/test_planner.py
    uv run python dashboard/test_monitor.py
    uv run python dashboard/run.py --demo            # fake buses, open http://127.0.0.1:8000/   (API docs: /docs)
    uv run python dashboard/run.py                   # live: needs .env keys, gtfs/, data/eta_table.csv.gz (models/ for the AI ETA)
    uv run uvicorn dashboard.app:app --reload        # live, the same command style as the hackathon project
    DASH_DEMO=1 uv run uvicorn dashboard.app:app --reload   # demo, same style

Example: `GET /journeys?from=28.6139,77.2090&to=stop:<stop_id>&depart=now` (places are `lat,lon` or `stop:<stop_id>`).

Rules kept: no "late by X min" against the timetable (trip ids do not link); the speed field of the feed is not used.
