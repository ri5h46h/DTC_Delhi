# DTC Delhi: live bus explorer, data collector, arrival detection, AI ETA, route analytics and web dashboard [Work in Progress]

Terminal tools and a web dashboard for **Delhi buses (DTC and DIMTS cluster)**, built on open **GTFS static** and **GTFS-Realtime** data from the Delhi **Open Transit Data (OTD)** portal and the **Delhi Transport Stack**.
The goal of the project is AI/ML on top of this data: ETA prediction (with a range), monitoring (bunching, irregular headways, slow sections) and route analytics, with an interactive web dashboard on top. This project is also a submission as my third semester dissertation project for my current degree at NFSU, Gandhinagar.

### Here's a quick demo of the main tracker:
[![asciicast](https://asciinema.org/a/0wKSX0izydEBacLp.svg)](https://asciinema.org/a/0wKSX0izydEBacLp)

> [!IMPORTANT]
> Status: work in progress. The explorer, the collector, arrival detection, the ETA models, the monitoring script and the web dashboard (version 1) work. All results in this README come from the data freeze of **20 December 2026**: 31 collection days (20 Oct to 20 Dec 2026) and 8.7 million stop arrivals. What is still open is in the [Roadmap](#roadmap).
> This is an academic project (M.Tech, AI and Data Science, public transport monitoring and ETA prediction). It is **not** an official Delhi Government, DTC or DIMTS product.

## Contents

- [What is in this repo](#what-is-in-this-repo)
- [Quick start](#quick-start)
- [Tool 1: Live bus explorer (`delhi_bus_tui.py`)](#tool-1-live-bus-explorer-delhi_bus_tuipy)
- [Tool 2: Data collector (`otd_collector.py`)](#tool-2-data-collector-otd_collectorpy)
- [Tool 3: Arrival detection (`build_arrivals.py`)](#tool-3-arrival-detection-build_arrivalspy)
- [Tool 4: Feed comparison (`compare_feeds.py`)](#tool-4-feed-comparison-compare_feedspy)
- [Tool 5: ETA prediction (folder `eta/`)](#tool-5-eta-prediction-folder-eta)
- [Tool 6: Monitoring and analytics (`monitor_analytics.py`)](#tool-6-monitoring-and-analytics-monitor_analyticspy)
- [Tool 7: Web dashboard (folder `dashboard/`)](#tool-7-web-dashboard-folder-dashboard)
- [Tool 8: Data freeze runner and parked-bus study (`freeze/`, `analysis/`)](#tool-8-data-freeze-runner-and-parked-bus-study-freeze-analysis)
- [How the tools fit together](#how-the-tools-fit-together)
- [Two feeds: which one is used when](#two-feeds-which-one-is-used-when)
- [What we learned about the Delhi feeds](#what-we-learned-about-the-delhi-feeds)
- [Troubleshooting](#troubleshooting)
- [Security and data notes](#security-and-data-notes)
- [Roadmap](#roadmap)
- [Contributing](#contributing)

## What is in this repo

| File | What it does | Use it when |
|---|---|---|
| `explorer/delhi_bus_tui.py` | Live terminal app, like a small One Delhi: bus bubbles on a map, stop boards with ETAs (history ETA and AI ETA with a range), reported and calculated speed, every field of the feed | You want to see and understand the live data |
| `collector/otd_collector.py` | Downloads the live feed again and again, cleans it and saves it to disk, showing every step. Version 2 uses one feed at a time with a fallback | You want to build a dataset (run it for hours) |
| `eta/build_arrivals.py` | Turns the saved GPS dots into **stop passing times** (when each bus passed each stop) | You have collected data and want ETA, headway or bunching analysis |
| `tools/compare_feeds.py` | Downloads both feeds and compares their fields, buses, freshness and ids | You want to know what the two feeds give and where they differ |
| `eta/build_eta_table.py` | Makes the table of typical stop-to-stop times (for the history ETA) | After `build_arrivals.py`, before using the explorer |
| `eta/train_eta.py`, `eta/train_eta_v2.py` | Train the ETA models (v2 is the one the explorer uses: recent buses as inputs and a 10-90% range) | You want to (re)train the AI ETA |
| `eta/eta_eval.py` | Tests simple ETA rules (typical time, speeds) on the arrival data | You want the baselines to compare with |
| `eta/live_eta.py`, `eta/replay_eta.py` | The live AI ETA engine used by the explorer, and a test that replays a saved day through it | Used by the explorer; the replay is a check |
| `eta/timetable_baseline.py` | Uses the official GTFS timetable as an ETA and compares it with the AI ETA on the same cases | You want to know if the AI beats the timetable |
| `analytics/monitor_analytics.py` | Headways, bunching, slow windows, stalls, route reliability, speed by hour, hotspots | You want to monitor the service and see the network |
| `dashboard/` | Web dashboard (FastAPI server and one HTML page): bus map, stop board, journey planner, live analytics monitor and a collector page | You want the live buses in a browser |
| `freeze/run_chain.py` | Runs the whole chain (arrivals, tables, models, tests) in one go and saves every output as text. Works on Windows, Mac and Linux | New days were collected and all the numbers must be made again |
| `analysis/parked_buses.py` | Read-only study of buses that stand still (parked, on a break) in the saved data | You want to know what standing buses look like in the data |
| `tools/speed_probe.py` and others | Small one-off checks (is the feed speed a real speed? route_id structure) | You want to check the feed |

## Quick start

### 1. Requirements

- Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/)
- A terminal of at least **120 x 35** characters (Windows Terminal, iTerm2, Terminal.app and most Linux terminals work)
- An API key for at least one feed (step 3) and the static GTFS files (step 4)

### 2. Install with uv

```bash
# install uv first: https://docs.astral.sh/uv/
git clone https://github.com/ri5h46h/DTC_Delhi.git
cd DTC_Delhi

uv python install 3.11
uv sync                      # if the repo has a pyproject.toml
# or, if you start from an empty project:
# uv init && uv add -r requirements.txt
```

Without uv you can use the normal Python tools:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Packages used: `gtfs-realtime-bindings`, `requests`, `pandas`, `numpy`, `python-dotenv` (reads the `.env` file), `lightgbm` and `scikit-learn` (ETA models), `matplotlib` (charts, only for `--plots`), `fastapi` and `uvicorn` (the web dashboard), and `windows-curses` (Windows only). On a Mac, LightGBM may need `brew install libomp` once.

### 3. Get your API keys

You need a key for each feed you want to use. Using both gives you the automatic fallback (see [Two feeds](#two-feeds-which-one-is-used-when)).

**A. OTD Delhi key** (live bus positions, key goes in the URL)

1. Open the OTD real-time page: <https://otd.delhi.gov.in/data/realtime>
2. Fill the **Request for API Access and API Private Key** form: name, email, contact number, company or institution, usage type (for study or research choose *Non-Commercial*), purpose (for example *Research* or *Student Projects*) and a short description of what you will build.
3. Accept the Terms and Conditions and submit.
4. The site then shows your secret API key. Copy it and keep it safe.
5. Read the [OTD terms](https://otd.delhi.gov.in/terms) once. Do not share your key.

**B. Delhi Transport Stack key** (live bus positions with a speed field, key goes in the `x-api-key` header)

API page: <https://delhi.transportstack.in/data-services/datadetails/7>

1. Visit the Delhi Transpost Stack Page: <https://delhi.transportstack.in/> and create an account.
2. Navigate to Data and Services from the top menu and look for **"Delhi Buses: GTFS-RT feed - DTC / DoT"** or just click on the above given link.
3. Fill the subscribe form on the page with your details, your request should get approved in no time and you shall shortly receive an email with your api key.

### 4. Get the static GTFS files

1. Download the Delhi bus static data from <https://otd.delhi.gov.in/data/static>. [this is mostly not reachable or down]. The alternative source for the latest static GTFS Data is Transport Stack itself, visit <https://delhi.transportstack.in/data-services/datadetails/1> and the fill the form to be able to download the static data.
2. If in case, the transport stack also has some issues while downloading the static GTFS zip, i have pushed the the latest version I downloaded inside the `/data` dir in the repo.
3. Unzip it into a folder called `gtfs/` in the project folder. You need `routes.txt`, `trips.txt`, `stops.txt` and `stop_times.txt`. `shapes.txt` (the real road line of each route) is used by the arrival script and is recommended.

Note from the OTD documentation: the times inside `stop_times.txt` are rough estimates made by assuming a constant speed. We use the files for stop lists and route lines, not for real times.

### 5. Paste your keys in the env file

There is an example `.env.example` file available in the repo, rename it to `.env` and paste your API keys in it.
(`TSTACK_API_KEY` and `OTD_API_KEY`)

The files `delhi_bus_tui.py`, `otd_collector.py` and `compare_feeds.py` read the API keys from that file (with `python-dotenv`). Run the tools from the project folder, so the `.env` file is found.

You can paste only one key. The tool then runs with that feed and has no fallback. **Never commit an env file that contains your keys** (see [Security and data notes](#security-and-data-notes)).

### 6. Folder layout

```
DTC_Delhi/
├── README.md, CONTRIBUTING.md, LICENSE, pyproject.toml, requirements.txt, .env.example
├── explorer/
│   └── delhi_bus_tui.py        tool 1: live explorer (history ETA and AI ETA)
├── collector/
│   └── otd_collector.py        tool 2: collector
├── eta/                        arrival detection and ETA
│   ├── build_arrivals.py       tool 3: arrival detection
│   ├── build_eta_table.py      typical stop-to-stop times (history ETA)
│   ├── eta_eval.py             simple ETA rules compared on the arrival table
│   ├── train_eta.py            ETA model v1
│   ├── train_eta_v2.py         ETA model v2 (recent buses, ranges; --mode cv = leave-one-day-out)
│   ├── timetable_baseline.py   the official timetable used as an ETA, compared with the AI
│   ├── live_eta.py             AI ETA engine used live by the explorer and the dashboard
│   └── replay_eta.py           test: replays a saved day through live_eta.py
├── analytics/
│   └── monitor_analytics.py    tool 6: route monitoring and analytics
├── dashboard/                  tool 7: web dashboard (see dashboard/README.md)
│   ├── run.py, app.py          start script and FastAPI server
│   ├── core.py, planner.py     engine (stop board, ETAs) and journey planner
│   ├── monitor.py              live monitor (hotspots, slow routes, bunched and halted buses)
│   ├── collect.py              collector page (saves the dashboard's own downloads)
│   ├── build_headways.py       makes data/headways.csv.gz
│   ├── build_speed_by_hour.py  makes data/speed_by_hour.csv
│   ├── test_*.py               tests (run in demo mode, no keys needed)
│   └── web/                    index.html (main page) and collector.html
├── freeze/
│   └── run_chain.py            tool 8: runs the whole chain and saves every output
├── analysis/
│   └── parked_buses.py         tool 8: study of buses that stand still
├── tools/                      one-off checks
│   ├── compare_feeds.py        tool 4: feed comparison
│   ├── speed_probe.py          is the feed's speed field a real speed?
│   ├── api_test.py             reads the sample feed file
│   └── routeid_struct_check.py route_id structure check
├── docs/                       extra documentation (arrivals.md)
├── samples/                    small files kept in git: a feed download and the feed comparison report
├── gtfs/                       you add this (static GTFS files), not in git
├── models/                     saved ETA models, not in git
└── data/                       created by the tools, not in git (except the static GTFS zip)
    ├── clean/                  one file per day: cleaned GPS pings
    ├── health/                 one file per day: one line per poll
    ├── raw/                    optional: untouched downloads (--save-raw)
    ├── arrivals/               output of build_arrivals.py
    ├── analytics/              output of monitor_analytics.py
    ├── eta_table.csv.gz        output of build_eta_table.py (also eta_table_info.json)
    ├── headways.csv.gz         usual gap between buses (dashboard/build_headways.py)
    ├── speed_by_hour.csv       usual speed by hour (dashboard/build_speed_by_hour.py)
    ├── live_monitor/           one file per day, written by the dashboard's live monitor
    ├── analysis/parked/        output of parked_buses.py
    └── freeze_<date>/          output of run_chain.py (text files and outputs.zip)
```

### 7. Run something

```bash
uv run explorer/delhi_bus_tui.py --demo              # try the explorer with fake buses (no keys, no files)
uv run explorer/delhi_bus_tui.py                     # live explorer
uv run collector/otd_collector.py run --demo          # try the collector with fake feeds (shows the fallback too)
uv run collector/otd_collector.py run                 # real collection
uv run eta/build_arrivals.py selftest           # check the arrival method on simulated buses
uv run tools/compare_feeds.py                     # compare the two live feeds
uv run python dashboard/run.py --demo              # web dashboard with fake buses: open http://127.0.0.1:8000/
```

Always run the commands **from the project folder** (the one with `pyproject.toml`). The tools look for `data/`, `gtfs/` and `models/` there.

After you have collected some days, the usual order is:

```bash
uv run eta/build_arrivals.py run                  # 1. stop passing times        -> data/arrivals/
uv run eta/build_eta_table.py build               # 2. typical times (history ETA) -> data/eta_table.csv.gz
uv run analytics/monitor_analytics.py run         # 3. monitoring and analytics  -> data/analytics/
uv run python dashboard/build_headways.py         # 4. usual gap between buses   -> data/headways.csv.gz
uv run python dashboard/build_speed_by_hour.py    # 5. usual speed by hour       -> data/speed_by_hour.csv
uv run eta/train_eta_v2.py                        # 6. AI ETA models             -> models/
uv run eta/timetable_baseline.py                  #    (optional) AI against the official timetable
uv run eta/eta_eval.py                            #    (optional) simple baselines
uv run explorer/delhi_bus_tui.py                  # 7. explorer with history ETA and AI ETA
uv run python dashboard/run.py                    #    or the web dashboard
```
`uv run python freeze/run_chain.py` runs steps 1 to 6 and the optional ones in one go (Windows, Mac or Linux), shows every output on the screen and saves it in `data/freeze_<date>/` (see [Tool 8](#tool-8-data-freeze-runner-and-parked-bus-study-freeze-analysis)).

Do the same again (with `build_arrivals.py run --force`) after you replace the static GTFS files, because the arrivals, the table and the models depend on them.

The first run of the explorer and of the arrival script reads `stop_times.txt` (it is large) and saves a cache, so it can take a few minutes. Later runs start fast.

---

## Tool 1: Live bus explorer (`delhi_bus_tui.py`)

A terminal app in the spirit of the One Delhi app. It uses a live feed and your static GTFS files.

```bash
uv run explorer/delhi_bus_tui.py                          # Transport Stack feed (default)
uv run explorer/delhi_bus_tui.py --using-otd              # OTD as the main feed (calculated speed only)
uv run explorer/delhi_bus_tui.py --eta speed              # old ETA: distance / speed (default: history ETA)
uv run explorer/delhi_bus_tui.py --eta-speed calculated   # the speed ETA uses the calculated speed (default: reported speed)
uv run explorer/delhi_bus_tui.py --no-ai                  # no AI ETA (default: on when the models/ folder has the model files)
uv run explorer/delhi_bus_tui.py --no-shapes              # straight lines between stops instead of the road shape
uv run explorer/delhi_bus_tui.py --models models          # folder with the AI files made by train_eta_v2.py
uv run explorer/delhi_bus_tui.py --eta-table data/eta_table.csv.gz   # table made by build_eta_table.py
uv run explorer/delhi_bus_tui.py --no-fallback            # never switch to the other feed
uv run explorer/delhi_bus_tui.py --demo                   # fake buses, no keys or GTFS files needed (add --using-otd to see the OTD layout)
uv run explorer/delhi_bus_tui.py --refresh 15             # seconds between feed updates (minimum 10)
```

### Screens

- **Map:** live bus bubbles around any area, zoom and pan, filter by route. No map image is used: stops and buses are placed on the screen from their latitude and longitude (one character is about 100 m wide and 200 m tall at the default zoom).
- **Stop board:** choose a stop and see the upcoming buses of every route, sorted by ETA, with the ETA range, the same bus's other ETA (OTHER), distance, reported speed (REAL), calculated speed (CALC), which method the ETA used (ETA USES), and the vehicle number. The columns widen to fit your terminal. Scroll with Up/Down, PgUp/PgDn, Home/End.
- **Bus fields:** every field the feed gives for a bus, plus the reported speed, the calculated speed and the speed used for the ETA.
- **Feed fields (`i`):** which fields the feed really fills, how often they are zero, and how many trip and route ids match your static data. Press `u` inside it to list the buses whose `route_id` is not in your static GTFS (unresolved buses).

### Keys

| Key | Action |
|---|---|
| arrows or `h j k l` | pan the map |
| `+` / `-` | zoom in / out |
| `0` | back to Connaught Place |
| `b` / `B` | select the next bus near the centre `+` / deselect |
| `Enter` | all fields of the selected bus |
| `s` | stop board of the stop nearest the map centre |
| `S` | stop board for the selected bus's next stop |
| `/` | find a stop by name or id |
| `r` | show only one route (also draws its line and stops) |
| `x` | clear route filter and selection |
| `i` | feed fields and ID match rates (`u` inside: unresolved buses) |
| `v` | find a bus by its number plate (type the whole plate or only the last digits, for example 5635); the map centres on it and the bus panel at the bottom shows its info |
| `g` | open the selected bus (or the stop on the stop board, or the map centre) in **Google Maps** in your default browser |
| `m` | (stop board) show the stop on the map |
| `f` | refresh now |
| `?` | help |
| `q` | quit |

**Mouse:** click the underlined `[open in Google Maps]` label next to any coordinates (bus panel, stop board, bus fields). While the app runs, the terminal passes mouse clicks to it, so to select text with the mouse hold **Option** (Terminal.app, iTerm2).

### Reading the map

| Symbol | Meaning |
|---|---|
| `(534)` | a bus on a route whose short name is 534 (long names are cut to 6 characters) |
| `o` | a bus whose label did not fit |
| `*`, `2`-`9`, `#` | far zoom: one bus, a few buses, many buses in one cell |
| `[534]` highlighted | the selected bus |
| `+` in the middle | the map centre |
| `.` | a bus stop (zoom in to see them) |
| dim bubble | no new ping for more than 5 minutes |

### How the numbers are worked out

- **Route and direction.** The feed's `route_id` already carries the direction (the static data has route ids like `102AUP` and `102ADOWN`). The `DIR` column of the stop board tells how the app decided: `trip` (trip_id found in static data), `bearing`, `history` (the bus moved that way over its last pings), `nearest` (one direction is clearly closer), `only` (the route_id has just one stop list, which is reliable here), `dir?` (could not decide, treat with care).
- **Reported speed (REAL).** The number in the feed's speed field, shown in km/h assuming metres per second. Only the Transport Stack feed has it; OTD always sends 0. **Its meaning is still being checked** (see [What we learned](#what-we-learned-about-the-delhi-feeds)).
- **Calculated speed (CALC).** Distance between the bus's recent positions divided by the time, using the oldest ping that is 20 to 180 seconds old (an average, shown without clipping).
- **Three ETAs.**
  - **History ETA (default).** Adds up the *typical* travel times (medians from your own collected days) of the stops between the bus and your stop, starting from the bus's live position, and takes off the age of its last ping. If there are too few data for some sections it is marked `hist*` and falls back to the speed for those parts. Needs `data/eta_table.csv.gz` (`build_eta_table.py`).
  - **Speed ETA (`--eta speed`).** Remaining distance **along the route** divided by the speed, plus `DWELL_S = 12` seconds for each stop in between, minus the age of the last ping. The speed is the reported speed (or the calculated speed with `--eta-speed calculated`), clipped to 2-14 m/s so a bus standing at a red light does not give an endless ETA.
  - **AI ETA.** A LightGBM model (made by `train_eta_v2.py`) that gives an ETA with a **10-90% range** for the next 6 stops of a bus. It uses the history ETA, the bus's speeds, the hour and day, and the **recent buses**: how much slower or faster all buses in the city were than normal in the last 10 minutes, and the same for the same route in the last 20 minutes. The explorer finds these numbers itself from the live feed (`eta/live_eta.py`), in memory only, nothing is written to disk.
- **Warm-up of the AI ETA.** After you start the explorer the header shows `warming up (x/100 events)`. The AI starts when 100 stop-to-stop events were seen in the last 10 minutes (usually in a few minutes). Until then the history ETA is shown. The count keeps moving while the app runs.
- **Which ETA do I see?** The `ETA USES` column says it (`AI`, `history`, `hist*` or `speed`). The `ETA` column is the main one and the `OTHER` column is the other method for the same bus. The AI ETA is shown for a bus's next 6 stops, further stops show the history ETA.
- **Dwell.** `DWELL_S = 12` at the top of the explorer file is a guess of seconds lost at each stop (speed ETA only). DTC and DIMTS buses stop only when someone boards or gets off, so this can overestimate. Set `DWELL_S = 0` to see the effect.
- **Route line.** The explorer follows the real road line from `shapes.txt` (the same line the AI engine uses). The route drawn with key `r` bends with the road, and distances and progress are measured along the road. The first start after this change rebuilds the cache once (about 10 s to a few minutes). If a route has no usable shape, that route falls back to straight lines between its stops; the other routes are not affected. `--no-shapes` brings back straight lines for everything.
- **Empty feed answers.** The server sometimes sends an empty file. The app then keeps the last good data and shows a warning, instead of clearing the map.

All ETAs will differ from the One Delhi app, which uses its own method. See [Tool 5](#tool-5-eta-prediction-folder-eta) for how good each ETA was on the test days. The same screens (map, stop board, feed check) are also in the browser: see [Tool 7](#tool-7-web-dashboard-folder-dashboard).

---

## Tool 2: Data collector (`otd_collector.py`)

Collects live GPS data and cleans it, while **showing every step**. It is made to run for hours and build a dataset for the ML work. The main feed is Transport Stack and OTD is the fallback.

### Commands

```bash
uv run collector/otd_collector.py run                 # live dashboard
uv run collector/otd_collector.py run --plain         # same steps as readable text (good for a log file: ... --plain > log.txt)
uv run collector/otd_collector.py run --once          # one poll, then stop (a quick test of your keys)
uv run collector/otd_collector.py run --demo          # fake feeds, no keys needed, saves to data_demo/ (includes a simulated outage)
uv run collector/otd_collector.py run --interval 15   # seconds between polls (default 15, minimum 10)
uv run collector/otd_collector.py run --save-raw      # also keep every untouched download in data/raw/
uv run collector/otd_collector.py run --using-otd     # OTD as the main feed (Transport Stack becomes the fallback)
uv run collector/otd_collector.py run --no-fallback   # never switch feeds
uv run collector/otd_collector.py inspect             # summary of the data collected so far
```

Dashboard keys: `p` pause or resume, `f` fetch now, `+` / `-` poll faster / slower, `e` explanations on/off, `q` quit. A line at the top shows which feed is in use.

**One collector at a time:** a lock file `data/.collector.lock` stops two collectors (this one, or the collector page of the web dashboard) from saving into the same folder. Both use the same code and continue the same daily files; at the start this collector also reads today's file to remember what is already saved, so nothing is saved twice. If it says another collector is saving, stop that one first.

### The 5 steps of every poll (shown on screen)

| Step | What happens |
|---|---|
| 1 FETCH | Download the live file from **one** feed. Records the HTTP status, size and time taken. Errors are shown and retried. |
| 2 DECODE | Binary protobuf becomes one row per bus. An empty file (or under 20% of the usual number of vehicles) is **ignored** and retried in 5 seconds. Shows how many buses have a reported speed. |
| 3 VALIDATE | Every row is checked (table below). |
| 4 SAVE | New valid pings are appended to `data/clean/YYYY-MM-DD.csv.gz` (one file per day, Indian time). |
| 5 HEALTH | One line about the poll goes to `data/health/YYYY-MM-DD.csv`: a record of how reliable the feeds are, including which feed was used and every switch. |

### Cleaning rules

Rule: **drop only what is unusable, flag what is suspicious.**

| Result | Meaning | Kept? |
|---|---|---|
| `duplicate` | the bus has not sent a new position since the last poll (most rows) | no |
| `stale` | last ping older than 600 s (parked, GPS off) | no |
| `outside_area` | position outside the allowed box (27.9-29.9 N, 76.3-77.9 E: Delhi-NCR plus the interstate routes) | no |
| `no_position`, `no_time`, `future_time` | missing or impossible values | no |
| `gps_jump` | the bus seems to move faster than 100 km/h since its last ping | **yes, flagged** |

The limits are at the top of the script (`MAX_AGE_S`, `JUMP_KMH`, `BBOX`).
**Collection box.** Until 13 Dec 2026 the collector kept only pings inside 28.2-29.1 N, 76.6-77.7 E. From 13 Dec the box is 27.90-29.90 N, 76.30-77.90 E (Delhi-NCR plus the inter-state routes such as Panipat, Karnal, Rohtak and Meerut). Days collected before 13 Dec therefore miss the far-out pings of those routes.

<details>
<summary>Columns in <code>data/clean/*.csv.gz</code></summary>

| Column | Meaning |
|---|---|
| `fetched_at` | when we downloaded (epoch seconds) |
| `source` | `tstack` or `otd`: which feed this row came from |
| `ts` | the bus's own ping time (epoch seconds) |
| `vehicle_id` | number plate style id |
| `route_id`, `trip_id`, `start_date`, `start_time` | from the feed |
| `schedule` | `trip.schedule_relationship` (`SCHEDULED` or `ADDED`) |
| `lat`, `lon` | position |
| `speed_rep` | the raw number in the feed's speed field (empty for OTD rows, because OTD always sends 0). The unit is not assumed |
| `age_s` | `fetched_at - ts` |
| `dt_s` | seconds since this bus's previous saved ping |
| `moved_m` | metres since the previous saved ping |
| `speed_calc_kmh` | speed **calculated** from positions (distance / dt) |
| `flag` | empty or `gps_jump` |
| `trip_in_static`, `route_in_static` | 1 or 0: does the id exist in your static GTFS |
| `extra` | any field the feed sends that we did not expect, as JSON (empty normally) |

Dropped on purpose: `vehicle.label` (same as the id; kept in `extra` if it ever differs).
</details>

### One feed at a time, with a fallback

Each poll calls only the active feed. After 2 problems in a row (error, rejected key, empty or tiny file) the collector switches to the other feed and tries it right away. While on the fallback, every 4th poll the main feed is tried once; when it works again the collector switches back. The fallback only exists if you pasted both keys.

### Collecting for hours

- You do **not** need 24-hour collection. Sessions of 4-5 hours work. Cover the hours that matter (morning peak about 8-11, evening peak about 17-20, some off-peak and a weekend) and write down which hours your data covers.
- On a Mac keep the laptop awake with `caffeinate`: `caffeinate -dims uv run collector/otd_collector.py run --interval 15 --save-raw`. Plug in the charger and turn off sleep on other systems.
- A session adds to the same day file. A new session never overwrites old data. Always start from the same project folder, otherwise a new empty `data/` is created.
<!-- - The collector refuses to add rows to a file of today that has an older column layout. Rename the old `data/` folder and start again. -->
- A download is about 0.4-0.5 MB: about 80-105 MB of internet per hour at 15-20 s polling. Saved data is small (about 13 MB per hour).
- Back up `data/` once in a while. The feeds only show the present, so lost data cannot be downloaded again.
- Use `--save-raw` at least in the first weeks. If you change a cleaning rule later, you can run the cleaning again on the raw files.
- The API keys are removed from error messages before they are saved.

`inspect` shows, for every day: rows per feed, time between saved pings, reported and calculated speed with a **speed check** (does the reported speed follow the bus's movement, and in which unit), schedule_relationship against trip_id match, extra fields, flags, rows per hour and busiest routes. It also shows the feed health per feed (clean share, download time, vehicles, file age, problems, switches) and the rhythm of the feed (how far apart polls were, how many polls brought nothing new).

---

## Tool 3: Arrival detection (`build_arrivals.py`)

The feed only gives dots: "bus X was at this latitude and longitude at this time". ETA models, headways and bunching need to know **when each bus reached each stop**. This script finds that, offline, from the files the collector saved.

> "Arrival" here means the time the bus **passes** the stop position. It does not say that the bus really stopped or opened its doors (buses stop only on demand).

### Commands

```bash
uv run eta/build_arrivals.py selftest                    # simulated buses with known truth: how accurate is the method?
uv run eta/build_arrivals.py run                         # only NEW or CHANGED days in data/clean/
uv run eta/build_arrivals.py run --date 2026-10-11       # one day
uv run eta/build_arrivals.py run --force                 # redo days that are already up to date
uv run eta/build_arrivals.py run --routes 2097,1957      # only these route_ids
uv run eta/build_arrivals.py run --no-shapes             # straight lines between stops instead of the real road line
uv run eta/build_arrivals.py run --no-trip-id            # do not use trip_id to cut runs (if it changes too often)
uv run eta/build_arrivals.py run --no-pings              # do not write the pings file (the ETA scripts need it, so skip it only if you do not train)
uv run eta/build_arrivals.py show --vehicle DL51EV2595   # one bus step by step: pings, progress along route, arrivals
```

The real road line from `shapes.txt` is used **by default**. If `shapes.txt` or a `shape_id` column is missing, the script says so and uses straight lines between stops.
Stop the collector (or wait for a poll to finish) before running this, so the day file is not being written while it is read. If you get a read error, run it again.

### The 5 steps (printed while it runs)

1. **LOAD:** the stop list of every `route_id` (the longest trip in `stop_times.txt`) and the route line (real road shape by default). Cached after the first run.
2. **MATCH:** for every ping, how far it is from its route line and how many metres along the route it is. Pings the collector flagged as GPS jumps are skipped.
3. **RUNS:** pings are cut into runs (one trip of one bus). A new run starts after 300 s without a ping, or when the bus's position along the route falls back by more than 250 m. One-off position spikes are removed. A trip that mostly moves **against** the direction of its route_id is marked `direction_ok = False` and not used. The report shows a `trip_id check` (pings per bus, route and trip_id group).
4. **ARRIVALS:** between the two pings just before and just after a stop, the pass time is interpolated: `time = t1 + (stop_progress - progress1) / (progress2 - progress1) * (t2 - t1)`.
5. **SAVE:** writes the arrivals, runs and pings files below, then prints a quality report.

### Output files (in `data/arrivals/`)

| File | Content |
|---|---|
| `<date>_arrivals.csv.gz` | one row per bus and stop passed |
| `<date>_runs.csv.gz` | one row per run, with checks |
| `<date>_pings.csv.gz` | the pings of the usable runs with their position along the route; used by the ETA scripts (`eta_eval.py`, `train_eta.py`, `train_eta_v2.py`). Skip it with `--no-pings` |
| `<date>_settings.json` | the settings used; a day is rebuilt if its settings or data change |

<details>
<summary>Columns</summary>

**arrivals:** `run_id`, `route_id`, `vehicle_id`, `trip_id`, `stop_idx` (0 is the first stop of the route_id), `stop_id`, `arrive_ts` (epoch seconds), `arrive_ist` (HH:MM:SS), `gap_s` (seconds between the two pings used), `span_m` (metres between them), `speed_kmh` (speed around the stop), `quality` (`good` gap up to 40 s, `ok` up to 90 s, `coarse` above that), `rep_speed_a` and `rep_speed_b` (the raw reported speed of the ping before and after the stop; empty for OTD rows), `stop_prog_m` (metres along the route where the stop is).

**runs:** `run_id`, `vehicle_id`, `route_id`, `trip_id`, `off_route_share`, `t_start`, `t_end`, `n_pings`, `prog_start`, `prog_end`, `direction_ok`, `usable`.

**pings:** `run_id`, `route_id`, `vehicle_id`, `ts` (ping time, epoch seconds), `prog` (metres along the route line), `speed_rep` (the raw reported speed), `calc_route_kmh` (speed along the route since the previous ping, empty when the gap is not between 15 and 120 s).
</details>

### Settings

| Option | Default | Meaning |
|---|---|---|
| `--on-route` | 100 m | a ping within this distance of the route line counts as on the route |
| `--max-gap` | 120 s | an arrival is dropped if the two pings around the stop are further apart |
| `--run-gap` | 300 s | no ping for this long cuts a run |
| `--vmax` | 20 m/s | fastest believable speed for the spike filter |
| `--no-shapes` | off | use straight lines between stops |
| `--no-trip-id` | off | cut runs without using trip_id |
| `--no-pings` | off | do not write the pings file |
| `--force` | off | rebuild days that are up to date |

### Days and sessions

- The collector writes one file per Indian date. Sessions on the same day are in the same file and stay apart for analysis (a 300 s silence cuts a bus's run).
- `run` only processes days that are new, whose data changed, or whose settings changed. Other days are skipped.

### Reading the quality report

The report shows the share of pings near their route line (and the distance breakdown), routes with the lowest match, how many spikes were removed, runs moving against their route label, arrival quality, coverage, a stop-to-stop speed check, and how the reported speed compares with the speed around the stop. Use `show --vehicle ...` to follow one bus and compare an arrival time with what you know.

### Results on our 31 days (20 Oct to 20 Dec 2026)

- **Data:** 51.7 million saved pings (35,082 flagged as GPS jumps, 0.07%), 1,002,530 runs and 8,719,811 stop arrivals. 596,625 runs (60%) are usable, 42,576 (4.2%) move against the direction of their route_id and 363,329 (36%) are too short.
- **Match with the route line:** on each day 78-86% of the pings (84% on average) are within 100 m of the line of their route_id.
- **Arrival quality:** `good` 69%, `ok` 27%, `coarse` 4%. Median gap between the two pings around a stop: 33 s.
- **Coverage:** on each day 76-96% (about 90% on average) of the stops that buses drove past got an arrival time.
- **Stop-to-stop speed check:** only 0.2-0.4% of the stop-to-stop times on a day mean a speed over 60 km/h (`473UP` and `473DOWN` are on top on most days).
- **Hours:** the collector ran for a few hours on each day, and the hours differ from day to day. 10 of the 31 days are weekend days.

### Limits to remember

- Only the longest trip pattern of each route_id is used.
- If a bus waits at a stop, the interpolated time falls somewhere inside the ping gap, so the error is at most the gap.
- The self-test uses simulated buses (GPS noise about 6 m, pings every 10-30 s). Real accuracy must be checked on real data.

---

## Tool 4: Feed comparison (`compare_feeds.py`)

Downloads the OTD and the Transport Stack feed and compares them. It has its own small reader for the GTFS-Realtime file, so it also finds fields that are **not** in the standard format.

```bash
uv run tools/compare_feeds.py                          # one snapshot of each feed
uv run tools/compare_feeds.py --polls 4 --interval 15  # also compare how often each feed changes
uv run tools/compare_feeds.py --offline samples/feed_compare   # analyse the files saved by an earlier run (no keys needed)
uv run tools/compare_feeds.py --samples 5              # show more sample buses
```

What it shows: the download details, the file headers and entity types (vehicle positions, trip updates, alerts), freshness of the data, a table of every field in each feed (how often it is present, how often it is zero), extra fields outside the standard, the fields that matter for this project, whether the two feeds describe the same buses and whether their values agree, whether ids match your static GTFS, sample data, and a summary. Everything is saved in `samples/feed_compare/report.txt` (keys are never written there) together with the two downloaded files.

---

## Tool 5: ETA prediction (folder `eta/`)

The question: *at a given moment, how many seconds until this bus reaches each of its next stops?* The "real" answer comes from `build_arrivals.py` (when the bus really passed that stop). A test case is: one ping of a bus plus one of its next 1-6 stops.

| Step | Command | Result |
|---|---|---|
| 1. typical times | `uv run eta/build_eta_table.py build` (`check` and `selftest` also work) | `data/eta_table.csv.gz`: the typical (median) time between two neighbouring stops of a `route_id`. This is the **history ETA** |
| 2. simple rules | `uv run eta/eta_eval.py` | typical route time, one typical speed, calculated speed, feed number: how good is each. It needs a lot of memory (it stopped with a memory error on a PC with 8 GB RAM) |
| 3. model v1 | `uv run eta/train_eta.py` | the first LightGBM model (kept for comparison) |
| 4. model v2 | `uv run eta/train_eta_v2.py` | the model used by the explorer and the dashboard: recent buses as inputs, a 10-90% range, saved in `models/` |
| 5. leave-one-day-out | `uv run eta/train_eta_v2.py --mode cv` | trains on all the other days and tests on each day in turn (slow: 1 h 42 min on our data) |
| 6. timetable | `uv run eta/timetable_baseline.py` | the official GTFS timetable used as an ETA (route and time of day only), compared with the AI on the same cases |
| 7. replay test | `uv run eta/replay_eta.py --clean data/clean/2026-12-16.csv.gz` | runs a saved day through `live_eta.py` and compares its numbers with the training script |

Useful options of the training and test scripts: `--threads 5` (fewer CPU threads: slower but cooler, good for a laptop), `--cool 30` (seconds to rest after each model) and `--no-color`. `train_eta_v2.py` also has `--max-train` (fewer training cases, less memory) and `--backend lightgbm|sklearn`.

**How the test is made.** The days are ordered in time. The first part trains (60%), the next part validates (20%), and the **last part is the test** (20%, the model never sees it). Errors are in seconds: guess minus real time. On our 31 days there are 26,368,037 cases and the test part starts after 14 Dec 18:30 IST (5,273,687 test cases).

**Results on the 31 collected days** (test cases: next 1-6 stops):

| Method | mean error | typical (median) error | within 1 min | within 2 min |
|---|---|---|---|---|
| **AI model v2** | **85 s** | **40 s** | **62%** | **80%** |
| AI v2 without the feed speed number | 86 s | 41 s | 62% | 80% |
| AI v2 without the recent-buses inputs | 87 s | 42 s | 61% | 80% |
| AI model v1 (first model, separate run) | 85 s | 42 s | 61% | 80% |
| History x time of day | 103 s | 47 s | 57% | 77% |
| History (typical stop-to-stop times) | 111 s | 49 s | 56% | 74% |
| Route typical speed | 130 s | 75 s | 43% | 65% |
| Calculated speed | 211 s | 103 s | 36% | 54% |
| Feed number as speed | 273 s | 164 s | 25% | 41% |

- The AI v2 is **17% better** than the best simple rule (history x time of day, 103 s) and 23% better than plain history (111 s). It is better than the history ETA on all 862 routes that have test cases.
- By how far ahead (1, 2, 3-4, 5-6 stops): AI 59, 73, 90, 105 s; history x time of day 76, 89, 108, 125 s.
- Buses that stand still are hard (AI 167 s against 229 s for history x time of day); moving buses: AI 64 s against 73 s.
- The recent-buses inputs (`rc10`, `rr20`) help a little (87 s to 85 s). The feed speed number adds almost nothing (1 s), because the feed speed is not a real speed.
- **v1 and v2 have the same mean error (85 s).** The gain of v2 is a stronger baseline to compare with (history x time of day), the recent-buses inputs, the tests without single inputs, and calibrated ranges. Model v1 relies mostly (68%) on one input, the history ETA.
- **Range:** the 10-90% range should hold the real time in about 80% of the cases. Before calibration it held in 76%; after calibration it holds in 79% (typical width 192 s). By 1, 2, 3-4, 5-6 stops ahead the range holds in 79, 79, 78, 78% of the cases and is 83, 138, 205, 275 s wide.
- **Leave-one-day-out** (each day is tested with a model trained on all the other days; 26 days, the five partial days 20 Oct, 25 Nov, 2 Dec, 3 Dec and 15 Dec have too few cases to be tested alone): the AI is better on **all 26 days**, by 13-24%, on average **16%** (mean error AI 86 s, history x time of day 103 s, history 114 s, route typical speed 130 s). The hardest days were Sat 31 Oct (AI 136 s), Sat 19 Dec (120 s) and Fri 30 Oct (116 s). The history of each tested day is learned from the other days, which may include later days: this shows how well the model works on a new day, it is not a forecast of the future.
- **Official timetable as an ETA** (96% of the test cases have a scheduled trip of that route within 45 minutes; every row uses the same cases):

| Method | mean error | typical error | within 1 min | within 2 min |
|---|---|---|---|---|
| AI model v2 | 84 s | 40 s | 62% | 81% |
| History x time of day | 101 s | 46 s | 58% | 77% |
| **Official timetable** | **142 s** | **77 s** | **43%** | **64%** |

  The AI has a 41% lower mean error than the timetable and is closer to the real time in 70% of the cases. The timetable is weakest from 16h to 20h (201 s against 120 s for the AI). The timetable guess does not know where the bus really is in its trip, so this is a plain baseline and **not** a lateness measure.
- **Simple rules with `eta_eval.py`** use another split (they learn on the first 60% of the time until 6 Dec and test on the rest), so do not compare their numbers directly with the table above. Typical route time 118 s, one typical speed 126 s, calculated speed 196 s, feed number 240 s mean error. Only 152 buses send feed numbers that look like real speeds (whole km/h divided by 3.6); even for them the calculated speed (170 s) is better than the feed number (213 s). So the feed number is not used.
- **Replay check of the live engine** (`replay_eta.py`, Wed 16 Dec 07:17-09:40, after the training cutoff): the live engine and the training script agree. 0 of 1,174,831 pings get a different GPS-jump flag; the arrivals found offline and live agree in 99.95% of the cases (times within 0.15 s); 18 of 19 model inputs are identical on all common cases (only "stops ahead" differs on 2.7%); the AI gives the same error with the live inputs (65 s, range holds in 80%) as with the training inputs. The "recent buses" inputs need about 10 minutes after the start (and about 20 minutes to be fully warm). The engine handles 37,000 pings a second (one poll takes about 0.1 s). This check covers one morning of one day, replayed from saved files.

**Limits.** Every day was collected for a few hours only (the hours differ from day to day, 06:00-23:00 in total) and 10 of the 31 days are weekend days, so the results are for the collected hours and errors of different days are not directly comparable. The static GTFS must be recent: buses with a `route_id` that is not in it cannot be used.

---

## Tool 6: Monitoring and analytics (`monitor_analytics.py`)

Works offline on `data/arrivals/` and answers: *is the service running well, and what does the network look like?*

```bash
uv run analytics/monitor_analytics.py selftest                  # simulated service with known problems: are they found?
uv run analytics/monitor_analytics.py run                       # all days in data/arrivals/
uv run analytics/monitor_analytics.py run --date 2026-11-09     # one day
uv run analytics/monitor_analytics.py run --plots               # also save PNG charts (extra waiting time per route, speed by hour, city-wide slowness; needs matplotlib)
```

| Part | What it shows |
|---|---|
| Headways, bunching, wait time | time between buses of a `route_id` at a stop, how many are bunched (under 25% of normal) or in long gaps (over 2x normal), extra waiting time, and a regularity score (CV) compared with random arrivals |
| Stop-to-stop times | speeds and the time-of-day effect, weekday and weekend |
| Slow windows | 15-minute windows where a route is much slower than its usual time for that hour |
| Stalls and long halts | a bus that needed more than 5 minutes (and 6x the usual) between two stops, with terminals marked |
| Reliability, speed by hour, hotspots | buffer index per route, median speed by hour, slowest sections, congestion hotspots where several routes agree |
| Busiest stops and fleet | passes per day and active buses per hour |

Results are printed and saved as CSV files in `data/analytics/`. Findings on our 31 days (20 Oct to 20 Dec 2026):

- **Spacing.** 4.9 million headways on 1,986 route_ids. All routes together: median headway 11.2 min, 11.9% of the gaps are bunched and 16.4% are long gaps. Buses that arrive completely at random would give about 16% and 25%, so the service is a little better than random, but far from regular. Of the 1,083 ranked routes that have a regularity score (CV), 48 are regular (CV under 0.5), 436 somewhat regular (0.5-0.8), 599 random-like (0.8-1.2) and none clustered (over 1.2). Bunching is about the same in every hour of the day (10-13%).
- **Speed.** Median stop-to-stop speed 22.1 km/h. On weekdays it falls from 25.0 km/h at 07h to 17.0 km/h at 18h and rises again to 27.6 km/h at 23h; on weekends it falls from 29.8 km/h at 06h to 18.9 km/h at 18-19h. At 18h a weekday stop-to-stop trip takes 1.10 times its all-day usual time.
- **Slow windows.** The slowest window of one route was 4.6 times its usual time (211DOWN, 6 Nov, 11:30). The whole city was never more than 1.15 times slower than usual (highest 1.11 on 31 Oct at 17:45), so the whole city never gets much slower than usual at once.
- **Long halts.** 21,642 halts (0.29% of the stop-to-stop trips), 6,447 of them at terminals. On the route they are mostly parked buses and driver breaks.
- **Hotspots and busiest stops.** The slowest sections where several routes agree are NSIC to Kalkaji Mandir (4.9 km/h, 18 routes) and Dispensary Paharganj to New Delhi Railway Station Gate (4.9 km/h, 10 routes). The busiest stop is Police Station Najafgarh (380 bus passes a day, 97 route_ids).

**Limits.** Trip IDs do not link to the timetable, so there is no "late against the timetable". Everything is measured between buses, or against the usual time of the same route. A missed arrival makes a headway look longer, so long gaps can be false alarms; bunching is the safer signal. Long halts are mostly parked buses and driver breaks.

---

## Tool 7: Web dashboard (folder `dashboard/`)

The features of the terminal explorer in a browser, plus a journey planner and a live analytics monitor. It is a FastAPI server with one HTML page (Leaflet map). It reuses our own parts: the explorer for the static data and road shapes, `eta/live_eta.py` for the AI ETA, and the history table. Full details are in [`dashboard/README.md`](dashboard/README.md).

```bash
uv sync                                          # once (fastapi and uvicorn are in pyproject.toml)
uv run python dashboard/build_headways.py        # once, and again when new days are collected
uv run python dashboard/build_speed_by_hour.py   # once, and again when new days are collected
uv run python dashboard/run.py --demo            # fake buses: open http://127.0.0.1:8000/  (API docs at /docs)
uv run python dashboard/run.py                   # live: needs .env keys, gtfs/, data/eta_table.csv.gz (and models/ for the AI ETA)
uv run python dashboard/test_core.py             # tests (also test_planner.py, test_monitor.py, test_collector.py); no keys needed
```

| Part | What it shows |
|---|---|
| **Buses** (opens first) | every bus of the feed on the map; type a route (for example `764UP`) to see its road line, stops and buses; click a bus for its panel (position, calculated speed, progress, next stops with ETA and range); find a bus by its vehicle number |
| **Plan a trip** | journey search (walk, bus, transfers, walk) with a confidence label for each option; leave now or at a chosen time |
| **Stop board** | the next buses at a stop with history ETA and AI ETA (with range) |
| **Feed check** | how many ids match the static data, the buses that cannot be placed on a route, which fields the feed fills |
| **Analytics Monitor** | live tiles and charts (buses running, traffic number, average speed against the usual speed of the hour), slow road stretches (hotspots), slow routes, **bunched buses** (buses closer than 25% of the usual gap, in 2 feed updates in a row) and **halted buses**; a bus that stays within 30 m for 5 minutes or more (parked, on a break) is left out of the bunching and long-gap lists and counted separately |
| **Collector page** (`/collector`) | a switch (OFF at every start) that saves the dashboard's own downloads into `data/clean`, `health` and `raw`, with the same rules and files as `otd_collector.py`; no extra API requests; one collector at a time (lock file). |

Rules kept everywhere: nothing is compared with the timetable (no "late by X min", because trip ids do not link to it) and the speed field of the feed is not used. The tests (77, 41, 85 and 37 checks) run on demo and simulated data.

---

## Tool 8: Data freeze runner and parked-bus study (`freeze/`, `analysis/`)

### `freeze/run_chain.py`: make all the numbers again in one go

When new days are collected, or the static GTFS changes, all result files must be made again in the right order. This script does it on Windows, Mac and Linux. Every line a step prints is shown on the screen **and** saved in a text file.

```bash
uv run python freeze/run_chain.py                          # steps 1-9
uv run python freeze/run_chain.py --extras                 # also step 11 (simple rules) and 12 (model v1)
uv run python freeze/run_chain.py --cv                     # also step 10 (leave-one-day-out, slow)
uv run python freeze/run_chain.py --only 10                # only one step (or a list: --only 11,12)
uv run python freeze/run_chain.py --from 6                 # carry on from step 6 after a stop or an error
uv run python freeze/run_chain.py --dry-run                # only show what it would run
uv run python freeze/run_chain.py --threads 3 --cool 30    # cooler and slower (good for a laptop)
```

| Step | Script | What it makes |
|---|---|---|
| 1 | `collector/otd_collector.py inspect` | summary of the collected days |
| 2 | (copy) | backup of `models/`, the ETA table and `data/analytics/` as `*_before_<date>` |
| 3 | `eta/build_arrivals.py run` | stop passing times (only new or changed days; `--force-arrivals` redoes all) |
| 4 | `eta/build_eta_table.py build` | typical stop-to-stop times (history ETA) |
| 5 | `analytics/monitor_analytics.py run` | monitoring and analytics tables |
| 6, 7 | `dashboard/build_headways.py`, `dashboard/build_speed_by_hour.py` | usual gap between buses and usual speed by hour |
| 8 | `eta/train_eta_v2.py` | the AI ETA models (the main result) |
| 9 | `eta/timetable_baseline.py` | AI against the official timetable |
| 10 | `eta/train_eta_v2.py --mode cv` | leave-one-day-out test (only with `--cv` or `--only 10`) |
| 11, 12 | `eta/eta_eval.py`, `eta/train_eta.py` | simple rules and model v1 (only with `--extras` or `--only`) |

Before it starts it checks Python, numpy and pandas, LightGBM (it stops if LightGBM is missing, unless you add `--allow-sklearn`), the data and GTFS files, and 3 GB of free disk space. It keeps the computer awake (best effort). A step that fails stops the chain (add `--keep-going` to go on). The results go to `data/freeze_<date>/`: one text file per step, `all_output.txt`, `summary.txt`, `status.json` and `outputs.zip` (all the text files, small). On our 31 days model v2 took about 20 minutes, model v1 17 minutes and the leave-one-day-out test 1 h 42 minutes.

### `analysis/parked_buses.py`: do standing buses disappear from the feed?

A read-only study of the saved days (it writes only into `data/analysis/parked/`). A bus "stands" when its pings stay within 30 m of the first ping of the run for 2 minutes or more (`--radius`, `--min-minutes`). The results below count the runs of 5 minutes or more.

```bash
uv run python analysis/parked_buses.py                    # all saved days
uv run python analysis/parked_buses.py --days 3           # only the last 3 days
uv run python analysis/parked_buses.py --route 543AUP     # also list every long standing of that route (short name or route_id)
uv run python analysis/parked_buses.py --no-gtfs          # faster; skips the "metres from the route end" parts
```

Results on our 31 days (`summary.txt`, and the table of all standing runs in `episodes.csv.gz`):

- 388,028 standing runs of 5 minutes or more (about 12,500 a day). After such a stand 91% of the buses move on within 10 minutes. Parked buses **keep sending pings** (median 33 s between pings; the 90th percentile went up from 61 s to 120 s when more days were added, the reason is not known), they do not vanish from the feed; only 1% of the runs have a silent hole of 10 minutes or more inside.
- GPS wander while standing is small: a typical long stand wanders 14 m and 99% of them stay within 31 m. A 90 m circle finds only 5.5% more stands than the 30 m circle, so 30 m is enough.
- 62% of the long stands are within 200 m of a route end, but about 21% are more than 1 km from any end.
- The `route_id` does **not** reliably show the end of a trip: near a route end it is unchanged when the bus leaves in 66% of the cases. When it changes on leaving, 57% of the changes are UP to DOWN of the same line (for example `764UP` to `764DOWN`).
- Buses queue at the ends: up to 23 buses of one `route_id` stood together within 1 km of the same route end (`628STL-GHD-IDOWN`, 18 Dec, 22:47). Five of the 12 biggest queues are from 9 Nov, the day after Diwali (a holiday effect is only a guess).
- Because of this, the live bunching of the dashboard leaves out buses that stand within 30 m for 5 minutes or more.

---

## How the tools fit together

```
Transport Stack feed (main) ─┐
                             ├─► collector/otd_collector.py ──► data/clean, data/health (and data/raw)
OTD feed (fallback) ─────────┘          │
                                        │        GTFS static files (gtfs/)
                                        ▼                 │
                               eta/build_arrivals.py ◄────┘ ──► data/arrivals/
                                        │
              ┌─────────────────────────┼───────────────────────────┐
              ▼                         ▼                           ▼
 eta/build_eta_table.py        eta/train_eta_v2.py       analytics/monitor_analytics.py
 (history ETA table)           (AI ETA models, ranges)   (headways, bunching, hotspots)
              │                         │                           │
              │                         ├─► eta/timetable_baseline.py (AI against the timetable)
              │                         │                           ▼
              │                         │          dashboard/build_headways.py, build_speed_by_hour.py
              └──────────┬──────────────┘                           │
                         ▼                                          ▼
 explorer/delhi_bus_tui.py  ◄── one live feed (+ fallback) + gtfs/ + eta/live_eta.py    (live data, history ETA and AI ETA)
 dashboard/run.py           ◄── the same engine in a browser + headways + speed by hour (map, planner, live monitor)
 tools/compare_feeds.py     ◄── both feeds, one snapshot each                           (for comparing them)

 freeze/run_chain.py        runs the whole chain above and saves every output
 analysis/parked_buses.py   reads data/clean and studies buses that stand still
```

## Two feeds: which one is used when

| | Delhi Transport Stack | OTD Delhi |
|---|---|---|
| Role | main feed in the explorer and the collector | fallback (or main with `--using-otd`) |
| Key sent as | `x-api-key` header | `?key=` in the URL |
| Speed field | has values (meaning being checked) | always 0 |
| Freshness | about 10 s older pings than OTD | fresher |
| `trip_id` in static GTFS | 0% | about 5-9% |

Only **one** feed is called per refresh or poll. After 2 problems in a row (error, rejected key, empty or tiny file) the tool switches to the other feed; while on the fallback, every 4th refresh the main feed is tried once, and the tool switches back when it works. `--no-fallback` turns this off.

## What we learned about the Delhi feeds

Observations from the author's own data (20 Oct to 20 Dec 2026, 31 collection days). They may change over time, so check them on your data (the `i` screen of the explorer, `otd_collector.py inspect` and `compare_feeds.py` show these numbers).

- **Same buses, same fields.** In a side-by-side check both feeds had the same 3,573 buses (same ids) and the same vehicle fields. Neither has bearing, odometer, stop id, stop status, occupancy, congestion level or number plate, and neither has trip updates or alerts. The only field that differs in content is the **speed**: OTD always sends 0, Transport Stack sends values.
- **Transport Stack is older.** Its file was about 19 s older and its pings about 11 s older than OTD's for the same bus (older for 94% of buses).
- **Rhythm.** Buses report about every 30 s (median 33 s between saved pings over all days, 90th percentile about 60 s), and the feed file is renewed about every 36 s. About 19% of our polls (21 s apart) brought no new rows. Polling every 15-20 s catches almost every ping; 10 s brings nothing more.
- **Reported speed is not a real speed.** In the Transport Stack feed the speed field is present on every row, but it does not follow the movement: its rank correlation with the speed calculated from positions is about -0.6 on average over our days (-0.74 to -0.42). In the ETA model, taking the number out costs only about 1 second, and used alone as an ETA speed it is the worst rule (273 s mean error). Only 152 buses send numbers that look like real speeds. The collector still saves the raw value in `speed_rep` and `inspect` runs a speed check; `tools/speed_probe.py` looks at it closer. Use the calculated speed or the history ETA.
- **`route_id` carries the direction.** The static data has 2,574 route ids with a usable stop list (in the static files of December), each one direction of one route variant (names like `102AUP`, `102ADOWN`; `direction_id` is 0 everywhere). `route_id` matches the static data 100% in both feeds. The label is not reliable at the end of a trip: see Tool 8.
- **`trip_id` does not link to the timetable.** Transport Stack: every trip is `ADDED` and 0% of trip ids are in the static `trips.txt` (its ids look like `1529_07_05_9966`). OTD: 5-9% match (ids like `1529_7_5`), and it has both `SCHEDULED` and `ADDED` trips. `schedule_relationship` is not constant.
- **Empty answers.** About 4% of OTD polls returned an empty file (a header only, HTTP 200).
- **GPS quality is good.** About 0.07% of the saved pings (35,082 of 51.7 million) look like impossible jumps.
- **Wrong direction labels.** 4.2% of the runs (42,576 of 1,002,530) move against the direction of their route_id.
- **Transport Stack is the better main feed.** In our collection the Transport Stack answered 16,561 polls and 99.5% of them were clean (median 5,076 vehicles in the file). The OTD fallback was used in 80 polls and only 22.5% were clean (HTTP 410, connection errors and a rejected key).
- **Buses that stand still keep sending pings.** About 12,500 stands of 5 minutes or more a day, and after 91% of them the bus moves on within 10 minutes. They do not vanish from the feed (see [Tool 8](#tool-8-data-freeze-runner-and-parked-bus-study-freeze-analysis)).

## Troubleshooting

| Problem | What to do |
|---|---|
| `No ... API key found` | Copy `.env.example` to `.env` and put your key in it (see [step 5](#5-paste-your-keys-in-the-env-file)). Run the tool from the project folder. |
| `API key rejected` or HTTP 401 / 403 | Check the key and that it is for the right feed (Transport Stack key in `TSTACK_API_KEY`, OTD key in `OTD_API_KEY`). |
| `Missing gtfs/...` | Put the static GTFS `.txt` files in `gtfs/` (or use `--gtfs`). |
| Map goes blank for a moment | The server sent an empty file. The app keeps the old data and shows a warning. |
| Header shows `(fallback)` | The main feed had problems; the other feed is in use. The tool switches back by itself. |
| Many HTTP errors during a session | Your internet dropped (laptop sleep, hotspot). The collector retries; only the gap is lost. Both feeds fail at the same time in this case. |
| Garbled screen | The terminal is too small. Use at least 120 x 35. |
| `curses` error on Windows | Install `windows-curses` (it is in `requirements.txt`). |
| `lightgbm` import error on a Mac | Run `brew install libomp`. |
| First run is slow | It is reading `stop_times.txt`. The result is cached. |
| `AI ETA is off ...` at start | The `models/` folder has no model files, or LightGBM is not installed. Run `uv run eta/train_eta_v2.py` (and `uv sync`). The explorer then uses the history ETA. |
| `warming up (0/100 events)` stays low | The AI needs 100 stop-to-stop events from the live feed in 10 minutes. Wait a few minutes; it does not start if the feed has problems. |
| History ETA missing (speed ETA only) | `data/eta_table.csv.gz` was not found. Run `uv run eta/build_eta_table.py build` after `build_arrivals.py`. |
| Many buses unresolved (`u` in the `i` screen) | The static GTFS is older than the feed. Download the newest static files, then run `build_arrivals.py run --force` and the rest of the chain again. |
| Read error in `build_arrivals.py` | The collector was writing the file. Stop it and run again. |
| `MemoryError` in `eta/eta_eval.py` | The script needs several GB of free memory (it failed on a PC with 8 GB RAM). Run it on a bigger machine, or skip it: the main results do not need it. |
| `run_chain.py` stops at the start with a LightGBM message | LightGBM is not installed or does not load. Run `uv sync` (on a Mac `brew install libomp`), or add `--allow-sklearn` to use scikit-learn (slower and a little different). |
| `ModuleNotFoundError: fastapi` when starting the dashboard | Run `uv sync` (or `uv add fastapi uvicorn`) once. |
| Dashboard page opens but has no buses | Check the keys in `.env`, or try `uv run python dashboard/run.py --demo` to see if the page itself works. |
| Collector page says another collector is saving | A lock file shows that `otd_collector.py` (or another dashboard) already writes to `data/`. Use only one collector at a time. |

<!-- | `older collector` message at start | A file of today was written with an older column layout. Rename the old `data/` folder and start again. | -->

## Security and data notes

- **Never commit your API keys.** The keys sit in your env file, so keep them only in your local copy and make sure it is added in .gitignore. A key is also part of the OTD request URL, so do not paste full request URLs into public places. Tools hide the keys in error messages and saved files.
- The `.gitignore` of this repo already keeps out `.env`, `data/` (except the folder markers and the static zip), `models/`, the static `gtfs/*.txt` files and the `gtfs/.*.pkl` caches. Check `git status` before every commit.
- The static data and the live feeds belong to the Delhi Government and are provided by the OTD portal (with IIIT-Delhi, DTC and DIMTS) and the Delhi Transport Stack. Read and follow their terms. Do not publish raw collected data unless the terms allow it.

## Roadmap

- [x] Live bus explorer (map, stop boards, reported and calculated speed, Google Maps links, two feeds with fallback)
- [x] Data collector with cleaning, a feed health log and a fallback feed
- [x] Arrival detection with real road shapes and a quality report
- [x] Feed comparison tool
- [x] Understand and validate the reported speed of the Transport Stack feed (it is not a real speed)
- [x] ETA dataset from arrivals, and baselines (typical times, speeds)
- [x] ETA models (LightGBM) with a 10-90% range, live in the explorer
- [x] Test of the AI ETA against the official timetable and a leave-one-day-out test
- [x] Replay test: the live ETA engine gives the same numbers as the training script
- [x] Headway, bunching and route analytics (`monitor_analytics.py`)
- [x] Web dashboard, version 1 (bus map, planner, stop board, feed check, live monitor, collector page)
- [x] Data freeze runner (`freeze/run_chain.py`) and the parked-bus study
- [ ] More data: weekday mornings, more weekend days
- [ ] Better ETA inputs (buses just ahead) and a GRU/LSTM model
- [ ] Phone layout of the dashboard
- [ ] Check the standing-bus rule of the dashboard on more live days

---

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to report a problem or send a change.
