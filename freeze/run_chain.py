#!/usr/bin/env python3
"""
run_chain.py - runs the whole "number generation" chain once (data freeze) and saves every output.

Works the same on Windows, Mac and Linux (only Python is needed, no tee / caffeinate / bash).
Every line that a step prints is shown on the screen AND saved in a text file, so nothing needs to be copied by hand.

Start it from the project folder (the one with eta/, collector/, data/), with the same Python that has the packages:
    uv run python freeze/run_chain.py                 the chain (steps 1-9), about 1-2 hours
    uv run python freeze/run_chain.py --cv            ... and the leave-one-day-out test at the end (long: about 2-3 hours)
    uv run python freeze/run_chain.py --only 10       only the leave-one-day-out test
    uv run python freeze/run_chain.py --from 6        carry on from step 6 (after a stop or an error)
    uv run python freeze/run_chain.py --dry-run       only show what it would run
    uv run python freeze/run_chain.py --threads 3 --cool 30    cooler and slower (fewer threads, pause after each model)

The steps (fast ones first, so the first numbers come early):
    1 inspect          collector/otd_collector.py inspect        the days, rows, buses and hours collected
    2 backup           copies models/, data/eta_table.csv.gz and data/analytics/ to *_before_<tag> (nothing is overwritten)
    3 arrivals         eta/build_arrivals.py run                 stop passing times (only new or changed days)
    4 eta_table        eta/build_eta_table.py build              typical stop-to-stop times (history ETA)
    5 analytics        analytics/monitor_analytics.py run        monitoring and analytics tables
    6 headways         dashboard/build_headways.py               usual gap between buses (live bunching)
    7 speed_by_hour    dashboard/build_speed_by_hour.py          usual speed by hour (live monitor)
    8 train_eta_v2     eta/train_eta_v2.py                       the AI ETA models (the main result)
    9 timetable        eta/timetable_baseline.py                 AI against the official timetable
   10 cv               eta/train_eta_v2.py --mode cv             leave-one-day-out (only with --cv or --only 10)

Results go to  data/freeze_<date>/ :  one text file per step, all_output.txt (everything), summary.txt, status.json,
and outputs.zip (all the text files, small: this is what to send). A step that fails stops the chain (use --keep-going to go on);
the files already made stay, and --from N carries on.
Nothing in data/clean, data/arrivals-before-the-run or the code is deleted. Step 3 and later write their normal result files.
"""
import argparse
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def steps(a):
    run = ["--threads", str(a.threads)] + (["--cool", str(a.cool)] if a.cool else [])
    arr = ["eta/build_arrivals.py", "run"] + (["--force"] if a.force_arrivals else [])
    return [
        dict(n=1, key="inspect", title="What was collected (inspect)", cmd=[PY, "collector/otd_collector.py", "inspect"]),
        dict(n=2, key="backup", title="Back up the old models, ETA table and analytics", cmd=None),
        dict(n=3, key="arrivals", title="Stop passing times (build_arrivals)", cmd=[PY] + arr),
        dict(n=4, key="eta_table", title="Typical stop-to-stop times (build_eta_table)", cmd=[PY, "eta/build_eta_table.py", "build"]),
        dict(n=5, key="analytics", title="Monitoring and analytics (monitor_analytics)", cmd=[PY, "analytics/monitor_analytics.py", "run"]),
        dict(n=6, key="headways", title="Usual gap between buses (build_headways)", cmd=[PY, "dashboard/build_headways.py"]),
        dict(n=7, key="speed_by_hour", title="Usual speed by hour (build_speed_by_hour)", cmd=[PY, "dashboard/build_speed_by_hour.py"]),
        dict(n=8, key="train_eta_v2", title="AI ETA models (train_eta_v2)", cmd=[PY, "eta/train_eta_v2.py"] + run),
        dict(n=9, key="timetable", title="AI against the official timetable (timetable_baseline)", cmd=[PY, "eta/timetable_baseline.py"] + run),
        dict(n=10, key="cv", title="Leave-one-day-out test (train_eta_v2 --mode cv)", cmd=[PY, "eta/train_eta_v2.py", "--mode", "cv"] + run, optional=True),
    ]


def hms(s):
    s = int(s)
    return f"{s // 3600}h {s % 3600 // 60:02d}m {s % 60:02d}s" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


class Tee:
    """Everything printed goes to the screen and to the open files."""
    def __init__(self):
        self.files = []

    def write(self, text):
        try:
            sys.stdout.write(text)
        except Exception:
            sys.stdout.write(text.encode("ascii", "replace").decode())
        sys.stdout.flush()
        for f in self.files:
            f.write(text)
            f.flush()


class SleepBlock:
    """Keeps the computer awake while the chain runs (Windows, Mac, Linux). Best effort: if it does not work, a warning is printed."""
    def __init__(self):
        self.proc, self.ok = None, False

    def start(self):
        try:
            if os.name == "nt":
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)       # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
                self.ok = True
            elif sys.platform == "darwin" and shutil.which("caffeinate"):
                self.proc = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
                self.ok = True
            elif shutil.which("systemd-inhibit"):
                self.proc = subprocess.Popen(["systemd-inhibit", "--what=sleep:idle", "--who=run_chain", "--why=data chain", "sleep", "2000000"],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.ok = True
        except Exception:
            self.ok = False
        return self.ok

    def stop(self):
        try:
            if os.name == "nt":
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            if self.proc:
                self.proc.terminate()
        except Exception:
            pass


def package_version(name):
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:
        return None


def environment_text():
    L = [f"time:      {datetime.datetime.now().isoformat(timespec='seconds')}",
         f"system:    {platform.platform()}   cpu cores: {os.cpu_count()}",
         f"python:    {sys.version.split()[0]}   ({PY})",
         f"folder:    {ROOT}"]
    for p in ("numpy", "pandas", "lightgbm", "scikit-learn", "matplotlib", "python-dotenv"):
        L.append(f"{p + ':':<10} {package_version(p) or 'NOT INSTALLED'}")
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        b = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            L.append(f"git:       {b.stdout.strip()} @ {r.stdout.strip()}")
    except Exception:
        pass
    return "\n".join(L)


def preflight(a):
    """Things that would waste hours if they were wrong. Returns a list of problems."""
    bad = []
    if sys.version_info < (3, 9):
        bad.append(f"Python {sys.version.split()[0]} is too old (3.9 or newer).")
    for p in ("numpy", "pandas"):
        if not package_version(p):
            bad.append(f"package {p} is missing: run  uv sync")
    if not package_version("lightgbm") and not a.allow_sklearn:
        bad.append("lightgbm is missing, so the models would be trained with the scikit-learn fallback and the numbers would differ from the earlier ones. "
                   "Run  uv sync  (or add --allow-sklearn if you really want the fallback).")
    clean = sorted((ROOT / "data" / "clean").glob("*.csv.gz"))
    if not clean:
        bad.append("no files in data/clean/ (run this from the project folder, after copying the data).")
    gt = ROOT / "gtfs"
    for f in ("routes.txt", "trips.txt", "stops.txt", "stop_times.txt"):
        if not (gt / f).exists():
            bad.append(f"gtfs/{f} is missing.")
    for f in ("eta/build_arrivals.py", "eta/build_eta_table.py", "eta/train_eta_v2.py", "eta/timetable_baseline.py", "analytics/monitor_analytics.py",
              "dashboard/build_headways.py", "dashboard/build_speed_by_hour.py", "collector/otd_collector.py"):
        if not (ROOT / f).exists():
            bad.append(f"{f} is missing (is this the latest code?).")
    try:
        free = shutil.disk_usage(ROOT).free / 1e9
        if free < 3:
            bad.append(f"only {free:.1f} GB free on this disk (3 GB or more needed).")
    except Exception:
        pass
    return bad, len(clean)


def backup(tag, out):
    """Copies what the chain will overwrite. Existing copies are never replaced."""
    for src in ("models", "data/eta_table.csv.gz", "data/analytics"):
        p = ROOT / src
        if not p.exists():
            out.write(f"  {src}: not there, nothing to copy\n")
            continue
        dst = ROOT / (src.replace(".csv.gz", "") + f"_before_{tag}" + (".csv.gz" if src.endswith(".csv.gz") else ""))
        if dst.exists():
            out.write(f"  {src}: copy {dst.relative_to(ROOT)} already exists, kept as it is\n")
            continue
        if p.is_dir():
            shutil.copytree(p, dst)
        else:
            shutil.copy2(p, dst)
        out.write(f"  {src}  ->  {dst.relative_to(ROOT)}\n")
    return 0


def run_command(cmd, out, env):
    out.write("$ " + " ".join(cmd) + "\n")
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
    try:
        for line in p.stdout:
            out.write(line)
        return p.wait()
    except KeyboardInterrupt:
        p.terminate()
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()
        raise


def main():
    ap = argparse.ArgumentParser(description="Run the number generation chain once and save every output.")
    ap.add_argument("--from", dest="start", type=int, default=1, help="start at this step number (default 1)")
    ap.add_argument("--only", help="run only these steps, for example 8 or 3,4")
    ap.add_argument("--cv", action="store_true", help="also run step 10, the leave-one-day-out test (long)")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="threads for the training steps (default: all cores but one)")
    ap.add_argument("--cool", type=float, default=0.0, help="seconds to pause after every trained model (cooler computer, slower)")
    ap.add_argument("--keep-going", action="store_true", help="do not stop when a step fails")
    ap.add_argument("--force-arrivals", action="store_true", help="redo all days in step 3, not only new or changed ones (slow)")
    ap.add_argument("--allow-sklearn", action="store_true", help="go on without lightgbm (scikit-learn fallback; numbers will differ)")
    ap.add_argument("--skip-checks", action="store_true", help="skip the checks before the run")
    ap.add_argument("--no-sleep-block", action="store_true", help="do not keep the computer awake")
    ap.add_argument("--dry-run", action="store_true", help="only show the steps")
    ap.add_argument("--tag", default=datetime.date.today().strftime("%d%b").lower(), help="name part for the backup copies and the result folder (default: today, like 20dec)")
    ap.add_argument("--out", default=None, help="result folder (default data/freeze_<tag>)")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

    all_steps = steps(a)
    if a.only:
        want = {int(x) for x in a.only.split(",")}
        todo = [s for s in all_steps if s["n"] in want]
    else:
        todo = [s for s in all_steps if s["n"] >= a.start and (not s.get("optional") or a.cv)]
    outdir = Path(a.out) if a.out else ROOT / "data" / f"freeze_{a.tag}"
    if a.dry_run:
        print(f"Result folder: {outdir}\nThreads for training: {a.threads}\n")
        for s in todo:
            print(f"{s['n']:>2}  {s['title']}\n      " + (" ".join(s["cmd"]) if s["cmd"] else "copy models/, data/eta_table.csv.gz, data/analytics/ to *_before_" + a.tag))
        return 0

    outdir.mkdir(parents=True, exist_ok=True)
    out = Tee()
    allf = open(outdir / "all_output.txt", "a", encoding="utf-8")
    out.files.append(allf)
    env = os.environ.copy()
    env.update({"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1"})
    status_path = outdir / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    t_all = time.time()

    env_text = environment_text()
    out.write(f"\n{'=' * 78}\nrun_chain  {datetime.datetime.now():%Y-%m-%d %H:%M:%S}   results in {outdir}\n{'=' * 78}\n{env_text}\n")
    (outdir / "00_environment.txt").write_text(env_text + "\n", encoding="utf-8")
    if not a.skip_checks:
        problems, n_days = preflight(a)
        out.write(f"data/clean: {n_days} day files\n")
        if problems:
            out.write("\nSTOP. Things to fix first:\n" + "\n".join(f"  - {p}" for p in problems) + "\n")
            return 2
    sb = SleepBlock()
    if not a.no_sleep_block:
        out.write("Keeping the computer awake: " + ("yes" if sb.start() else "could not (keep it plugged in and turn off sleep by hand)") + "\n")
    out.write("Steps to run: " + ", ".join(str(s["n"]) for s in todo) + "   (training threads: " + str(a.threads) + ")\n")

    failed = False
    try:
        for s in todo:
            logp = outdir / f"{s['n']:02d}_{s['key']}.txt"
            lf = open(logp, "w", encoding="utf-8")
            out.files.append(lf)
            out.write(f"\n{'-' * 78}\nSTEP {s['n']}: {s['title']}      started {datetime.datetime.now():%H:%M:%S}\n{'-' * 78}\n")
            t0 = time.time()
            try:
                if s["cmd"] is None:
                    code = backup(a.tag, out)
                else:
                    code = run_command(s["cmd"], out, env)
            except KeyboardInterrupt:
                out.write("\nStopped by you (Ctrl+C). Carry on later with:  --from " + str(s["n"]) + "\n")
                out.files.remove(lf)
                lf.close()
                status[s["key"]] = dict(n=s["n"], status="stopped", seconds=round(time.time() - t0))
                failed = True
                break
            except Exception as e:
                out.write(f"\nERROR while running the step: {e!r}\n")
                code = 1
            secs = time.time() - t0
            ok = code == 0
            out.write(f"\nSTEP {s['n']} {'finished' if ok else 'FAILED (exit code ' + str(code) + ')'} after {hms(secs)}\n")
            out.files.remove(lf)
            lf.close()
            status[s["key"]] = dict(n=s["n"], status="ok" if ok else "failed", exit_code=code, seconds=round(secs), finished=datetime.datetime.now().isoformat(timespec="seconds"))
            status_path.write_text(json.dumps(status, indent=1), encoding="utf-8")
            if not ok:
                failed = True
                if not a.keep_going:
                    out.write(f"The chain stops here. Fix the problem and carry on with:  --from {s['n']}\n")
                    break
    finally:
        sb.stop()

    # summary and the small zip to send
    lines = [f"run_chain summary   {datetime.datetime.now():%Y-%m-%d %H:%M}   folder {outdir.name}   total {hms(time.time() - t_all)} in this run", ""]
    for s in all_steps:
        r = status.get(s["key"])
        lines.append(f"{s['n']:>2}  {s['title']:<58} " + (f"{r['status'].upper():<8} {hms(r['seconds'])}" if r else "not run"))
    summary = "\n".join(lines)
    out.write("\n" + "=" * 78 + "\n" + summary + "\n")
    (outdir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    allf.close()
    zp = outdir / "outputs.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(outdir.glob("*.txt")) + [status_path]:
            if f.exists():
                z.write(f, f.name)
    print(f"\nSend me this file:  {zp}   ({zp.stat().st_size / 1e6:.1f} MB)\nOr the text files in: {outdir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
