"""Step 5: train and evaluate every run in configs/experiments.json (the midterm's future directions).

    python -m blockgen.experiments --list
    python -m blockgen.experiments --jobs 3                    # all runs, 3 at a time on the one GPU
    python -m blockgen.experiments --only baseline,vampprior

Each run is ``train`` then ``evaluate --skip-done`` in its own subprocess, logging to logs/<name>.train.log and
logs/<name>.eval.log. Both steps resume, so rerunning this command continues where it stopped. A failing run does
not stop the others; statuses go to runs/experiments_status.json (read by ``blockgen.report``).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import ROOT, resolve

_LOCK = threading.Lock()


def _save(status, status_path):
    with _LOCK:
        status_path.write_text(json.dumps(status, indent=1))


def load_experiments(path="configs/experiments.json") -> dict:
    raw = json.loads(resolve(path).read_text())
    return {name: {k: v for k, v in o.items() if not k.startswith("_")}
            for name, o in raw.items() if not name.startswith("_")}


def describe(path="configs/experiments.json") -> dict:
    raw = json.loads(resolve(path).read_text())
    return {name: o.get("_why", "") for name, o in raw.items() if not name.startswith("_")}


def overrides_for(name: str, opts: dict) -> list[str]:
    args = ["--set", f"name={name}"]
    for k, v in opts.items():
        args += ["--set", f"{k}={json.dumps(v)}"]
    return args


def run_one(name, opts, base_config, eval_args, status, status_path, extra=()):
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    common = ["--config", base_config] + overrides_for(name, opts) + list(extra)
    steps = [("train", [sys.executable, "-u", "-m", "blockgen.train"] + common),
             ("eval", [sys.executable, "-u", "-m", "blockgen.evaluate", "--skip-done"] + common + eval_args)]
    for step, cmd in steps:
        status[name] = {"state": f"running {step}", "since": time.strftime("%F %T")}
        _save(status, status_path)
        t0 = time.time()
        with open(logs / f"{name}.{step}.log", "a") as log:
            log.write(f"\n=== {' '.join(cmd)} ({time.strftime('%F %T')}) ===\n")
            log.flush()
            code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        minutes = round((time.time() - t0) / 60, 1)
        print(f"[{name}] {step} finished with exit code {code} after {minutes} min", flush=True)
        if code != 0:
            status[name] = {"state": f"FAILED in {step} (exit {code})", "log": f"logs/{name}.{step}.log"}
            _save(status, status_path)
            return False
        status.setdefault(name, {})[f"{step}_minutes"] = minutes
    status[name] = {**status.get(name, {}), "state": "done", "finished": time.strftime("%F %T")}
    _save(status, status_path)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", default="configs/experiments.json")
    ap.add_argument("--base-config", default="configs/baseline.json")
    ap.add_argument("--only", default="", help="comma-separated run names (default: all)")
    ap.add_argument("--jobs", type=int, default=1, help="runs trained at the same time on the GPU")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--eval-args", default="", help="extra arguments for evaluate, e.g. '--fid-n 2000'")
    ap.add_argument("--allow-cpu", action="store_true", help="smoke tests only")
    args = ap.parse_args()

    exps = load_experiments(args.experiments)
    why = describe(args.experiments)
    if args.only:
        names = [n.strip() for n in args.only.split(",") if n.strip()]
        unknown = set(names) - set(exps)
        if unknown:
            raise SystemExit(f"unknown experiments {sorted(unknown)}; see --list")
        exps = {n: exps[n] for n in names}
    if args.list:
        for n, o in exps.items():
            print(f"{n:24s} {json.dumps(o):60s} {why.get(n, '')}")
        return 0

    status_path = ROOT / "runs" / "experiments_status.json"
    status_path.parent.mkdir(exist_ok=True)
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    print(f"{len(exps)} runs, {args.jobs} at a time: {', '.join(exps)}", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(lambda item: run_one(item[0], item[1], args.base_config, args.eval_args.split(),
                                                     status, status_path,
                                                     ["--allow-cpu"] if args.allow_cpu else []), exps.items()))
    failed = [n for n, ok in zip(exps, results) if not ok]
    print("all runs done" if not failed else f"FAILED: {', '.join(failed)} (see logs/<name>.*.log)")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
