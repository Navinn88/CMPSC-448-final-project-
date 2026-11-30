"""Usage:
    python run_experiment.py --tasks titanic spaceship --systems A B C --runs 3 --steps 5

Writes results/results.jsonl (one line per run, full traces in results/traces/) and prints a summary table.
Same seed => same train/hidden split for all systems, so comparisons are paired.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

import llm
from harness import METRICS, load_description, prepare_workdir, score
from systems import SYSTEMS, finalize

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--systems", nargs="+", default=["B", "C"])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6, help="max code executions for B and C")
    args = ap.parse_args()

    (ROOT / "results" / "traces").mkdir(parents=True, exist_ok=True)
    out_f = ROOT / "results" / "results.jsonl"

    for task in args.tasks:
        task_dir = ROOT / "tasks" / task
        description = load_description(task_dir)
        for run in range(args.runs):
            for sysname in args.systems:
                run_dir = ROOT / "runs" / task / f"{sysname}_{run}"
                cfg, hidden = prepare_workdir(task_dir, run_dir, seed=run)
                llm.reset_usage()
                t0 = time.time()
                try:
                    trace = SYSTEMS[sysname](description, run_dir, cfg, steps=args.steps)
                except Exception as e:  # keep the sweep going
                    trace = {"error": repr(e), "rounds": 0}
                secs = time.time() - t0
                finalize(run_dir, cfg)
                sc, msg = score(run_dir, cfg, hidden)
                rec = {"task": task, "system": sysname, "run": run, "metric": cfg["metric"],
                       "valid": sc is not None, "score": sc, "format_msg": msg,
                       "rounds": trace.get("rounds"), "seconds": round(secs, 1),
                       "tokens_in": llm.USAGE["in"], "tokens_out": llm.USAGE["out"],
                       "llm_calls": llm.USAGE["calls"], "approved": trace.get("approved")}
                with open(out_f, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                (ROOT / "results" / "traces" / f"{task}_{sysname}_{run}.json").write_text(
                    json.dumps(trace, indent=2))
                print(f"{task} {sysname} run{run}: valid={rec['valid']} score={sc} "
                      f"rounds={rec['rounds']} tok={rec['tokens_in'] + rec['tokens_out']}")
    summarize()


def summarize():
    df = pd.read_json(ROOT / "results" / "results.jsonl", lines=True)
    g = df.groupby(["task", "system"]).agg(
        valid_rate=("valid", "mean"), score_mean=("score", "mean"), score_std=("score", "std"),
        rounds=("rounds", "mean"), tokens=("tokens_in", "mean"), calls=("llm_calls", "mean"),
        seconds=("seconds", "mean")).round(4)
    print("\n", g.to_string())
    g.to_csv(ROOT / "results" / "summary.csv")


if __name__ == "__main__":
    main()
