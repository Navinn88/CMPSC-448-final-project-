"""Create a file you can upload to Kaggle from one of your finished runs.

The agent's script trains on train.csv and predicts test.csv. Here we re-run that exact script
with KAGGLE's real files (full train.csv, real test.csv, real sample_submission.csv).

Usage (from the ma_kaggle folder):
    python make_kaggle_submission.py --task comp1 --system C --run 0
    python make_kaggle_submission.py --task comp1 --best              # best run across all systems
    python make_kaggle_submission.py --task comp1 --system B --best   # best run of system B
Output: submissions/<task>_<system>_run<k>.csv   -> upload this on the Kaggle competition page.
"""
import argparse
import re
import shutil
from pathlib import Path

import pandas as pd

from harness import METRICS, check_format, load_cfg, run_code

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--system", choices=["A", "B", "C"])
    ap.add_argument("--run", type=int)
    ap.add_argument("--best", action="store_true")
    a = ap.parse_args()

    task_dir = ROOT / "tasks" / a.task
    cfg = load_cfg(task_dir)
    df = pd.read_json(ROOT / "results" / "results.jsonl", lines=True)
    df = df[(df.task == a.task) & (df.valid == True)]
    if a.system:
        df = df[df.system == a.system]
    if df.empty:
        raise SystemExit("No valid runs found for that selection.")
    if a.best:
        higher = METRICS[cfg["metric"]][1]
        row = df.sort_values("score", ascending=not higher).iloc[0]
        system, run = row.system, int(row.run)
    else:
        if a.system is None or a.run is None:
            raise SystemExit("Give --system and --run, or use --best.")
        system, run = a.system, a.run
    print(f"Using {a.task} system {system} run {run}")

    src = ROOT / "runs" / a.task / f"{system}_{run}"
    script = next((p for p in (src / "best_solution.py", src / "last_valid_solution.py", src / "solution.py")
                   if p.exists()), None)  # best-by-VAL_SCORE script first
    if script is None:
        raise SystemExit(f"No solution script found in {src}")
    code = script.read_text()

    # Agents sometimes hard-code the experiment's test-set size (e.g. assert len(sub) == 1739).
    # Swap that number for Kaggle's real test size so the script can run on Kaggle's files.
    agent_n = len(pd.read_csv(src / "test.csv")) if (src / "test.csv").exists() else None
    kaggle_n = len(pd.read_csv(task_dir / "test.csv"))
    if agent_n and agent_n != kaggle_n:
        code, k = re.subn(rf"(?<![\d.]){agent_n}(?![\d.])", str(kaggle_n), code)
        if k:
            print(f"Patched {k} hard-coded row count(s) in the script: {agent_n} -> {kaggle_n}")

    work = ROOT / "submissions" / "_work" / f"{a.task}_{system}_run{run}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for f in ("train.csv", "test.csv", "sample_submission.csv"):  # Kaggle's ORIGINAL files
        shutil.copy(task_dir / f, work / f)

    ok, out = run_code(code, work, timeout=900)
    print(out[-1500:])
    fmt_ok, msg = check_format(work, cfg)
    print("Format check:", msg)
    if not (ok and fmt_ok):
        raise SystemExit("Script failed on Kaggle's data or produced a bad file. See output above.")
    dest = ROOT / "submissions" / f"{a.task}_{system}_run{run}.csv"
    shutil.copy(work / "submission.csv", dest)
    print(f"\nDONE. Upload this file to Kaggle: {dest}")


if __name__ == "__main__":
    main()
