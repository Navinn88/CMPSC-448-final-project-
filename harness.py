"""Task preparation, sandboxed execution, and hidden-label scoring.

A task folder looks like:
    tasks/<name>/train.csv            (full labeled data from Kaggle)
    tasks/<name>/description.md       (competition overview/evaluation text you paste in)
    tasks/<name>/task.json            {"target": "...", "id_col": "...", "metric": "auc"}

The harness splits train.csv into an 80% 'train' the agents see and a 20%
'test' whose labels stay hidden. Agents never see the hidden labels, so the
score is an honest held-out score for all three systems.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, roc_auc_score

# metric -> (function(y_true, y_pred), higher_is_better)
METRICS = {
    "accuracy": (accuracy_score, True),
    "auc": (roc_auc_score, True),
    "f1_macro": (lambda y, p: f1_score(y, p, average="macro"), True),
    "rmse": (lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2))), False),
    "rmsle": (lambda y, p: float(np.sqrt(np.mean((np.log1p(np.asarray(y)) - np.log1p(np.clip(p, 0, None))) ** 2))), False),
    "mae": (mean_absolute_error, False),
}


def load_cfg(task_dir: Path) -> dict:
    """task.json only needs {"metric": "..."}; id/target are inferred from Kaggle's sample_submission.csv
    (first column = id, second = target) unless given explicitly."""
    p = task_dir / "task.json"
    cfg = json.loads(p.read_text()) if p.exists() else {}
    cols = list(pd.read_csv(task_dir / "sample_submission.csv", nrows=1).columns)
    cfg.setdefault("id_col", cols[0])
    cfg.setdefault("target", cols[1])
    if "metric" not in cfg:
        raise SystemExit(f"{task_dir}/task.json must contain a 'metric' (one of {list(METRICS)})")
    return cfg


def load_description(task_dir: Path) -> str:
    """description.md if present, else text extracted from the competition PDF in the folder."""
    md = task_dir / "description.md"
    if md.exists():
        return md.read_text()
    pdfs = sorted(task_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No description.md or *.pdf in {task_dir}")
    from pypdf import PdfReader  # pip install pypdf
    text = "\n".join(pg.extract_text() or "" for pg in PdfReader(pdfs[0]).pages)
    if len(text.strip()) < 200:
        raise SystemExit(f"{pdfs[0].name} has little extractable text (scanned?). Paste it into description.md.")
    return text[:30000]


def prepare_workdir(task_dir: Path, run_dir: Path, seed: int):
    """Create run_dir with train.csv / test.csv / sample_submission.csv. Return (cfg, hidden_labels)."""
    cfg = load_cfg(task_dir)
    full = pd.read_csv(task_dir / "train.csv")
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(full))
    cut = int(0.8 * len(full))
    train, test = full.iloc[idx[:cut]], full.iloc[idx[cut:]]

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    train.to_csv(run_dir / "train.csv", index=False)
    test.drop(columns=[cfg["target"]]).to_csv(run_dir / "test.csv", index=False)

    id_col, target = cfg["id_col"], cfg["target"]
    sample = test[[id_col]].copy()
    # dummy predictions: shows the expected format only (works for both label and probability metrics)
    sample[target] = train[target].iloc[0]
    sample.to_csv(run_dir / "sample_submission.csv", index=False)
    return cfg, test[[id_col, target]].reset_index(drop=True)


def run_code(code: str, workdir: Path, timeout: int = 300):
    """Run a Python script in workdir. Returns (ok, truncated_output)."""
    (workdir / "solution.py").write_text(code)
    sub = workdir / "submission.csv"
    if sub.exists():
        sub.unlink()  # a failed run must not reuse a stale submission
    try:
        p = subprocess.run([sys.executable, "solution.py"], cwd=workdir,
                           capture_output=True, text=True, timeout=timeout)
        out = (p.stdout + "\n" + p.stderr).strip()
        ok = p.returncode == 0
    except subprocess.TimeoutExpired:
        out, ok = f"TIMEOUT after {timeout}s", False
    if len(out) > 3000:
        out = out[:1000] + "\n...[truncated]...\n" + out[-2000:]
    return ok, out


def check_format(workdir: Path, cfg: dict):
    """Agent-visible check: is submission.csv present and shaped like sample_submission.csv?"""
    sub_p, samp_p = workdir / "submission.csv", workdir / "sample_submission.csv"
    if not sub_p.exists():
        return False, "submission.csv was not created."
    sub, samp = pd.read_csv(sub_p), pd.read_csv(samp_p)
    if list(sub.columns) != list(samp.columns):
        return False, f"Columns {list(sub.columns)} != expected {list(samp.columns)}."
    if len(sub) != len(samp):
        return False, f"{len(sub)} rows, expected {len(samp)}."
    if not sub[cfg["id_col"]].equals(samp[cfg["id_col"]]):
        return False, "ID column does not match test.csv order/values."
    if sub[cfg["target"]].isna().any():
        return False, "Predictions contain NaN."
    return True, "Submission format OK."


def score(workdir: Path, cfg: dict, hidden: pd.DataFrame):
    """Harness-only: score submission against hidden labels. Never shown to agents."""
    ok, msg = check_format(workdir, cfg)
    if not ok:
        return None, msg
    sub = pd.read_csv(workdir / "submission.csv")
    fn, _ = METRICS[cfg["metric"]]
    return float(fn(hidden[cfg["target"]].values, sub[cfg["target"]].values)), msg


def data_summary(workdir: Path, cfg: dict) -> str:
    """Compact schema summary given to the agents."""
    df = pd.read_csv(workdir / "train.csv")
    test = pd.read_csv(workdir / "test.csv")
    lines = [f"train.csv: {df.shape[0]} rows x {df.shape[1]} cols; test.csv: {test.shape[0]} rows (no target)",
             f"target column: {cfg['target']}   id column: {cfg['id_col']}   metric: {cfg['metric']}",
             "columns (dtype, n_missing, n_unique):"]
    for c in df.columns:
        lines.append(f"  {c}: {df[c].dtype}, {int(df[c].isna().sum())}, {df[c].nunique()}")
    lines.append("first 3 rows:\n" + df.head(3).to_string())
    t = df[cfg["target"]]
    lines.append("target distribution:\n" + (t.value_counts(normalize=True).head(10).to_string()
                                             if t.nunique() <= 20 else t.describe().to_string()))
    return "\n".join(lines)
