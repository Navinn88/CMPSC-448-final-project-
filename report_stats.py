"""Extra statistics from finished runs (no re-running of agents needed).

Classification (metric accuracy / f1_macro / auc-with-labels): accuracy, precision, recall, F1
(macro, weighted, and for the positive class = the largest label), confusion matrices.
Regression (rmse / rmsle / mae): RMSE, MAE, R^2 on the raw target.

Usage:  python report_stats.py
Writes: results/extra_stats.csv, results/confusion_<task>_<system>.csv (+ .png if matplotlib is installed)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score)

from harness import load_cfg

ROOT = Path(__file__).parent


def hidden_labels(task_dir, cfg, seed):
    """Same 80/20 split as harness.prepare_workdir (same seed => same hidden rows)."""
    full = pd.read_csv(task_dir / "train.csv")
    idx = np.random.RandomState(seed).permutation(len(full))
    return full.iloc[idx[int(0.8 * len(full)):]][[cfg["id_col"], cfg["target"]]]


def main():
    res = pd.read_json(ROOT / "results" / "results.jsonl", lines=True)
    res = res[res.valid == True]
    rows, cms = [], {}
    for _, r in res.iterrows():
        task_dir = ROOT / "tasks" / r.task
        cfg = load_cfg(task_dir)
        sub_p = ROOT / "runs" / r.task / f"{r.system}_{r.run}" / "submission.csv"
        if not sub_p.exists():
            continue
        h = hidden_labels(task_dir, cfg, int(r.run))
        m = h.merge(pd.read_csv(sub_p), on=cfg["id_col"], suffixes=("_true", "_pred"))
        t, p = m[cfg["target"] + "_true"], m[cfg["target"] + "_pred"]
        rec = {"task": r.task, "system": r.system, "run": r.run}
        if cfg["metric"] in ("accuracy", "f1_macro"):
            yt, yp = t.astype(str), p.astype(str)
            labels = sorted(set(yt) | set(yp))
            pos = sorted(set(yt))[-1]  # positive class = largest label (True / 1)
            rec.update(accuracy=(yt == yp).mean(),
                       precision_macro=precision_score(yt, yp, average="macro", zero_division=0),
                       recall_macro=recall_score(yt, yp, average="macro", zero_division=0),
                       f1_macro=f1_score(yt, yp, average="macro", zero_division=0),
                       f1_weighted=f1_score(yt, yp, average="weighted", zero_division=0))
            if len(labels) == 2:
                rec.update(precision_pos=precision_score(yt, yp, pos_label=pos, zero_division=0),
                           recall_pos=recall_score(yt, yp, pos_label=pos, zero_division=0),
                           f1_pos=f1_score(yt, yp, pos_label=pos, zero_division=0))
            cm = pd.DataFrame(confusion_matrix(yt, yp, labels=labels), index=labels, columns=labels)
            key = (r.task, r.system)
            cms[key] = cms[key].add(cm, fill_value=0) if key in cms else cm
        else:
            rec.update(rmse=float(np.sqrt(np.mean((t - p) ** 2))), mae=mean_absolute_error(t, p),
                       r2=r2_score(t, p))
        rows.append(rec)

    df = pd.DataFrame(rows)
    out = df.drop(columns="run").groupby(["task", "system"]).agg(["mean", "std"]).round(4)
    out.to_csv(ROOT / "results" / "extra_stats.csv")
    pd.set_option("display.width", 250)
    print(out.to_string())
    for (task, system), cm in cms.items():
        cm = cm.astype(int)
        cm.to_csv(ROOT / "results" / f"confusion_{task}_{system}.csv")
        print(f"\nConfusion matrix (summed over runs) {task} system {system}  [rows=true, cols=predicted]")
        print(cm.to_string())
    try:  # optional heatmaps: one figure per task, one panel per system
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for task in sorted({k[0] for k in cms}):
            keys = sorted(k for k in cms if k[0] == task)
            fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.6), squeeze=False)
            for ax, k in zip(axes[0], keys):
                cm = cms[k].astype(int)
                ax.imshow(cm.values, cmap="Blues")
                ax.set_xticks(range(len(cm))); ax.set_xticklabels(cm.columns)
                ax.set_yticks(range(len(cm))); ax.set_yticklabels(cm.index)
                for i in range(len(cm)):
                    for j in range(len(cm)):
                        ax.text(j, i, cm.values[i, j], ha="center", va="center")
                ax.set_title(f"System {k[1]}"); ax.set_xlabel("predicted"); ax.set_ylabel("true")
            fig.suptitle(f"{task}: confusion matrices (summed over runs)")
            fig.tight_layout(); fig.savefig(ROOT / "results" / f"confusion_{task}.png", dpi=150)
    except ImportError:
        print("\n(install matplotlib for heatmap PNGs: pip install matplotlib)")
    process_stats()


def process_stats():
    """How the agents behaved: rounds, calls, response length, PM approvals. Uses results.jsonl + traces."""
    import json
    res = pd.read_json(ROOT / "results" / "results.jsonl", lines=True)
    rows = []
    for _, r in res.iterrows():
        rec = {"task": r.task, "system": r.system,
               "rounds": r.rounds,  # code executions: A=1, B=single-agent rounds, C=DS rounds (= PM reviews)
               "llm_calls": r.llm_calls, "tokens_in": r.tokens_in, "tokens_out": r.tokens_out,
               "avg_out_tokens_per_call": r.tokens_out / r.llm_calls if r.llm_calls else np.nan,
               "seconds": r.seconds}
        tp = ROOT / "results" / "traces" / f"{r.task}_{r.system}_{r.run}.json"
        if r.system == "C" and tp.exists():
            log = json.loads(tp.read_text()).get("log", [])
            reviews = [l["pm_review"] for l in log if "pm_review" in l]
            spec = next((l["pm_spec"] for l in log if "pm_spec" in l), "")
            rec.update(ds_rounds=len(reviews), pm_reviews=len(reviews),
                       pm_revise_count=sum(not x.strip().upper().startswith("DECISION: APPROVE") for x in reviews),
                       approved=float(bool(reviews) and reviews[-1].strip().upper().startswith("DECISION: APPROVE")),
                       pm_spec_words=len(spec.split()),
                       pm_review_words=np.mean([len(x.split()) for x in reviews]) if reviews else np.nan)
        rows.append(rec)
    out = pd.DataFrame(rows).drop(columns=[], errors="ignore").groupby(["task", "system"]).mean(numeric_only=True).round(2)
    out.to_csv(ROOT / "results" / "process_stats.csv")
    print("\n=== Process stats (mean over runs) ===")
    print(out.to_string())


if __name__ == "__main__":
    main()
