"""The systems compared in the project.

A: one-shot LLM            (1 execution)          [kept for reference]
B: single agent + loop     (up to `steps` executions, same playbook/history info as C's PM provides)
C: PM + DS (+ PM review)   (up to `steps` executions)

B and C get the same number of code executions, the same improvement playbook, and the same VAL_SCORE history,
and neither may stop before MIN_ATTEMPTS. For both, the FINAL submission is the attempt with the best
agent-visible VAL_SCORE (hidden test labels are never used for selection).
"""
import re
import shutil
from pathlib import Path

import llm
from harness import METRICS, check_format, data_summary, run_code
from prompts import (A_SYSTEM, B_SYSTEM, DS_SYSTEM, MIN_ATTEMPTS, PM_REVIEW_SYSTEM, PM_SPEC_SYSTEM)

CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.S)
VAL_RE = re.compile(r"VAL_SCORE:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def extract_code(text: str):
    m = CODE_RE.findall(text)
    return m[-1] if m else None


def _task_prompt(description: str, summary: str) -> str:
    return f"# Competition description\n{description}\n\n# Data summary\n{summary}"


def _new_state():
    return {"best": None, "history": []}


def _execute(reply: str, workdir: Path, cfg: dict, state: dict):
    """Run the DS script; keep a copy of the best-VAL_SCORE valid attempt (submission + script)."""
    code = extract_code(reply)
    if code is None:
        state["history"].append(None)
        return False, "No ```python block found in your reply.", False, "No code to check."
    ok, out = run_code(code, workdir)
    fmt_ok, fmt_msg = check_format(workdir, cfg)
    m = VAL_RE.findall(out)
    v = float(m[-1]) if (m and ok and fmt_ok) else None
    state["history"].append(v)
    if ok and fmt_ok:
        higher = METRICS[cfg["metric"]][1]
        better = v is not None and (state["best"] is None or (v > state["best"] if higher else v < state["best"]))
        if better or not (workdir / "best_submission.csv").exists():
            shutil.copy(workdir / "submission.csv", workdir / "best_submission.csv")
            shutil.copy(workdir / "solution.py", workdir / "best_solution.py")
            if v is not None:
                state["best"] = v
    return ok, out, fmt_ok, fmt_msg


def finalize(workdir: Path, cfg: dict):
    """Final submission = best valid attempt by VAL_SCORE (falls back to whatever is there)."""
    best = workdir / "best_submission.csv"
    if best.exists():
        shutil.copy(best, workdir / "submission.csv")


def _history_text(state, cfg, k, steps):
    higher = METRICS[cfg["metric"]][1]
    hs = ", ".join("fail" if v is None else f"{v:.4f}" for v in state["history"])
    best = "none" if state["best"] is None else f"{state['best']:.4f}"
    return (f"Attempt {k} of {steps}. Metric: {cfg['metric']} ({'higher' if higher else 'lower'} is better). "
            f"VAL_SCORE history by attempt: [{hs}]. Best so far: {best}.")


def system_a(description, workdir, cfg, steps=1):
    state = _new_state()
    summary = data_summary(workdir, cfg)
    reply = llm.chat(A_SYSTEM, [{"role": "user", "content": _task_prompt(description, summary)}])
    ok, out, fmt_ok, fmt_msg = _execute(reply, workdir, cfg, state)
    return {"rounds": 1, "log": [{"run_ok": ok, "output": out, "format": fmt_msg}]}


def system_b(description, workdir, cfg, steps=6):
    state = _new_state()
    summary = data_summary(workdir, cfg)
    sysmsg = B_SYSTEM.replace("{N}", str(steps))
    msgs = [{"role": "user", "content": _task_prompt(description, summary) + "\n\nWrite attempt 1 (a solid baseline)."}]
    log = []
    for i in range(steps):
        reply = llm.chat(sysmsg, msgs)
        ok, out, fmt_ok, fmt_msg = _execute(reply, workdir, cfg, state)
        log.append({"run_ok": ok, "output": out, "format": fmt_msg, "val_score": state["history"][-1]})
        if (i + 1) >= MIN_ATTEMPTS and fmt_ok and ok and re.search(r"\bDONE\b", reply.split("```")[-1]):
            break
        msgs += [{"role": "assistant", "content": reply},
                 {"role": "user", "content": f"Run output:\n{out}\n\nFormat check: {fmt_msg}\n"
                                              f"{_history_text(state, cfg, i + 2, steps)}\n"
                                              "Reply with the COMPLETE improved script in one ```python block."}]
    return {"rounds": len(log), "log": log}


def system_c(description, workdir, cfg, steps=6):
    state = _new_state()
    summary = data_summary(workdir, cfg)
    task = _task_prompt(description, summary)
    spec = llm.chat(PM_SPEC_SYSTEM, [{"role": "user", "content": task}], max_tokens=2000)
    ds_msgs = [{"role": "user", "content": f"{task}\n\n# PM spec and roadmap\n{spec}\n\nWrite attempt 1 (a solid baseline per the spec)."}]
    log = [{"pm_spec": spec}]
    approved = False
    for i in range(steps):
        k = i + 1
        reply = llm.chat(DS_SYSTEM, ds_msgs)
        ok, out, fmt_ok, fmt_msg = _execute(reply, workdir, cfg, state)
        rule = (f"\nRULE: approval is NOT allowed at attempt {k} (minimum {MIN_ATTEMPTS}); reply DECISION: REVISE.\n"
                if k < MIN_ATTEMPTS else "")
        review = llm.chat(PM_REVIEW_SYSTEM, [{"role": "user", "content": (
            f"# Your spec/roadmap\n{spec}\n\n# {_history_text(state, cfg, k, steps)}{rule}\n"
            f"# DS code\n{extract_code(reply)}\n\n# Run output\n{out}\n\n# Format check\n{fmt_msg}")}], max_tokens=900)
        approved = review.strip().upper().startswith("DECISION: APPROVE") and k >= MIN_ATTEMPTS
        log.append({"run_ok": ok, "output": out, "format": fmt_msg, "val_score": state["history"][-1],
                    "pm_review": review})
        if approved and ok and fmt_ok:
            break
        ds_msgs += [{"role": "assistant", "content": reply},
                    {"role": "user", "content": f"Run output:\n{out}\n\nFormat check: {fmt_msg}\n"
                                                 f"{_history_text(state, cfg, k + 1, steps)}\n\n"
                                                 f"PM feedback:\n{review}\n\nRevise accordingly. "
                                                 "Reply with the COMPLETE script in one ```python block."}]
    return {"rounds": len([l for l in log if "run_ok" in l]), "approved": approved, "log": log}


SYSTEMS = {"A": system_a, "B": system_b, "C": system_c}
