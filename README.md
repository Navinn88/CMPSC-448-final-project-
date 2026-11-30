# Multi-agent Kaggle team: PM + Data Scientist

Systems compared (same model, same data split per seed):
- A: one-shot LLM (1 execution)
- B: single agent with execution loop (<= N executions)
- C: PM writes spec, DS codes, PM reviews each attempt (<= N executions)  <- your design

## Setup
    pip install anthropic pandas scikit-learn numpy
    export ANTHROPIC_API_KEY=...     # optional: export MODEL=...
To use another provider, edit only llm.py::chat().

## Add a competition
Make a folder tasks/<name>/ and put in the 4 files you downloaded from Kaggle:
    train.csv, test.csv, sample_submission.csv, and the competition PDF (any file name, e.g. "COMP 3.pdf")
Then add tasks/<name>/task.json containing just the metric:
    {"metric": "accuracy"}      # accuracy | auc | f1_macro | rmse | rmsle | mae
The id column and target are inferred from sample_submission.csv (1st and 2nd columns).
The PDF text is extracted automatically (or put the text in description.md instead).
Kaggle's own test.csv/sample_submission.csv are NOT used for scoring (no labels). The harness
makes an 80/20 split of train.csv; the 20% labels stay hidden from the agents.

## Run
    python run_experiment.py --tasks <name1> <name2> <name3> --runs 3 --steps 5
Outputs: results/results.jsonl, results/summary.csv, results/traces/*.json (full PM<->DS transcripts).

## Ideas for ablations (report material)
- C without PM review (spec only) / C without spec (review only)
- steps = 1,3,5,8 curve
- Different PM vs DS model (cheap PM, strong DS)
