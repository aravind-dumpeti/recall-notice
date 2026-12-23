# Benchmark

**Question:** after a real document edit, which past answers should be taken back?

## Data

Yearly snapshots of a public government handbook, 2019 to June 2026, taken from its git history by `scripts/build_corpus.py`. Each case is a question, the sentence that answered it before an edit, and a label.

| Split | Edits from | Cases | Need a recall |
|---|---|---:|---:|
| dev | 2020 to 2022 | 56 | 25 |
| test | 2023 to June 2026 | 141 | 63 |

An old answer **needs a recall** when someone who acted on it would now be misinformed, would miss a new condition, or could no longer find any support for it. It does not when the edit is a typo, new formatting, a move to another page, a renamed team, or a change nearby.

`build_cases.py` holds every label. It fails if an old quote is missing from the old text, or if the expected new text is missing from (or still present in) the new text. The labels were written by an AI assistant before the engine existed and have not been reviewed by a second person. `FROZEN.sha256` pins the file.

## Training

`train.py` uses dev data only: the 56 real cases, 71 real pairs where a year of edits did not touch the answer, and controlled edits (typos, moves, changed numbers, deletions, new rules) applied to dev-period text. Two models are fitted. `changed_text` uses the threshold with the best cross-validated F1. `new_rule` uses the threshold that keeps false alarms on untouched answers under 5%. At that setting it finds about 37% of new rules buried in a year of real edits.

## Two test runs

The test set was scored twice before the design was final. Both are reported, because the second is not fully blind.

| | F1 | Precision | Recall |
|---|---:|---:|---:|
| Run 1: one judge for everything ([details](history/test_run_1.json)) | 0.74 | 0.67 | 0.82 |
| Run 1: same, without reverse retrieval | 0.84 | 0.80 | 0.89 |
| Run 2: two judges (final) | 0.85 | 0.83 | 0.87 |

Run 1 exposed two problems: exported thresholds were rounded, so about 1% of scores differed from scikit-learn, and reverse retrieval raised too many alarms on real edits. The fixes were designed and chosen on dev data. Later code changes left every component-level decision identical. No fix was made for individual test misses.

## Reproduce

```bash
python benchmark/build_cases.py          # check labels against the text
python benchmark/features.py dev         # about 3 min
python benchmark/synthetic.py            # about 7 min
python benchmark/train.py                # writes recall_notice/judge.json
python benchmark/evaluate.py             # about 6 min, writes results.json and test_decisions.jsonl
```

`test_decisions.jsonl` lists every test case with each method's decision, so each hit and miss can be inspected.
