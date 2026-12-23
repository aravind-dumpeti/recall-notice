"""Fit the judge on DEV data only and write recall_notice/judge.json.

Data    56 real edits from 2020-2022 plus controlled synthetic edits of the same period.
Model   two small gradient-boosted tree ensembles with monotonic constraints (more change, higher score):
          changed_text  the relied-on text is gone or edited: does it matter?   threshold = best F1 on real edits
          new_rule      the relied-on text is intact: does something new matter? threshold = false-alarm budget
Checks  8-fold cross-validation grouped by question.
The test split (2023-2026) is never read here.
"""

import json

import numpy as np
from common import ROOT
from sklearn.ensemble import HistGradientBoostingClassifier

from recall_notice.recall import FEATURES

WATCH = tuple(f for f in FEATURES if not f.startswith("new_") and f != "reask_new" and f != "gone")
NEW = ("new_relevance", "new_margin", "new_coverage", "new_topic", "new_rule", "reask_new")
FALSE_ALARM_BUDGET = 0.05  # share of untouched answers the new-rule judge may flag per release


def make(names):
    return HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=80,
        learning_rate=0.08,
        min_samples_leaf=8,
        l2_regularization=1.0,
        random_state=0,
        monotonic_cst=[-1 if f == "number_kept" else 1 for f in names],
    )


def f1(y, z):
    return 2 * int((y & z).sum()) / max(int(y.sum() + z.sum()), 1)


def load():
    real = json.loads((ROOT / "benchmark" / "features_dev.json").read_text())
    syn = json.loads((ROOT / "benchmark" / "features_synthetic.json").read_text())
    assert all(r["split"] == "dev" for r in real)
    return [
        {
            "x": r["features"],
            "y": bool(r["needs_recall"]),
            "g": r.get("group", r["id"] if "id" in r else ""),
            "kind": r["kind"] if "group" in r else "real",
            "q": r.get("question", ""),
        }
        for r in real + syn
    ]


def export(m, names, threshold):
    trees = [
        [
            [float(n["value"])]
            if n["is_leaf"]
            else [names[n["feature_idx"]], float(n["num_threshold"]), int(n["left"]), int(n["right"])]
            for n in p.nodes
        ]
        for (p,) in m._predictors
    ]
    return {"threshold": threshold, "bias": float(np.ravel(m._baseline_prediction)[0]), "trees": trees}


def cross_validate(rows, names):
    X = np.array([[r["x"][f] for f in names] for r in rows])
    y, g = np.array([r["y"] for r in rows]), np.array([r["g"] for r in rows])
    ids, p = sorted(set(g)), np.zeros(len(y))
    for k in range(8):
        hold = np.isin(g, ids[k::8])
        p[hold] = make(names).fit(X[~hold], y[~hold]).predict_proba(X[hold])[:, 1]
    return make(names).fit(X, y), X, y, p


def main():
    rows = load()
    changed = [r for r in rows if r["x"]["gone"]]
    intact = [r for r in rows if not r["x"]["gone"]]

    m1, X1, y1, p1 = cross_validate(changed, WATCH)
    real = np.array([r["kind"] == "real" for r in changed])
    ts = np.round(np.arange(0.3, 0.71, 0.05), 2)
    t1 = float(ts[int(np.argmax([f1(y1[real], p1[real] >= t) for t in ts]))])

    m2, X2, y2, p2 = cross_validate(intact, NEW)
    quiet = np.array([r["kind"] in ("real", "background") and not r["y"] for r in intact])
    ts2 = np.round(np.arange(0.3, 0.96, 0.01), 2)
    t2 = float(next(t for t in ts2 if (p2[quiet] >= t).mean() <= FALSE_ALARM_BUDGET))
    buried = np.array([r["kind"] == "background_addition" for r in intact])

    note = {
        "trained_on": f"{sum(r['kind'] == 'real' for r in rows)} real and {sum(r['kind'] != 'real' for r in rows)} "
        "controlled edits, handbook 2019-2022",
        "cv_changed_text_f1": round(f1(y1[real], p1[real] >= t1), 3),
        "cv_new_rule_found": round(float((p2[buried] >= t2).mean()), 3),
        "cv_new_rule_false_alarms": round(float((p2[quiet] >= t2).mean()), 3),
    }
    out = {**note, "changed_text": export(m1, WATCH, t1), "new_rule": export(m2, NEW, t2)}
    (ROOT / "recall_notice" / "judge.json").write_text(json.dumps(out) + "\n")
    print(json.dumps({**note, "t_changed": t1, "t_new": t2}, indent=2))
    for r, p, t in [*((r, p, t1) for r, p in zip(changed, p1)), *((r, p, t2) for r, p in zip(intact, p2))]:
        if r["kind"] == "real" and (p >= t) != r["y"]:
            print("   dev error:", "missed" if r["y"] else "false alarm", f"{p:.2f}", r["q"])

    from recall_notice.recall import Judge

    for part, names, m, X in (("changed_text", WATCH, m1, X1), ("new_rule", NEW, m2, X2)):
        mine = np.array([Judge().part(part, dict(zip(names, x))) for x in X])
        assert np.allclose(mine, m.predict_proba(X)[:, 1], atol=1e-6), "exported trees disagree with scikit-learn"
    print("exported trees match scikit-learn")


if __name__ == "__main__":
    main()
