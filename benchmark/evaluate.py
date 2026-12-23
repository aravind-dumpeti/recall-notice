"""Score recall methods on the held-out TEST edits (2023-2026) and write benchmark/results.json.

Two views:
  component   every method starts from the sentence that truly answered the question, so only the
              recall step is being judged
  end_to_end  the RAG system answers first; its own citations are what gets watched
"""

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import ROOT, cache_store, cases, chunks_of, corpus, gold_evidence, release_docs

from recall_notice.generate import ExtractiveGenerator, best_sentence
from recall_notice.models import CrossEncoder, MiniLM, model_dir
from recall_notice.recall import RecallEngine, ReleaseDiff
from recall_notice.retrieve import Index
from recall_notice.text import normalise

METHODS = {
    "document": "Any cited document changed",
    "passage": "Cited passage changed (how answer caches do it)",
    "reask": "Ask again and compare the answers",
    "no_percolation": "Recall Notice without reverse retrieval",
    "full": "Recall Notice",
}


def prf(y, z):
    y, z = np.asarray(y, bool), np.asarray(z, bool)
    tp = int((y & z).sum())
    p, r = tp / max(int(z.sum()), 1), tp / max(int(y.sum()), 1)
    return {
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / max(p + r, 1e-9),
        "tp": tp,
        "fp": int((~y & z).sum()),
        "fn": int((y & ~z).sum()),
        "tn": int((~y & ~z).sum()),
    }


def bootstrap(y, z, n=5000):
    rng = np.random.default_rng(0)
    y, z = np.asarray(y, bool), np.asarray(z, bool)
    s = np.array([prf(y[i], z[i])["f1"] for i in (rng.integers(0, len(y), len(y)) for _ in range(n))])
    return [round(float(np.quantile(s, q)), 3) for q in (0.025, 0.975)]


def paired(y, a, b, n=5000):
    """Bootstrap confidence interval for F1(a) - F1(b) on the same cases."""
    rng = np.random.default_rng(0)
    y, a, b = (np.asarray(v, bool) for v in (y, a, b))
    d = np.array(
        [prf(y[i], a[i])["f1"] - prf(y[i], b[i])["f1"] for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    )
    return [round(float(np.quantile(d, q)), 3) for q in (0.025, 0.975)]


def main():
    folder = Path(os.environ.get("RECALL_NOTICE_MODELS", model_dir()))
    emb, rer = MiniLM(folder), CrossEncoder(folder)
    c, store = corpus(), cache_store()
    full = RecallEngine(emb, rer)
    plain = RecallEngine(emb, rer, percolate=False)
    gen = ExtractiveGenerator(rer)
    rows, seconds = [], 0.0
    for step in sorted({k["step"] for k in cases("test")}):
        a, b = release_docs(c, step), release_docs(c, step + 1)
        old, new = chunks_of(a), chunks_of(b)
        old_index, new_index = Index(old, store, emb, rer), Index(new, store, emb, rer)
        t0 = time.perf_counter()
        diff = ReleaseDiff(old, new, store, emb)
        new_ids = {ch.id for ch in new}
        batch = [k for k in cases("test") if k["step"] == step]
        for k in batch:
            q = k["question"]
            row = {**{f: k[f] for f in ("id", "step", "question", "needs_recall", "kind")}}
            ev = gold_evidence(k, old, rer)
            f = full.decide(q, ev, diff, new_index)
            row["component"] = {
                "document": a[ev[0]["doc"]] != b.get(ev[0]["doc"]),
                "passage": any(e["chunk_id"] not in new_ids for e in ev),
                "reask": best_sentence(q, old_index.search(q, 3), rer) != best_sentence(q, new_index.search(q, 3), rer),
                "no_percolation": plain.decide(q, ev, diff).verdict != "clear",
                "full": f.verdict != "clear",
            }
            row["verdict"], row["score"], row["reason"], row["new"] = f.verdict, round(f.score, 3), f.reason, f.new
            draft = gen.generate(q, old_index.search(q))
            gold = {normalise(e["sentence"]) for e in ev}
            row["abstained"] = draft.abstained
            row["answered_right"] = bool(gold & {normalise(e.sentence) for e in draft.evidence})
            if row["answered_right"]:
                dv = [e.dict() for e in draft.evidence]
                row["end_to_end"] = {
                    "document": any(a[e["doc"]] != b.get(e["doc"]) for e in dv),
                    "passage": any(e["chunk_id"] not in new_ids for e in dv),
                    "reask": gen.generate(q, new_index.search(q)).text != draft.text,
                    "no_percolation": plain.decide(q, dv, diff).verdict != "clear",
                    "full": full.decide(q, dv, diff, new_index).verdict != "clear",
                }
            rows.append(row)
        seconds += time.perf_counter() - t0
        print("step", step, len(batch), flush=True)
    res = {"cases": len(rows), "need_recall": sum(r["needs_recall"] for r in rows), "views": {}}
    for view in ("component", "end_to_end"):
        sub = [r for r in rows if view in r]
        y = [r["needs_recall"] for r in sub]
        table = {}
        for m, name in METHODS.items():
            z = [r[view][m] for r in sub]
            kinds = defaultdict(list)
            for r, zi in zip(sub, z):
                kinds[r["kind"]].append(zi == bool(r["needs_recall"]))
            table[m] = {
                "name": name,
                **{k: round(v, 3) if isinstance(v, float) else v for k, v in prf(y, z).items()},
                "f1_ci": bootstrap(y, z),
                "correct_by_kind": {k: [sum(v), len(v)] for k, v in sorted(kinds.items())},
            }
        for m in ("passage", "reask", "no_percolation"):
            table["full"][f"f1_gain_over_{m}_ci"] = paired(y, [r[view]["full"] for r in sub], [r[view][m] for r in sub])
        res["views"][view] = {"n": len(sub), "need_recall": sum(y), "methods": table}
    res["rag"] = {
        "answered_right": sum(r["answered_right"] for r in rows),
        "abstained": sum(r["abstained"] for r in rows),
        "of": len(rows),
    }
    (ROOT / "benchmark" / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    (ROOT / "benchmark" / "test_decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for view, v in res["views"].items():
        print(f"\n{view}: {v['n']} cases, {v['need_recall']} need a recall")
        for m in v["methods"].values():
            print(
                f"  {m['name']:50} P {m['precision']:.2f}  R {m['recall']:.2f}  F1 {m['f1']:.2f} {m['f1_ci']}  false alarms {m['fp']} missed {m['fn']}"
            )
    print("\nRAG:", res["rag"])


if __name__ == "__main__":
    main()
