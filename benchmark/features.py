"""Compute the engine's signals for every benchmark case once and cache them for training and evaluation."""

import json
import os
from pathlib import Path

from common import ROOT, cache_store, cases, chunks_of, corpus, gold_evidence, release_docs

from recall_notice.models import CrossEncoder, MiniLM, model_dir
from recall_notice.recall import FEATURES, RecallEngine, ReleaseDiff
from recall_notice.retrieve import Index


def compute(split):
    folder = Path(os.environ.get("RECALL_NOTICE_MODELS", model_dir()))
    emb, rer = MiniLM(folder), CrossEncoder(folder)
    c, store = corpus(), cache_store()
    engine = RecallEngine(emb, rer)
    out = []
    for step in sorted({k["step"] for k in cases(split)}):
        old, new = chunks_of(release_docs(c, step)), chunks_of(release_docs(c, step + 1))
        diff = ReleaseDiff(old, new, store, emb)
        index = Index(new, store, emb, rer)
        for k in cases(split):
            if k["step"] != step:
                continue
            ev = gold_evidence(k, old, rer)
            r = engine.inspect(k["question"], ev, diff, index)
            out.append({**k, "features": r.features, "evidence": ev, "new": r.new, "added": r.detail.get("added", "")})
    return out


if __name__ == "__main__":
    import sys

    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    rows = compute(split)
    path = ROOT / "benchmark" / f"features_{split}.json"
    path.write_text(json.dumps(rows))
    if split == "dev":
        for r in rows:
            print(
                r["needs_recall"],
                r["kind"][:8].ljust(8),
                " ".join(f"{r['features'][f]:.2f}" for f in FEATURES),
                r["question"][:46],
                "|",
                r["added"][:50],
            )
