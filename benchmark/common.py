"""Shared benchmark helpers."""

import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from recall_notice.store import Store  # noqa: E402
from recall_notice.text import chunk_markdown  # noqa: E402

CACHE = ROOT / "benchmark" / ".cache.db"


def corpus():
    return json.load(gzip.open(ROOT / "data" / "handbook.json.gz"))


def release_docs(c, i):
    return {p: c["blobs"][h] for p, h in c["releases"][i]["files"].items()}


def chunks_of(docs):
    seen = {}
    for p, t in sorted(docs.items()):
        for ch in chunk_markdown(p, t):
            seen.setdefault(ch.id, ch)
    return list(seen.values())


def cases(split=None):
    rows = [json.loads(x) for x in (ROOT / "benchmark" / "cases.jsonl").read_text().splitlines()]
    return [r for r in rows if split in (None, r["split"])]


def cache_store():
    return Store(CACHE)


def gold_evidence(case, chunks, reranker=None):
    """Sentences of the old release that carry the labelled quote (what a perfect RAG would have cited)."""
    sq = lambda s: re.sub(r"\s+", " ", s)
    quote = sq(case["old_quote"])
    best = []
    for ch in chunks:
        if ch.doc not in case["gold_docs"]:
            continue
        joined, spans = "", []
        for s in ch.sentences:
            start = len(joined)
            joined += sq(s) + " "
            spans.append((start, len(joined) - 1, s))
        at = joined.find(quote)
        if at < 0 and quote in sq(ch.heading):  # the heading itself states the rule
            best.append([{"doc": ch.doc, "heading": ch.heading, "sentence": ch.sentences[0], "chunk_id": ch.id}])
        if at < 0:
            continue
        sents = [s for a, b, s in spans if a < at + len(quote) and b > at]
        best.append([{"doc": ch.doc, "heading": ch.heading, "sentence": s, "chunk_id": ch.id} for s in sents])
    if not best:
        raise ValueError(case["id"], quote)
    if reranker and len(best) > 1:
        sc = reranker.score(
            case["question"], [e[0]["heading"] + ". " + " ".join(x["sentence"] for x in e) for e in best]
        )
        return best[int(sc.argmax())]
    return best[0]
