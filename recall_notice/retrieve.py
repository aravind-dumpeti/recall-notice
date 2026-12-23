"""Hybrid retrieval: BM25 + dense vectors, fused by reciprocal rank, then reranked by a cross-encoder."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .text import Chunk, content_tokens, stem


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cross-encoder logit


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.4, b: float = 0.7):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, t in enumerate(texts):
            counts = Counter(stem(x) for x in content_tokens(t))
            lengths.append(sum(counts.values()))
            for tok, n in counts.items():
                self.postings[tok].append((i, n))
        self.len = np.array(lengths or [0], dtype=np.float32)
        self.avg = float(self.len.mean()) or 1.0
        self.n = len(texts)

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float32)
        for tok in {stem(x) for x in content_tokens(query)}:
            post = self.postings.get(tok)
            if not post:
                continue
            idf = math.log(1 + (self.n - len(post) + 0.5) / (len(post) + 0.5))
            for i, tf in post:
                out[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return out


class Index:
    """Read-only search index over one release of the knowledge base."""

    def __init__(self, chunks: list[Chunk], store, embedder, reranker):
        self.chunks = chunks
        self.store, self.embedder, self.reranker = store, embedder, reranker
        texts = [c.indexed_text for c in chunks]
        self.dense = store.vectors(texts, embedder)
        self.bm25 = BM25(texts)

    def search(self, query: str, k: int = 5, pool: int = 24) -> list[Hit]:
        if not self.chunks:
            return []
        qv = self.store.vectors([query], self.embedder)[0]
        fused: dict[int, float] = defaultdict(float)
        for scores in (self.dense @ qv, self.bm25.scores(query)):
            for rank, i in enumerate(np.argsort(-scores)[:pool]):
                if scores[i] > 0:
                    fused[int(i)] += 1.0 / (60 + rank)
        cand = sorted(fused, key=fused.get, reverse=True)[:pool]
        if not cand:
            return []
        rel = self.reranker.score(query, [self.chunks[i].indexed_text for i in cand])
        order = np.argsort(-rel)[:k]
        return [Hit(self.chunks[cand[j]], float(rel[j])) for j in order]
