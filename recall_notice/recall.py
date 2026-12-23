"""The recall engine: given two releases, decide which past answers must be taken back.

    1. WATCH      Did any sentence the answer relied on change?              (provenance)
    2. PERCOLATE  Does any *new* sentence answer the old question?           (reverse retrieval)
    3. JUDGE      Is the change material, or just wording, typos and moves?  (small trained model)

Step 1 alone is what answer caches do. It misses new rules added next to, or in a different page
from, the cited sentence, and it raises alarms for every typo fix. Steps 2 and 3 fix those.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .generate import best_sentence
from .retrieve import Index
from .text import Chunk, content_tokens, facts, normalise, stem

FEATURES = (
    "gone",  # a relied-on sentence no longer exists anywhere, even moved or reformatted
    "lost",  # share of its wording missing from the closest surviving version
    "number_change",  # a number it stated was dropped or replaced
    "number_kept",  # it stated numbers and every one of them survives
    "contact_change",  # an email or site was dropped or replaced
    "polarity_change",  # negation or obligation words flipped
    "rare_swap",  # a distinctive word (tool, form, team) disappeared; weighted by rarity
    "tail_added",  # share of the closest version that is new wording
    "new_relevance",  # how well the best genuinely new sentence answers the question
    "new_margin",  # ... compared with the sentence the answer relied on
    "new_when_intact",  # same signal, only when the relied-on text itself did not change
    "new_coverage",  # share of the question's distinctive words that the new sentence speaks to
    "new_topic",  # semantic closeness of the new sentence to the relied-on sentence
    "new_rule",  # the new sentence brings an obligation, limit or number the old one did not have
    "reask_new",  # asking again today would lead with a sentence that did not exist before
)
WEIGHTS = Path(__file__).with_name("judge.json")


@dataclass(frozen=True)
class Sentence:
    chunk: Chunk
    text: str

    @property
    def in_context(self) -> str:
        return f"{self.chunk.heading}. {self.text}"


@dataclass
class Finding:
    """Everything needed to explain one decision to a human reviewer."""

    features: dict[str, float]
    score: float = 0.0
    verdict: str = "clear"  # clear | corrected | amended | withdrawn
    trigger: str = "none"  # none | provenance | percolation | both
    old: str = ""
    new: str = ""
    new_doc: str = ""
    reason: str = ""
    evidence_intact: bool = True
    detail: dict = field(default_factory=dict)
    moved_to: list[tuple[str, str, str]] = field(default_factory=list)  # (old sentence, new sentence, new doc)


class ReleaseDiff:
    """Sentence-level difference between two releases, insensitive to moves and formatting."""

    def __init__(self, old: list[Chunk], new: list[Chunk], store, embedder):
        self.old_norm = {normalise(s) for c in old for s in c.sentences}
        self.new = [Sentence(c, s) for c in new for s in c.sentences if content_tokens(s)]
        self.new_norm: dict[str, list[Sentence]] = {}
        for s in self.new:
            self.new_norm.setdefault(normalise(s.text), []).append(s)
        self.added = [
            s for s in self.new if normalise(s.text) not in self.old_norm and len(content_tokens(s.text)) >= 3
        ]
        new_keys = set(self.new_norm)
        self.removed = sorted({n for n in self.old_norm - new_keys if len(content_tokens(n)) >= 3})
        self.store, self.embedder = store, embedder
        self._new_vecs = None
        self._drop_rewordings()
        self.added_keys = {normalise(s.text) for s in self.added}
        self.added_vecs = store.vectors([s.in_context for s in self.added], embedder)
        df = Counter(t for s in self.new for t in _stems(s.text))
        self.rarity = lambda t: math.log((1 + len(self.new)) / (1 + df[t])) / math.log(1 + len(self.new))

    def _drop_rewordings(self) -> None:
        """A sentence that only had a typo fixed is not new knowledge."""
        if not self.added or not self.removed:
            return
        a = self.store.vectors([normalise(s.text) for s in self.added], self.embedder)
        r = self.store.vectors(self.removed, self.embedder)
        near = np.argsort(-(a @ r.T), axis=1)[:, :3]
        self.added = [
            s for s, idx in zip(self.added, near) if not any(is_rewording(self.removed[j], s.text) for j in idx)
        ]

    @property
    def new_vecs(self) -> np.ndarray:
        if self._new_vecs is None:
            self._new_vecs = self.store.vectors([s.text for s in self.new], self.embedder)
        return self._new_vecs

    def survives(self, sentence: str) -> bool:
        return normalise(sentence) in self.new_norm

    def closest(self, sentence: str) -> tuple[Sentence | None, float]:
        """The surviving version of a sentence, wherever it now lives, and its word overlap."""
        if not self.new:
            return None, 0.0
        sims = self.new_vecs @ self.store.vectors([sentence], self.embedder)[0]
        want = _stems(sentence)
        best, best_score, best_ov = None, -1.0, 0.0
        for i in np.argsort(-sims)[:12]:
            ov = _f1(want, _stems(self.new[i].text))
            score = 0.5 * float(sims[i]) + 0.5 * ov
            if score > best_score:
                best, best_score, best_ov = self.new[int(i)], score, ov
        return best, best_ov


def _stems(text: str) -> set[str]:
    return {stem(t) for t in content_tokens(text)}


def _missing(a: set[str], b: set[str]) -> set[str]:
    """Words of `a` with no counterpart in `b`, treating misspellings of the same word as equal."""
    out = set()
    for t in a - b:
        fuzzy = len(t) >= 5 and not any(c.isdigit() for c in t)
        if not (
            fuzzy and any(abs(len(t) - len(u)) <= 3 and SequenceMatcher(None, t, u).ratio() >= 0.84 for u in b - a)
        ):
            out.add(t)
    return out


def _f1(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return (len(a) - len(_missing(a, b)) + len(b) - len(_missing(b, a))) / (len(a) + len(b))


def clean_facts(text: str) -> dict[str, set[str]]:
    return facts(normalise(text))  # normalising first drops list numbering such as "3."


def _squash(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def is_rewording(old: str, new: str) -> bool:
    """True when two sentences differ only in spelling, formatting or a filler word or two."""
    fo, fn = clean_facts(old), clean_facts(new)
    if any(fo[k] != fn[k] for k in ("number", "contact", "negation")):
        return False
    a, b = _stems(old), _stems(new)
    return (
        _f1(a, b) >= 0.88 and len(_missing(a, b)) + len(_missing(b, a)) <= 2 and not (_missing(a, b) and _missing(b, a))
    )


class Judge:
    """Two small tree ensembles over FEATURES, stored as plain JSON and trained by benchmark/train.py.

    changed_text  scores an edit to a sentence the answer relied on
    new_rule      scores a new sentence when the relied-on text is intact; its threshold is set by a
                  false-alarm budget, because in any release most past answers are unaffected

    Monotonic constraints mean a bigger change can never lower the score. Evaluated in pure Python: no
    scikit-learn at runtime and no pickle to trust.
    """

    def __init__(self, path: Path = WEIGHTS):
        self.w = json.loads(path.read_text())

    def part(self, name: str, features: dict[str, float]) -> float:
        total = self.w[name]["bias"]
        for tree in self.w[name]["trees"]:
            node = tree[0]
            while len(node) == 4:
                feature, cut, left, right = node
                node = tree[left if features[feature] <= cut else right]
            total += node[0]
        return 1 / (1 + math.exp(-total))

    def decide(self, features: dict[str, float], percolate: bool = True) -> tuple[float, bool]:
        name = "changed_text" if features["gone"] else "new_rule"
        if name == "new_rule" and not percolate:
            return 0.0, False
        score = self.part(name, features)
        return score, score >= self.w[name]["threshold"]


class RecallEngine:
    def __init__(self, embedder, reranker, judge: Judge | None = None, percolate: bool = True, pool: int = 12):
        self.embedder, self.reranker = embedder, reranker
        self.judge = judge or Judge()
        self.percolate, self.pool = percolate, pool

    # ------------------------------------------------------------------ steps 1 and 2
    def inspect(
        self, question: str, evidence: list[dict], diff: ReleaseDiff, index: Index | None = None, lazy: bool = False
    ) -> Finding:
        f = dict.fromkeys(FEATURES, 0.0)
        finding = Finding(f)
        self._watch(evidence, diff, finding)
        if self.percolate:
            self._percolate(question, evidence, diff, index, finding, lazy)
        return finding

    def _watch(self, evidence: list[dict], diff: ReleaseDiff, finding: Finding) -> None:
        """Follow each relied-on sentence into the new release and measure what happened to it."""
        f, worst = finding.features, None
        for e in evidence:
            if diff.survives(e["sentence"]):
                continue
            twin, ov = diff.closest(e["sentence"])
            if twin is not None and ov >= 0.3:
                finding.moved_to.append((e["sentence"], twin.text, twin.chunk.doc))
            if worst is None or ov < worst[2]:
                worst = (e, twin, ov)
        if worst is None:
            return
        e, twin, ov = worst
        finding.evidence_intact, finding.old = False, e["sentence"]
        f["gone"], f["lost"] = 1.0, 1.0 - ov
        fo, a = clean_facts(e["sentence"]), _stems(e["sentence"])
        if twin is None or ov < 0.3:
            f["number_change"] = float(bool(fo["number"]))
            f["contact_change"] = float(bool(fo["contact"]))
            f["rare_swap"] = max((diff.rarity(t) for t in a), default=0.0)
            return
        finding.new, finding.new_doc = twin.text, twin.chunk.doc
        # facts may have moved to a neighbouring sentence, so compare with the whole surviving passage
        fn, here = clean_facts(twin.text), clean_facts(twin.chunk.text)
        b, around = _stems(twin.text), _stems(twin.chunk.text)
        dropped = fo["number"] - fn["number"]
        replaced = bool(dropped) and bool(fn["number"] - fo["number"])
        f["number_change"] = float(replaced or bool(dropped - here["number"]))
        f["number_kept"] = float(bool(fo["number"]) and not f["number_change"])
        f["contact_change"] = float(bool(fo["contact"] - here["contact"]))
        f["polarity_change"] = float(fo["negation"] != fn["negation"]) + 0.5 * float(fo["modal"] != fn["modal"])
        f["rare_swap"] = max((diff.rarity(t) for t in _missing(a, around)), default=0.0)
        f["tail_added"] = len(_missing(b, a)) / max(len(b), 1)

    def _percolate(
        self,
        question: str,
        evidence: list[dict],
        diff: ReleaseDiff,
        index: Index | None,
        finding: Finding,
        lazy: bool = False,
    ) -> None:
        """Search the *new sentences* with the *old question*: would this have changed the answer?"""
        if not diff.added:
            return
        f = finding.features
        order = np.argsort(-(diff.added_vecs @ self.store_vec(question, diff)))[: self.pool]
        cand = [diff.added[i] for i in order]
        rel = self.reranker.score(question, [c.in_context for c in cand])
        rel_old = float(max(self.reranker.score(question, [f"{e['heading']}. {e['sentence']}" for e in evidence])))
        j = int(np.argmax(rel))
        best = float(rel[j])
        f["new_relevance"] = _squash(best / 2)
        f["new_margin"] = _squash((best - rel_old) / 2)
        if finding.evidence_intact:
            f["new_when_intact"] = f["new_relevance"] * f["new_margin"]
        text = cand[j].text
        ask, said = _stems(question), _stems(cand[j].in_context)
        weight = {t: diff.rarity(t) for t in ask}
        f["new_coverage"] = sum(w for t, w in weight.items() if not _missing({t}, said)) / max(
            sum(weight.values()), 1e-9
        )
        va, vb = diff.store.vectors([text, " ".join(e["sentence"] for e in evidence)], diff.embedder)
        f["new_topic"] = max(float(va @ vb), 0.0)
        fa = clean_facts(text)
        fe = clean_facts(" ".join(e["sentence"] for e in evidence))
        f["new_rule"] = (
            float(bool(fa["number"] - fe["number"]))
            + float(bool(fa["negation"] - fe["negation"]))
            + 0.5 * float(bool(fa["modal"] - fe["modal"]))
        )
        finding.detail = {
            "added": cand[j].text,
            "added_doc": cand[j].chunk.doc,
            "added_heading": cand[j].chunk.heading,
            "relevance": round(best, 2),
        }
        if index is not None and not (lazy and self._cannot_matter(f)):
            top = best_sentence(question, index.search(question, 3), self.reranker)
            f["reask_new"] = float(top is not None and normalise(top) in diff.added_keys)

    def _cannot_matter(self, f: dict[str, float]) -> bool:
        """Safe early exit. The judge is monotonic, so scoring with reask_new = 1 gives an upper bound: if even
        that stays under the threshold, asking the question again cannot change the decision."""
        return bool(f["gone"]) or not self.judge.decide({**f, "reask_new": 1.0})[1]

    @staticmethod
    def store_vec(question: str, diff: ReleaseDiff) -> np.ndarray:
        return diff.store.vectors([question], diff.embedder)[0]

    # ------------------------------------------------------------------ step 3
    def decide(self, question: str, evidence: list[dict], diff: ReleaseDiff, index: Index | None = None) -> Finding:
        r = self.inspect(question, evidence, diff, index, lazy=True)
        r.score, recall = self.judge.decide(r.features, self.percolate)
        if not recall:
            r.reason = (
                "Relied-on text is unchanged." if r.evidence_intact else "Only wording, formatting or location changed."
            )
            return r
        self.explain(r)
        return r

    def explain(self, r: Finding) -> None:
        f, added = r.features, r.detail.get("added", "")
        strong_add = bool(added) and f["new_relevance"] > 0.5 and f["new_margin"] > 0.12
        if r.evidence_intact:
            r.trigger, r.verdict = "percolation", "amended"
            r.new, r.new_doc = added, r.detail.get("added_doc", "")
            r.reason = "The text it relied on is unchanged, but a new sentence now also answers this question."
            return
        r.trigger = "both" if strong_add else "provenance"
        if (not r.new or f["lost"] > 0.55) and strong_add:
            r.new, r.new_doc = added, r.detail["added_doc"]
        if not r.new:
            r.verdict, r.reason = "withdrawn", "The text it relied on was removed and nothing replaces it."
            return
        r.verdict = "corrected"
        changes = [
            name
            for key, name in (
                ("number_change", "a number"),
                ("contact_change", "a contact or site"),
                ("polarity_change", "what is allowed or required"),
            )
            if f[key]
        ]
        r.reason = f"The text it relied on changed{': ' + ' and '.join(changes) if changes else ''}."
