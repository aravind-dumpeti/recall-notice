"""Application service: the one place that wires storage, retrieval, generation and recall together."""

from __future__ import annotations

import os
import time
from pathlib import Path

import httpx

from .generate import generator_from_env, tidy
from .models import load_models
from .recall import Finding, RecallEngine, ReleaseDiff
from .retrieve import Index
from .store import Store


class RecallNotice:
    def __init__(self, db: str | Path = ":memory:", *, embedder=None, reranker=None, generator=None):
        if embedder is None or reranker is None:
            embedder, reranker = load_models()
        self.store = Store(db)
        self.embedder, self.reranker = embedder, reranker
        self.generator = generator or generator_from_env(reranker)
        self.engine = RecallEngine(embedder, reranker)
        self._index: tuple[int, Index] | None = None

    # ------------------------------------------------------------------ answering
    def index(self) -> Index:
        rev = self.store.rev
        if self._index is None or self._index[0] != rev:
            self._index = (rev, self._build(self.store.chunks(rev)))
        return self._index[1]

    def _build(self, chunks) -> Index:
        return Index(chunks, self.store, self.embedder, self.reranker)

    def ask(self, question: str, asker: str = "anonymous", supersedes: int | None = None) -> dict:
        question = " ".join(question.split())
        if not question:
            raise ValueError("question is empty")
        if self.store.rev == 0:
            raise ValueError("no documents published yet")
        t0 = time.perf_counter()
        draft = self.generator.generate(question, self.index().search(question))
        answer_id = self.store.add_answer(
            question=question,
            answer=draft.text,
            asker=asker,
            abstained=draft.abstained,
            generator=self.generator.name,
            latency_ms=(time.perf_counter() - t0) * 1000,
            evidence=[e.dict() for e in draft.evidence],
            supersedes=supersedes,
        )
        return self.store.answer(answer_id)

    # ------------------------------------------------------------------ publishing and recalling
    def preview(self, docs: dict[str, str]) -> dict:
        """What would this edit break? Runs the full recall check without publishing anything."""
        from .text import chunk_markdown

        new = list({c.id: c for d, t in sorted(docs.items()) for c in chunk_markdown(d, t)}.values())
        return self._check(self.store.chunks(), new)

    def publish(self, docs: dict[str, str], label: str = "") -> dict:
        """Publish a complete set of documents and open a recall for every answer it breaks."""
        before = self.store.chunks()
        first = self.store.rev == 0
        rev = self.store.publish(docs, label or time.strftime("%Y-%m-%d %H:%M"))
        if first:
            return {"rev": rev, "checked": 0, "changed_sentences": 0, "recalls": []}
        report = self._check(before, self.store.chunks(rev), rebase=True)
        for item in report["recalls"]:
            item["rev"] = rev
            item["id"] = self.store.add_recall(item)
        return {"rev": rev, **report}

    def publish_changes(self, changes: dict[str, str | None], label: str = "") -> dict:
        return self.publish(self.merged(changes), label)

    def merged(self, changes: dict[str, str | None]) -> dict[str, str]:
        """Current documents with some replaced, added or (None) deleted."""
        docs = self.store.documents()
        for path, text in changes.items():
            if text is None:
                docs.pop(path, None)
            else:
                docs[path] = text
        return docs

    def _check(self, before, after, rebase: bool = False) -> dict:
        t0 = time.perf_counter()
        diff = ReleaseDiff(before, after, self.store, self.embedder)
        answers = self.store.answers(active_only=True)
        out = []
        if answers and (diff.added or diff.removed):
            index = self._build(after)
            for a in answers:
                finding = self.engine.decide(a["question"], a["evidence"], diff, index)
                if finding.verdict != "clear":
                    out.append(self._recall_item(a, finding, index))
                elif rebase and finding.moved_to:
                    self.store.rebase(a["id"], finding.moved_to)
        out.sort(key=lambda r: -r["score"])
        return {
            "checked": len(answers),
            "changed_sentences": len(diff.added) + len(diff.removed),
            "recalls": out,
            "seconds": round(time.perf_counter() - t0, 2),
        }

    def _recall_item(self, a: dict, f: Finding, index: Index) -> dict:
        draft = self.generator.generate(a["question"], index.search(a["question"]))
        new_answer = "" if draft.abstained else draft.text
        shown, shown_doc = f.new, f.new_doc
        if f.verdict == "amended" and f.new and tidy(f.new) not in new_answer:
            new_answer = f"{new_answer} {tidy(f.new)}".strip()
        if f.verdict == "corrected" and draft.evidence:
            # show the reviewer whichever new sentence answers the question best
            e = draft.evidence[0]
            twin, lead = self.reranker.score(a["question"], [f.new, e.sentence])
            if lead > twin and e.sentence != f.old:
                shown, shown_doc = e.sentence, e.doc
        old_ev = f.old or (a["evidence"][0]["sentence"] if a["evidence"] else "")
        item = {
            "answer_id": a["id"],
            "question": a["question"],
            "asker": a["asker"],
            "old_answer": a["answer"],
            "verdict": f.verdict,
            "score": round(f.score, 3),
            "trigger": f.trigger,
            "reason": f.reason,
            "old_evidence": tidy(old_ev),
            "new_evidence": tidy(shown),
            "new_doc": shown_doc,
            "new_answer": new_answer,
        }
        item["moves"] = f.moved_to
        item["notice"] = write_notice(item)
        return item

    # ------------------------------------------------------------------ review
    def decide(self, recall_id: int, approve: bool, reviewer: str, notice: str | None = None) -> dict:
        return self.store.decide(recall_id, approve, reviewer, notice)

    def deliver(self, url: str | None = None) -> dict:
        """Send approved notices to a webhook. Nothing leaves the machine unless a URL is configured."""
        url = url or os.environ.get("RECALL_NOTICE_WEBHOOK", "")
        pending = [m for m in self.store.outbox() if not m["delivered"]]
        if not url:
            return {"sent": 0, "waiting": len(pending), "note": "no webhook configured; notices stay in the outbox"}
        sent = []
        for m in pending:
            httpx.post(url, json={"to": m["recipient"], "text": m["body"]}, timeout=15).raise_for_status()
            self.store.mark_delivered([m["id"]])
            sent.append(m["id"])
        return {"sent": len(sent), "waiting": 0}

    def stats(self) -> dict:
        answers, recalls = self.store.answers(), self.store.recalls()
        lat = sorted(a["latency_ms"] for a in answers)
        return {
            "rev": self.store.rev,
            "documents": len(self.store.documents()),
            "generator": self.generator.name,
            "answers": len(answers),
            "abstained": sum(a["abstained"] for a in answers),
            "in_service": sum(a["status"] == "current" and not a["abstained"] for a in answers),
            "pending": sum(r["state"] == "pending" for r in recalls),
            "approved": sum(r["state"] == "approved" for r in recalls),
            "rejected": sum(r["state"] == "rejected" for r in recalls),
            "latency_p50_ms": round(lat[len(lat) // 2], 1) if lat else None,
        }


def write_notice(r: dict) -> str:
    """Plain correction message. Deterministic on purpose: a correction must not contain a new mistake."""
    head = f'You asked: "{r["question"]}"\n\n'
    old = f'We told you: "{r["old_answer"]}"\n\n'
    if r["verdict"] == "withdrawn" or not r["new_answer"]:
        return (
            head
            + old
            + "That information has been removed from the source documents and we have not found a replacement. "
            "Please don't rely on our earlier answer. Check with a person before you act on it."
        )
    if r["verdict"] == "amended":
        return head + old + f'There is now an extra rule you should know about: "{r["new_evidence"]}"'
    return head + old + f'The source has changed. The current answer is: "{r["new_answer"]}"'
