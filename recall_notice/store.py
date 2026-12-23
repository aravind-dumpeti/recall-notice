"""SQLite storage: versioned knowledge base, answer ledger, recalls and outbox.

Chunks are never overwritten. Each has a validity interval [valid_from, valid_to) measured in
releases, so the knowledge base can be read "as of" any past release and every answer can be
audited against exactly what the assistant knew when it answered.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .text import Chunk, chunk_markdown, fingerprint

SCHEMA = """
CREATE TABLE IF NOT EXISTS releases(
    rev INTEGER PRIMARY KEY, label TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS documents(
    doc TEXT NOT NULL, text TEXT NOT NULL, valid_from INTEGER NOT NULL, valid_to INTEGER,
    PRIMARY KEY(doc, valid_from));
CREATE TABLE IF NOT EXISTS chunks(
    chunk_id TEXT NOT NULL, doc TEXT NOT NULL, heading TEXT NOT NULL, sentences TEXT NOT NULL,
    valid_from INTEGER NOT NULL, valid_to INTEGER, PRIMARY KEY(chunk_id, valid_from));
CREATE TABLE IF NOT EXISTS vectors(key TEXT PRIMARY KEY, vec BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS answers(
    id INTEGER PRIMARY KEY, question TEXT NOT NULL, answer TEXT NOT NULL, asker TEXT NOT NULL,
    rev INTEGER NOT NULL, created REAL NOT NULL, abstained INTEGER NOT NULL, generator TEXT NOT NULL,
    latency_ms REAL NOT NULL, evidence TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'current',
    supersedes INTEGER);
CREATE TABLE IF NOT EXISTS recalls(
    id INTEGER PRIMARY KEY, answer_id INTEGER NOT NULL REFERENCES answers(id), rev INTEGER NOT NULL,
    verdict TEXT NOT NULL, score REAL NOT NULL, trigger TEXT NOT NULL, reason TEXT NOT NULL,
    old_evidence TEXT NOT NULL, new_evidence TEXT NOT NULL, new_doc TEXT NOT NULL,
    new_answer TEXT NOT NULL,
    notice TEXT NOT NULL, moves TEXT NOT NULL DEFAULT '[]', state TEXT NOT NULL DEFAULT 'pending', reviewer TEXT, decided REAL, created REAL NOT NULL,
    UNIQUE(answer_id, rev));
CREATE TABLE IF NOT EXISTS outbox(
    id INTEGER PRIMARY KEY, recall_id INTEGER NOT NULL UNIQUE, recipient TEXT NOT NULL, body TEXT NOT NULL,
    created REAL NOT NULL, delivered INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS users(
    name TEXT PRIMARY KEY COLLATE NOCASE, role TEXT NOT NULL, password TEXT NOT NULL,
    must_change INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(
    id TEXT PRIMARY KEY, name TEXT NOT NULL COLLATE NOCASE, expires REAL NOT NULL, seen REAL NOT NULL);
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY, at REAL NOT NULL, who TEXT NOT NULL, what TEXT NOT NULL,
    detail TEXT NOT NULL, ip TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_chunks_live ON chunks(valid_to);
CREATE INDEX IF NOT EXISTS idx_recalls_rev ON recalls(rev);
"""


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            Path(path).touch(mode=0o600)
            Path(path).chmod(0o600)  # other accounts on this computer cannot read it
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA secure_delete=ON")  # deleted text is overwritten, not just unlinked
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()
        self._migrate()

    def _migrate(self) -> None:
        """Bring databases made by version 0.1 up to date without losing anything."""
        have = {r["name"] for r in self.db.execute("PRAGMA table_info(recalls)")}
        if "follow_up" not in have:
            with self.db:
                self.db.execute("ALTER TABLE recalls ADD COLUMN follow_up TEXT NOT NULL DEFAULT '[]'")

    def _read(self, sql: str, args=()) -> list[sqlite3.Row]:
        """Every read goes through here: one shared connection must never be used by two threads at once."""
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    # ----------------------------------------------------------------- knowledge base
    @property
    def rev(self) -> int:
        """Current release number; 0 means nothing has been published yet."""
        return self._read("SELECT COALESCE(MAX(rev), 0) FROM releases")[0][0]

    def releases(self) -> list[dict]:
        return [dict(r) for r in self._read("SELECT * FROM releases ORDER BY rev")]

    def documents(self, rev: int | None = None) -> dict[str, str]:
        rev = self.rev if rev is None else rev
        rows = self._read(
            "SELECT doc, text FROM documents WHERE valid_from<=? AND (valid_to IS NULL OR valid_to>?) ORDER BY doc",
            (rev, rev),
        )
        return {r["doc"]: r["text"] for r in rows}

    def chunks(self, rev: int | None = None) -> list[Chunk]:
        rev = self.rev if rev is None else rev
        rows = self._read(
            "SELECT doc, heading, sentences FROM chunks WHERE valid_from<=? AND (valid_to IS NULL OR valid_to>?) "
            "ORDER BY doc, rowid",
            (rev, rev),
        )
        return [Chunk(r["doc"], r["heading"], tuple(json.loads(r["sentences"]))) for r in rows]

    def publish(self, docs: dict[str, str], label: str) -> int:
        """Make `docs` the complete knowledge base. Returns the new release number."""
        with self.lock, self.db:
            old_docs = self.documents()
            rev = self.rev + 1
            self.db.execute("INSERT INTO releases VALUES(?,?,?)", (rev, label, time.time()))
            for doc in old_docs.keys() - docs.keys():
                self._close(doc, rev)
            for doc, text in sorted(docs.items()):
                if old_docs.get(doc) == text:
                    continue
                self._close(doc, rev)
                self.db.execute("INSERT INTO documents VALUES(?,?,?,NULL)", (doc, text, rev))
                unique = {c.id: c for c in chunk_markdown(doc, text)}
                self.db.executemany(
                    "INSERT INTO chunks VALUES(?,?,?,?,?,NULL)",
                    [(c.id, c.doc, c.heading, json.dumps(c.sentences), rev) for c in unique.values()],
                )
            return rev

    def _close(self, doc: str, rev: int) -> None:
        self.db.execute("UPDATE documents SET valid_to=? WHERE doc=? AND valid_to IS NULL", (rev, doc))
        self.db.execute("UPDATE chunks SET valid_to=? WHERE doc=? AND valid_to IS NULL", (rev, doc))

    # ----------------------------------------------------------------- vector cache
    def vectors(self, texts: list[str], embedder) -> np.ndarray:
        """Embed texts, reusing cached vectors so a new release only pays for what changed."""
        if not texts:
            return np.zeros((0, embedder.dim), dtype=np.float32)
        ns = type(embedder).__name__
        keys = [fingerprint(f"{ns}\n{t}") for t in texts]
        found: dict[str, np.ndarray] = {}
        uniq = list(dict.fromkeys(keys))
        with self.lock:
            for i in range(0, len(uniq), 500):
                part = uniq[i : i + 500]
                q = f"SELECT key, vec FROM vectors WHERE key IN ({','.join('?' * len(part))})"
                for r in self._read(q, part):
                    found[r["key"]] = np.frombuffer(r["vec"], dtype=np.float32)
            todo = {k: t for k, t in zip(keys, texts) if k not in found}
            if todo:
                vecs = embedder.embed(list(todo.values()))
                with self.db:
                    self.db.executemany(
                        "INSERT OR IGNORE INTO vectors VALUES(?,?)",
                        [(k, v.astype(np.float32).tobytes()) for k, v in zip(todo, vecs)],
                    )
                found.update(zip(todo, vecs))
        return np.stack([found[k] for k in keys])

    # ----------------------------------------------------------------- answer ledger
    def add_answer(
        self,
        *,
        question: str,
        answer: str,
        asker: str,
        abstained: bool,
        generator: str,
        latency_ms: float,
        evidence: list[dict],
        supersedes: int | None = None,
    ) -> int:
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO answers(question,answer,asker,rev,created,abstained,generator,latency_ms,evidence,supersedes)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    question,
                    answer,
                    asker,
                    self.rev,
                    time.time(),
                    int(abstained),
                    generator,
                    latency_ms,
                    json.dumps(evidence),
                    supersedes,
                ),
            )
            return cur.lastrowid

    def answers(self, active_only: bool = False) -> list[dict]:
        """active_only: what people may still be relying on, including answers waiting for a decision."""
        where = "WHERE status IN ('current', 'under_recall')" if active_only else ""
        return [self._answer(r) for r in self._read(f"SELECT * FROM answers {where} ORDER BY id DESC")]

    def answer(self, answer_id: int) -> dict | None:
        rows = self._read("SELECT * FROM answers WHERE id=?", (answer_id,))
        return self._answer(rows[0]) if rows else None

    @staticmethod
    def _answer(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["evidence"] = json.loads(d["evidence"])
        d["abstained"] = bool(d["abstained"])
        return d

    def rebase(self, answer_id: int, moves: list[tuple[str, str, str]]) -> None:
        """Point a still-valid answer at today's wording, so the next release is compared with that.

        The sentence the answer was originally built on is kept under "was" for the audit trail.
        """
        with self.lock, self.db:
            ev = json.loads(self.db.execute("SELECT evidence FROM answers WHERE id=?", (answer_id,)).fetchone()[0])
            table = {old: (new, doc) for old, new, doc in moves}
            for e in ev:
                if e["sentence"] in table:
                    e.setdefault("was", e["sentence"])
                    e["sentence"], e["doc"] = table[e["sentence"]]
            self.db.execute("UPDATE answers SET evidence=? WHERE id=?", (json.dumps(ev), answer_id))

    # ----------------------------------------------------------------- recalls
    def add_recall(self, r: dict) -> int:
        with self.lock, self.db:
            # a newer edit replaces a correction that nobody has approved yet
            self.db.execute(
                "UPDATE recalls SET state='superseded' WHERE answer_id=? AND state='pending'", (r["answer_id"],)
            )
            cur = self.db.execute(
                "INSERT INTO recalls(answer_id,rev,verdict,score,trigger,reason,old_evidence,new_evidence,new_doc,"
                "new_answer,notice,moves,follow_up,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    r["answer_id"],
                    r["rev"],
                    r["verdict"],
                    r["score"],
                    r["trigger"],
                    r["reason"],
                    r["old_evidence"],
                    r["new_evidence"],
                    r["new_doc"],
                    r["new_answer"],
                    r["notice"],
                    json.dumps(r.get("moves", [])),
                    json.dumps(r.get("follow_up", [])),
                    time.time(),
                ),
            )
            self.db.execute("UPDATE answers SET status='under_recall' WHERE id=?", (r["answer_id"],))
            return cur.lastrowid

    def recalls(self, rev: int | None = None, state: str | None = None) -> list[dict]:
        cond, args = ["1=1"], []
        if rev is not None:
            cond.append("r.rev=?")
            args.append(rev)
        if state:
            cond.append("r.state=?")
            args.append(state)
        q = (
            "SELECT r.*, a.question, a.answer AS old_answer, a.asker, a.rev AS answered_rev, a.created AS answered "
            f"FROM recalls r JOIN answers a ON a.id=r.answer_id WHERE {' AND '.join(cond)} ORDER BY r.score DESC, r.id"
        )
        return [dict(x) for x in self._read(q, args)]

    def decide(self, recall_id: int, approve: bool, reviewer: str, notice: str | None = None) -> dict:
        """Human decision. Approving queues the correction; rejecting puts the answer back in service."""
        with self.lock, self.db:
            row = self.db.execute(
                "SELECT r.*, a.asker, a.question, a.generator FROM recalls r JOIN answers a ON a.id=r.answer_id WHERE r.id=?",
                (recall_id,),
            ).fetchone()
            if row is None:
                raise KeyError(recall_id)
            if row["state"] != "pending":
                raise ValueError(f"recall {recall_id} was already {row['state']}")
            state = "approved" if approve else "rejected"
            body = notice or row["notice"]
            self.db.execute(
                "UPDATE recalls SET state=?, reviewer=?, decided=?, notice=? WHERE id=?",
                (state, reviewer, time.time(), body, recall_id),
            )
            self.db.execute(
                "UPDATE answers SET status=? WHERE id=?", ("recalled" if approve else "current", row["answer_id"])
            )
            if not approve:  # the reviewer accepts today's wording as support for the old answer
                self.rebase(row["answer_id"], json.loads(row["moves"]))
            if approve:
                self.db.execute(
                    "INSERT INTO outbox(recall_id,recipient,body,created) VALUES(?,?,?,?)",
                    (recall_id, row["asker"], body, time.time()),
                )
                # the person now relies on the new answer, so it has to be watched as well
                follow_up = json.loads(row["follow_up"])
                if follow_up and row["new_answer"]:
                    self.add_answer(
                        question=row["question"],
                        answer=row["new_answer"],
                        asker=row["asker"],
                        abstained=False,
                        generator=row["generator"],
                        latency_ms=0,
                        evidence=follow_up,
                        supersedes=row["answer_id"],
                    )
        return {"id": recall_id, "state": state}

    # ----------------------------------------------------------------- erasing personal data
    def erase(self, *, asker: str | None = None, before: float | None = None) -> int:
        """Delete answers with everything that hangs off them, for one person or older than a date."""
        cond, arg = ("asker=? COLLATE NOCASE", asker) if asker is not None else ("created<?", before)
        with self.lock:
            with self.db:
                rows = self._read(f"SELECT id FROM answers WHERE {cond}", (arg,))
                ids = [(r["id"],) for r in rows]
                self.db.executemany(
                    "DELETE FROM outbox WHERE recall_id IN (SELECT id FROM recalls WHERE answer_id=?)", ids
                )
                self.db.executemany("DELETE FROM recalls WHERE answer_id=?", ids)
                self.db.executemany("DELETE FROM answers WHERE id=?", ids)
                self.db.execute("UPDATE answers SET supersedes=NULL WHERE supersedes NOT IN (SELECT id FROM answers)")
                self.db.execute(
                    "DELETE FROM vectors"
                )  # a cache, but it holds traces of the questions; it refills itself
                if asker is not None:
                    self.db.execute("UPDATE recalls SET reviewer='(erased)' WHERE reviewer=? COLLATE NOCASE", (asker,))
                    self.db.execute("UPDATE events SET who='(erased)', ip='' WHERE who=? COLLATE NOCASE", (asker,))
                    self.db.execute("UPDATE events SET detail='(erased)' WHERE detail=? COLLATE NOCASE", (asker,))
            self.db.execute("VACUUM")
        return len(ids)

    def outbox(self) -> list[dict]:
        return [
            dict(r)
            for r in self._read(
                "SELECT o.*, r.verdict, a.question FROM outbox o JOIN recalls r ON r.id=o.recall_id "
                "JOIN answers a ON a.id=r.answer_id ORDER BY o.id DESC"
            )
        ]

    def mark_delivered(self, ids: Iterable[int]) -> None:
        with self.lock, self.db:
            self.db.executemany("UPDATE outbox SET delivered=1 WHERE id=?", [(i,) for i in ids])
