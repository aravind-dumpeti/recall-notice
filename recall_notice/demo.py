"""Demo: replay eight years of real edits to a public government handbook.

People ask questions, the handbook moves on to its next yearly version, and the app works out whose
answers just went bad. The documents and every edit are real; the names of the people asking are not.
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path

START = "2025-01-01"

QUESTIONS = [
    ("Priya", "How much paid leave can I get to vote in an election?"),
    ("Tom", "Can I get paid leave to volunteer as a poll worker?"),
    ("Mei", "How do I book a room in the Chicago office?"),
    ("Jonas", "How do I invite people to a public Slack channel?"),
    ("Aisha", "Who do I email if I am planning a permanent move?"),
    ("Luca", "What happens after PeopleOps gets my moving information?"),
    ("Sara", "How many hours of advanced sick leave can I request?"),
    ("Dev", "How many credit hours can I accrue at once?"),
    ("Nina", "When does comp time expire?"),
    ("Omar", "What is the dress code at the Chicago office?"),
    ("Grace", "How long do I have to use paid parental leave after a birth?"),
    ("Ben", "How much leave does an organ donor get?"),
    ("Hana", "Does my FSA renew automatically every year?"),
    ("Theo", "What is the EAP phone number?"),
]


def data_path() -> Path:
    here = Path(__file__).resolve().parent
    for p in (here.parent / "data" / "handbook.json.gz", Path.cwd() / "data" / "handbook.json.gz"):
        if p.exists():
            return p
    raise FileNotFoundError("data/handbook.json.gz not found; run from the repository root")


@lru_cache(maxsize=1)
def handbook() -> dict:
    return json.loads(gzip.decompress(data_path().read_bytes()))


def docs_at(i: int) -> dict[str, str]:
    h = handbook()
    return {p: h["blobs"][b] for p, b in h["releases"][i]["files"].items()}


def _position(rn) -> int | None:
    """Which handbook edition is live, read from the release labels."""
    dates = [r["date"] for r in handbook()["releases"]]
    for r in reversed(rn.store.releases()):
        date = r["label"].removeprefix("Handbook ")
        if date in dates:
            return dates.index(date)
    return None


def seed(rn, start: str = START, ask: bool = True) -> None:
    i = [r["date"] for r in handbook()["releases"]].index(start)
    rn.publish(docs_at(i), f"Handbook {start}")
    if ask:
        for who, q in QUESTIONS:
            rn.ask(q, who)


def upcoming(rn) -> dict:
    i, rel = _position(rn), handbook()["releases"]
    if i is None:
        return {"active": False}
    nxt = rel[i + 1]["date"] if i + 1 < len(rel) else None
    return {"active": True, "current": rel[i]["date"], "next": nxt, "questions": [q for _, q in QUESTIONS]}


def advance(rn) -> dict:
    i, rel = _position(rn), handbook()["releases"]
    if i is None or i + 1 >= len(rel):
        raise ValueError("the demo is already at the newest handbook edition")
    return rn.publish(docs_at(i + 1), f"Handbook {rel[i + 1]['date']}")
