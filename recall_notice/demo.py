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


# The public demo uses this short made-up guide instead: a visitor can read all of it in a minute.
_GUIDE = """# Sunline Warehouse Staff Guide
This is a sample with made-up rules. Sunline Warehouse is not a real company.
## Shifts and rosters
The morning shift starts at 6 am and the afternoon shift starts at 2 pm.
Rosters are sent by text message every Thursday.
## Breaks
You get a 30 minute unpaid meal break on any shift longer than five hours.
You also get one paid 10 minute rest break on every shift.
## Overtime
You can work up to 10 hours of overtime each week.
Your team leader must approve overtime before you start it.
## Calling in sick
If you are sick, call your team leader at least two hours before your shift starts.
You need a medical certificate if you are away for two days or more.
## Lifting and safety
Do not lift anything heavier than 16 kg on your own.
Steel cap boots and a high visibility vest must be worn on the warehouse floor at all times.
## Pay
Casual staff are paid every Wednesday.
"""
SAMPLE = {"Warehouse staff guide.md": _GUIDE}
# one rule changes, one is added, and one sentence is only reworded
SAMPLE_CHANGED = {
    "Warehouse staff guide.md": _GUIDE.replace("30 minute unpaid", "45 minute unpaid").replace(
        "Rosters are sent by text message every Thursday.", "Rosters are sent every Thursday by text message."
    )
    + "## Parking\nStaff can park their car for free behind Dock 4.\n"
}
SAMPLE_QUESTIONS = [
    ("Priya", "How much overtime can I work each week?"),
    ("Tom", "What time does the morning shift start?"),
    ("Ana", "When are rosters sent?"),
    ("Mei", "Where do I park my car?"),
    ("Sam", "How long is my meal break?"),
]


def seed_sample(rn) -> None:
    rn.publish(SAMPLE, "Sample guide")
    for who, q in SAMPLE_QUESTIONS:
        rn.ask(q, who)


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
    if any(r["label"] == "Sample guide" for r in rn.store.releases()):
        return {"active": True, "sample": True, "next": rn.store.rev == 1}
    i, rel = _position(rn), handbook()["releases"]
    if i is None:
        return {"active": False}
    nxt = rel[i + 1]["date"] if i + 1 < len(rel) else None
    return {"active": True, "current": rel[i]["date"], "next": nxt, "questions": [q for _, q in QUESTIONS]}


def advance(rn) -> dict:
    if upcoming(rn).get("sample"):
        if rn.store.rev > 1:
            raise ValueError("the rules have already changed")
        return rn.publish(SAMPLE_CHANGED, "Changed guide")
    i, rel = _position(rn), handbook()["releases"]
    if i is None or i + 1 >= len(rel):
        raise ValueError("the demo is already at the newest handbook edition")
    return rn.publish(docs_at(i + 1), f"Handbook {rel[i + 1]['date']}")
