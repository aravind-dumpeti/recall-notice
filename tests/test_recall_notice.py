"""Fast tests: no model download, no network. Toy models make every result deterministic."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from recall_notice.api import create_app
from recall_notice.cli import read_folder
from recall_notice.generate import NO_ANSWER, LLMGenerator, tidy
from recall_notice.ingest import UnreadableFile, drop_running_lines, safe_name, to_text, unwrap
from recall_notice.models import HashEmbedder, OverlapReranker
from recall_notice.recall import FEATURES, Judge, ReleaseDiff, is_rewording
from recall_notice.retrieve import Hit
from recall_notice.service import RecallNotice
from recall_notice.store import Store
from recall_notice.text import Chunk, chunk_markdown, facts, normalise, split_sentences

LEAVE = """# Leave
## Voting leave
You can receive up to 4 hours of paid leave to vote in each election.
## Annual leave
You can carry over a maximum of 240 hours of annual leave each year.
## Jury duty
Jury duty is recorded as court leave and does not reduce your balance.
"""


@pytest.fixture
def rn():
    r = RecallNotice(embedder=HashEmbedder(), reranker=OverlapReranker())
    r.publish({"leave.md": LEAVE}, "v1")
    return r


def edit(old, new):
    assert old in LEAVE
    return {"leave.md": LEAVE.replace(old, new)}


# ------------------------------------------------------------------ text
def test_sentences_survive_abbreviations():
    assert split_sentences("Call U.S. Bank today. Bring ID, e.g. A passport.") == [
        "Call U.S. Bank today.",
        "Bring ID, e.g. A passport.",
    ]


def test_normalise_ignores_formatting_only():
    assert normalise("- You must **not** re-book.") == normalise("1. You must _not_ rebook")
    assert normalise("You get 4 hours") != normalise("You get 3 hours")


def test_facts():
    f = facts("You must email help@gsa.gov within three days, not 1,000 days.")
    assert f["number"] == {"3", "1000"} and f["contact"] == {"help@gsa.gov"} and f["negation"] and "must" in f["modal"]


def test_rewording_is_not_fooled_by_a_changed_number():
    assert is_rewording("The kit has availble cables for employees", "The kit has available cables for employees")
    assert not is_rewording("You get 4 paid hours for each election", "You get 3 paid hours for each election")


def test_chunks_carry_their_heading_path():
    chunks = chunk_markdown("leave.md", LEAVE)
    assert [c.heading for c in chunks] == ["Leave > Voting leave", "Leave > Annual leave", "Leave > Jury duty"]


# ------------------------------------------------------------------ answering
def test_answer_cites_source_and_abstains_when_unknown(rn):
    a = rn.ask("How many hours of paid leave to vote?", "Priya")
    assert "4 hours" in a["answer"] and a["evidence"][0]["doc"] == "leave.md"
    b = rn.ask("What is the wifi password in Berlin?")
    assert b["abstained"] and b["answer"] == NO_ANSWER and b["evidence"] == []


# ------------------------------------------------------------------ recalling
def test_changed_rule_is_recalled_and_others_are_left_alone(rn):
    vote = rn.ask("How many hours of paid leave to vote?", "Priya")
    rn.ask("How many hours of annual leave can I carry over?", "Tom")
    r = rn.publish(
        edit(
            "You can receive up to 4 hours of paid leave to vote in each election.",
            "Employees must vote in their own time, before or after work.",
        ),
        "v2",
    )
    assert [x["answer_id"] for x in r["recalls"]] == [vote["id"]]
    assert rn.store.answer(vote["id"])["status"] == "under_recall"


def test_formatting_and_moves_do_not_raise_recalls(rn):
    rn.ask("How many hours of annual leave can I carry over?", "Tom")
    line = "You can carry over a maximum of 240 hours of annual leave each year."
    docs = edit(line, "")
    docs["annual.md"] = "# Annual leave\n- You can carry over a **maximum** of 240 hours of annual leave each year"
    assert rn.publish(docs, "v2")["recalls"] == []


def test_deleted_rule_is_withdrawn(rn):
    rn.ask("Is jury duty recorded as court leave?", "Mei")
    r = rn.publish(
        edit("Jury duty is recorded as court leave and does not reduce your balance.", "To be confirmed."), "v2"
    )
    assert [x["verdict"] for x in r["recalls"]] == ["withdrawn"]
    assert "removed from the source" in r["recalls"][0]["notice"]


def test_preview_changes_nothing(rn):
    a = rn.ask("How many hours of paid leave to vote?")
    r = rn.preview(rn.merged(edit("up to 4 hours", "up to 1 hour")))
    assert len(r["recalls"]) == 1
    assert rn.store.rev == 1 and rn.store.recalls() == [] and rn.store.answer(a["id"])["status"] == "current"


def test_history_can_be_read_as_of_any_release(rn):
    rn.publish(edit("4 hours", "2 hours"), "v2")
    assert "4 hours" in rn.store.documents(1)["leave.md"] and "2 hours" in rn.store.documents(2)["leave.md"]
    assert any("4 hours" in c.text for c in rn.store.chunks(1))


def test_approval_queues_one_notice_and_cannot_repeat(rn):
    rn.ask("How many hours of paid leave to vote?", "Priya")
    rid = rn.publish(edit("4 hours", "1 hour"), "v2")["recalls"][0]["id"]
    rn.decide(rid, True, "Sam", "Edited by a person")
    assert [(m["recipient"], m["body"]) for m in rn.store.outbox()] == [("Priya", "Edited by a person")]
    with pytest.raises(ValueError):
        rn.decide(rid, True, "Sam")
    assert rn.deliver()["sent"] == 0  # nothing leaves without a webhook


def test_rejected_recall_does_not_come_back_next_release(rn):
    a = rn.ask("How many hours of paid leave to vote?", "Priya")
    v2 = edit("4 hours", "5 hours")
    rid = rn.publish(v2, "v2")["recalls"][0]["id"]
    rn.decide(rid, False, "Sam")
    assert rn.store.answer(a["id"])["status"] == "current"
    assert "was" in rn.store.answer(a["id"])["evidence"][0]
    v3 = {**v2, "other.md": "# Parking\nThe car park closes at 7 pm on weekdays."}
    assert rn.publish(v3, "v3")["recalls"] == []


def test_judge_is_monotonic():
    j, base = Judge(), dict.fromkeys(FEATURES, 0.0) | {"gone": 1.0, "lost": 0.1}
    for f in ("lost", "number_change", "contact_change", "rare_swap", "tail_added"):
        assert j.part("changed_text", base | {f: 1.0}) >= j.part("changed_text", base)
    quiet = dict.fromkeys(FEATURES, 0.0)
    assert not j.decide(quiet)[1]


def test_early_exit_never_changes_a_decision(rn):
    questions = [
        "How many hours of paid leave to vote?",
        "How many hours of annual leave can I carry over?",
        "Is jury duty court leave?",
    ]
    answers = [rn.ask(q) for q in questions]
    docs = edit("4 hours", "2 hours")
    docs["new.md"] = (
        "# Annual leave update\nPart-time staff can carry over a maximum of 120 hours of annual leave each year."
    )
    before = rn.store.chunks()
    after = [c for d, t in docs.items() for c in chunk_markdown(d, t)]
    diff, index = ReleaseDiff(before, after, rn.store, rn.embedder), rn._build(after)
    for a in answers:
        fast = rn.engine.decide(a["question"], a["evidence"], diff, index)
        full = rn.engine.inspect(a["question"], a["evidence"], diff, index)
        assert (fast.verdict != "clear") == rn.engine.judge.decide(full.features)[1]


def test_diff_ignores_typo_fixes():
    old = [Chunk("a.md", "IT", ("GSA IT has no availble loaner laptops today",))]
    new = [Chunk("a.md", "IT", ("GSA IT has no available loaner laptops today",))]
    assert ReleaseDiff(old, new, Store(), HashEmbedder()).added == []


# ------------------------------------------------------------------ LLM grounding
def numbered():
    c = Chunk("leave.md", "Voting", ("You can receive up to 4 hours to vote.", "Email leave@gsa.gov to apply."))
    return [(Hit(c, 5.0), s) for s in c.sentences]


@pytest.mark.parametrize(
    "raw,kept",
    [
        ("You can receive up to 4 hours to vote [1].", "You can receive up to 4 hours to vote."),
        ("You can receive up to 4 hours to vote. [1]", "You can receive up to 4 hours to vote."),
        (
            "[1] You can receive up to 4 hours to vote. [2] Email leave@gsa.gov to apply.",
            "You can receive up to 4 hours to vote. Email leave@gsa.gov to apply.",
        ),
        ("You can receive up to 8 hours to vote [1].", NO_ANSWER),  # invented number
        ("Email boss@evil.com to apply [2].", NO_ANSWER),  # invented contact
        ("You can receive up to 4 hours to vote.", NO_ANSWER),  # no citation
        ("You can receive up to 4 hours to vote [9].", NO_ANSWER),  # citation does not exist
        ("NO_ANSWER", NO_ANSWER),
    ],
)
def test_grounding_rejects_unsupported_claims(raw, kept):
    d = LLMGenerator.ground(raw, numbered())
    assert d.text == kept and d.abstained == (kept == NO_ANSWER)


@pytest.mark.parametrize(
    "provider,reply,path",
    [
        (
            "openai",
            {"choices": [{"message": {"content": "<think>hm</think>Up to 4 hours to vote [1]."}}]},
            "/chat/completions",
        ),
        ("anthropic", {"content": [{"type": "text", "text": "Up to 4 hours to vote [1]."}]}, "/v1/messages"),
    ],
)
def test_llm_providers_speak_their_protocol(provider, reply, path):
    seen = {}

    def handler(req):
        seen["path"], seen["body"] = req.url.path, json.loads(req.content)
        return httpx.Response(200, json=reply)

    g = LLMGenerator("http://llm", "m", "k", provider, transport=httpx.MockTransport(handler))
    d = g.generate("How many hours to vote?", [numbered()[0][0]])
    assert d.text == "Up to 4 hours to vote." and seen["path"] == path and seen["body"]["model"] == "m"


def test_tidy():
    assert tidy("- Use **bold** and _this_ now") == "Use bold and this now"
    assert tidy("file_name_here stays") == "file_name_here stays"


# ------------------------------------------------------------------ API
@pytest.fixture
def client(rn):
    with local(rn) as c:
        yield c


def local(rn, **kw):
    """A browser on the same computer, which is the only thing that may connect while there are no accounts."""
    return TestClient(create_app(rn), **{"base_url": "http://127.0.0.1:8000", "client": ("127.0.0.1", 5000), **kw})


def test_api_round_trip(client):
    assert (
        client.post(
            "/api/ask", json={"question": "How many hours of paid leave to vote?", "asker": "Priya"}
        ).status_code
        == 200
    )
    body = {"changes": edit("4 hours", "1 hour"), "label": "v2"}
    assert len(client.post("/api/preview", json=body).json()["recalls"]) == 1
    rec = client.post("/api/publish", json=body).json()["recalls"][0]
    assert (
        client.post(f"/api/recalls/{rec['id']}/decision", json={"approve": True, "reviewer": "Sam"}).json()["state"]
        == "approved"
    )
    assert (
        client.post(f"/api/recalls/{rec['id']}/decision", json={"approve": True, "reviewer": "Sam"}).status_code == 409
    )
    assert client.post("/api/recalls/999/decision", json={"approve": True, "reviewer": "Sam"}).status_code == 404
    assert client.get("/api/outbox").json()[0]["recipient"] == "Priya"
    assert client.get("/").status_code == 200 and client.get("/api/stats").json()["approved"] == 1


def test_parallel_requests_do_not_collide(client):
    """The web page loads four endpoints at once; they share one SQLite connection."""
    from concurrent.futures import ThreadPoolExecutor

    for i in range(20):
        client.post("/api/ask", json={"question": f"How many hours of paid leave to vote? {i}"})
    paths = ["/api/answers", "/api/stats", "/api/recalls", "/api/documents"] * 60
    with ThreadPoolExecutor(16) as pool:
        assert {r.status_code for r in pool.map(client.get, paths)} == {200}


def test_api_validates_input(client):
    assert client.post("/api/ask", json={"question": "x"}).status_code == 422
    assert client.post("/api/publish", json={"changes": {}}).status_code == 422
    assert client.get("/api/documents/nope.md").status_code == 404


def test_admin_token_protects_private_endpoints(client, monkeypatch):
    monkeypatch.setenv("RECALL_NOTICE_ADMIN_TOKEN", "s3cret")
    assert client.get("/api/answers").status_code == 401
    assert client.post("/api/publish", json={"changes": {"a.md": "x"}}).status_code == 401
    assert client.get("/api/answers", headers={"authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/healthz").status_code == 200


# ------------------------------------------------------------------ version 0.2: files, open questions, follow-up
def make_docx() -> bytes:
    import io

    from docx import Document

    d = Document()
    d.add_heading("Refunds", 1)
    d.add_paragraph("You can return items within 30 days for a full refund.")
    d.add_paragraph("Gift cards are final", style="List Bullet")
    t = d.add_table(rows=2, cols=2)
    for cell, text in zip([c for r in t.rows for c in r.cells], ["Country", "Shipping days", "Australia", "5"]):
        cell.text = text
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_word_files_keep_headings_lists_and_tables():
    text = to_text("Policy.DOCX", make_docx())
    assert text.splitlines() == [
        "# Refunds",
        "You can return items within 30 days for a full refund.",
        "- Gift cards are final",
        "- Country: Australia; Shipping days: 5",
    ]


def test_pdf_lines_are_joined_and_page_furniture_removed():
    page = [
        "ACME Policy",
        "Annual Leave",
        "You can carry over a maximum of",
        "240 hours each year. Ask your super-",
        "visor first.",
    ]
    lines = drop_running_lines(
        [[*page, f"Page {n}"] if n == 1 else ["ACME Policy", f"Rule {n} text here.", f"Page {n}"] for n in (1, 2, 3)]
    )
    text = unwrap(lines)
    assert "## Annual Leave\nYou can carry over a maximum of 240 hours each year. Ask your supervisor first." in text
    assert "ACME" not in text and "Page" not in text


@pytest.mark.parametrize(
    "name,data", [("a.exe", b"x"), ("a.pdf", b"not a pdf"), ("a.docx", b"PK broken"), ("a.txt", b"  ")]
)
def test_unreadable_files_explain_themselves(name, data):
    with pytest.raises(UnreadableFile, match=name):
        to_text(name, data)


def test_file_names_cannot_escape():
    assert safe_name("../../etc/passwd.txt") == "etc/passwd.txt"
    assert safe_name("C:\\docs\\Leave <new>.docx").endswith("docs/Leave _new_.docx")


def test_unanswered_question_is_answered_when_a_document_covers_it(rn):
    a = rn.ask("What is the wifi password policy?", "Mei")
    assert a["abstained"]
    noise = {"other.md": "# Parking\nThe car park closes at 7 pm on weekdays."}
    assert rn.publish_changes(noise)["recalls"] == []
    r = rn.publish_changes({"it.md": "# Wifi\nThe wifi password policy is to change it every 90 days."})["recalls"]
    assert [(x["answer_id"], x["verdict"]) for x in r] == [(a["id"], "answered")]
    assert "We can now" in r[0]["notice"] and "90 days" in r[0]["notice"]


def test_corrected_answer_is_watched_too(rn):
    rn.ask("How many hours of paid leave to vote?", "Priya")
    r1 = rn.publish(edit("4 hours", "2 hours"), "v2")["recalls"][0]
    rn.decide(r1["id"], True, "Sam")
    new = rn.store.answers()[0]
    assert new["supersedes"] == r1["answer_id"] and "2 hours" in new["answer"] and new["asker"] == "Priya"
    r2 = rn.publish(edit("4 hours", "1 hour"), "v3")["recalls"]
    assert [x["answer_id"] for x in r2] == [new["id"]]


def test_unapproved_correction_is_replaced_by_a_newer_one(rn):
    rn.ask("How many hours of paid leave to vote?", "Priya")
    rn.publish(edit("4 hours", "2 hours"), "v2")
    rn.publish(edit("4 hours", "1 hour"), "v3")
    waiting = rn.store.recalls(state="pending")
    assert len(waiting) == 1 and "1 hour" in waiting[0]["notice"] and rn.stats()["pending"] == 1


def test_audit_file_is_complete_and_safe(rn):
    import csv
    import io

    rn.ask("How many hours of paid leave to vote?", "=HYPERLINK(1)")
    r = rn.publish(edit("4 hours", "2 hours"), "v2")["recalls"][0]
    rn.decide(r["id"], True, "Sam")
    rows = list(csv.DictReader(io.StringIO(rn.audit_csv())))
    assert len(rows) == 2 and rows[0]["person"] == "'=HYPERLINK(1)"
    assert rows[0]["status"] == "recalled" and "4 hours" in rows[0]["sources"] and rows[0]["reviewer"] == "Sam"


def test_old_databases_are_upgraded(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    Store(path).db.close()
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE recalls DROP COLUMN follow_up")
    assert "follow_up" in {r["name"] for r in Store(path)._read("PRAGMA table_info(recalls)")}


def test_upload_and_audit_over_http(client):
    r = client.post("/api/convert?name=Policy.docx", content=make_docx())
    assert r.status_code == 200 and r.json()["name"] == "Policy.docx" and "30 days" in r.json()["text"]
    assert client.post("/api/convert?name=bad.pdf", content=b"nope").status_code == 422
    assert client.get("/api/audit.csv").headers["content-type"].startswith("text/csv")
    assert client.post("/api/demo/start").status_code == 409


def test_command_line_stops_on_an_unreadable_file(tmp_path):
    (tmp_path / "ok.md").write_text("# A\nSome readable text here.")
    assert list(read_folder(str(tmp_path))) == ["ok.md"]
    (tmp_path / "bad.pdf").write_bytes(b"nope")
    with pytest.raises(SystemExit, match="nothing was published"):
        read_folder(str(tmp_path))
