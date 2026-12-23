"""Each test is an attack that must fail, or a promise about personal data that must hold."""

import io
import os
import sqlite3
import stat
import sys
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from recall_notice import cli, ingest
from recall_notice.api import create_app
from recall_notice.ingest import UnreadableFile, read_file
from recall_notice.models import HashEmbedder, OverlapReranker
from recall_notice.security import Accounts, check_password, hash_password
from recall_notice.service import RecallNotice
from recall_notice.store import Store

DOC = "# Leave\nYou can receive up to 4 hours of paid leave to vote."
PW = "violet-tractor-9-lamp"
ASK = {"question": "How many hours of paid leave to vote?"}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in [k for k in os.environ if k.startswith("RECALL_NOTICE_") and k != "RECALL_NOTICE_MODELS"]:
        monkeypatch.delenv(k)


@pytest.fixture
def app():
    rn = RecallNotice(embedder=HashEmbedder(), reranker=OverlapReranker())
    rn.publish({"leave.md": DOC}, "v1")
    a = create_app(rn)
    with TestClient(a):  # runs the startup code
        yield a


def browser(app, base="http://127.0.0.1:8000", ip="127.0.0.1"):
    return TestClient(app, base_url=base, client=(ip, 5000))


def sign_in(app, name, role):
    app.state.accounts.exist() or app.state.accounts.add("Root", "admin", PW)
    app.state.accounts.add(name, role, PW)
    c = browser(app)
    assert c.post("/api/login", json={"name": name, "password": PW}).status_code == 200
    return c


# ------------------------------------------------------------------ before there are accounts
def test_without_accounts_only_this_computer_gets_in(app):
    assert browser(app).get("/api/answers").status_code == 200
    assert browser(app, "http://192.168.1.5:8000", "192.168.1.9").get("/api/answers").status_code == 403
    # a website that points its own name at 127.0.0.1 (DNS rebinding)
    assert browser(app, "http://evil.example:8000").get("/api/answers").status_code == 403
    # a tunnel or proxy on this computer that rewrites the address
    assert browser(app).get("/api/answers", headers={"x-forwarded-for": "203.0.113.9"}).status_code == 403


def visit(app, who):
    c = browser(app, "https://demo.example", "203.0.113.9")
    c.headers["x-recall-notice-visitor"] = who * 32
    return c


def test_demo_visitors_cannot_see_or_change_each_others_work(app, monkeypatch):
    monkeypatch.setenv("RECALL_NOTICE_OPEN", "1")
    a, b = visit(app, "a"), visit(app, "b")
    before = b.get("/api/answers").json()
    a.post("/api/ask", json={"question": "How long is the zebrafish break?"})
    assert a.post("/api/demo/next").json()["recalls"]
    assert "zebrafish" in a.get("/api/answers").text
    assert b.get("/api/answers").json() == before and b.get("/api/demo").json()["next"] is True
    assert app.state.rn.store.answers() == []  # and the server's own database is untouched
    assert app.state.accounts.events() == []


def test_public_demo_cannot_be_taken_over(app, monkeypatch):
    monkeypatch.setenv("RECALL_NOTICE_OPEN", "1")
    c = visit(app, "a")
    assert c.post("/api/users", json={"name": "Mallory", "role": "admin", "password": PW}).status_code == 403
    assert c.get("/api/events").status_code == 403
    assert browser(app).get("/api/answers").status_code == 400  # no visitor id
    assert c.post("/api/publish", json={"changes": {"big.md": "word " * 30_000}}).status_code == 413
    assert c.post("/api/convert?name=a.txt", content=b"x" * 2_100_000).status_code == 413
    assert "too long for this demo" in c.post("/api/convert?name=a.txt", content=b"a b c " * 20_000).text


def test_demo_copies_are_limited_and_expire(app, monkeypatch):
    from recall_notice import sandbox

    monkeypatch.setattr(sandbox, "MOST", 2)
    s = app.state.sandboxes
    first = s.get("a" * 32)
    s.get("b" * 32), s.get("c" * 32)
    assert len(s.live) == 2 and s.get("c" * 32) is not s.get("b" * 32)
    assert s.get("a" * 32) is not first
    now = sandbox.time.monotonic()
    monkeypatch.setattr(sandbox.time, "monotonic", lambda: now + 4000)
    s.get("d" * 32)
    assert list(s.live) == ["d" * 32]


def test_a_real_server_ignores_the_demo_setting(app, monkeypatch):
    app.state.accounts.add("Root", "admin", PW)
    monkeypatch.setenv("RECALL_NOTICE_OPEN", "1")
    assert visit(app, "a").get("/api/answers").status_code == 401


@pytest.mark.parametrize(
    "headers", [{"origin": "https://evil.example"}, {"sec-fetch-site": "cross-site"}, {"origin": "null"}]
)
def test_requests_from_other_websites_are_blocked(app, headers):
    assert browser(app).post("/api/outbox/deliver", headers=headers).status_code == 403
    assert browser(app).post("/api/outbox/deliver", headers={"origin": "http://127.0.0.1:8000"}).status_code == 200


# ------------------------------------------------------------------ signing in
def test_every_route_needs_a_sign_in_once_an_account_exists(app):
    app.state.accounts.add("Root", "admin", PW)
    c, free = browser(app), {"/", "/healthz", "/api/me", "/api/login", "/api/logout", "/fonts"}
    checked = 0
    for r in all_routes(app):
        if r.path in free:
            continue
        for method in r.methods - {"HEAD"}:
            path = r.path.replace("{path:path}", "leave.md").replace("{recall_id}", "1")
            body = {
                "name": "x",
                "question": "abc",
                "changes": {"a": "b"},
                "approve": True,
                "password": PW,
                "current": "x",
                "new": "y",
            }
            got = c.request(method, path + "?name=a.txt", json=body if method == "POST" else None)
            assert got.status_code == 401, (method, path, got.status_code)
            checked += 1
    assert checked >= 20


def all_routes(app):
    from fastapi.routing import APIRoute

    return [r for r in app.routes if isinstance(r, APIRoute)]


def test_staff_see_only_their_own_answers_and_change_nothing(app):
    sam, mei = sign_in(app, "Sam", "staff"), sign_in(app, "Mei", "staff")
    got = sam.post("/api/ask", json={**ASK, "asker": "Mei"}).json()
    assert got["asker"] == "Sam"  # no asking in someone else's name
    assert len(sam.get("/api/answers").json()) == 1 and mei.get("/api/answers").json() == []
    for path in (
        "/api/documents",
        "/api/documents/leave.md",
        "/api/audit.csv",
        "/api/outbox",
        "/api/users",
        "/api/events",
    ):
        assert sam.get(path).status_code == 403, path
    assert sam.post("/api/publish", json={"changes": {"leave.md": None}}).status_code == 403
    assert set(sam.get("/api/stats").json()) == {"rev", "sends_out"}


def test_staff_see_a_correction_only_after_approval(app):
    sam, rev = sign_in(app, "Sam", "staff"), sign_in(app, "Rita", "reviewer")
    sam.post("/api/ask", json=ASK)
    r = rev.post("/api/publish", json={"changes": {"leave.md": DOC.replace("4", "2")}}).json()["recalls"][0]
    assert sam.get("/api/recalls").json() == []
    assert (
        rev.post(f"/api/recalls/{r['id']}/decision", json={"approve": True, "reviewer": "Somebody else"}).status_code
        == 200
    )
    assert sam.get("/api/recalls").json()[0]["reviewer"] == "Rita"  # the signed-in name, not the claimed one


def test_reviewers_cannot_manage_people(app):
    rita = sign_in(app, "Rita", "reviewer")
    assert rita.post("/api/users/change", json={"name": "Rita", "role": "admin"}).status_code == 403
    assert rita.post("/api/erase", json={"name": "Sam"}).status_code == 403


def test_password_guessing_is_slowed_down(app):
    app.state.accounts.add("Root", "admin", PW)
    c = browser(app)
    codes = [c.post("/api/login", json={"name": "Root", "password": f"guess {i}"}).status_code for i in range(6)]
    assert codes == [401] * 5 + [429]
    assert c.post("/api/login", json={"name": "Root", "password": PW}).status_code == 429


def test_passwords_are_not_sent_in_the_clear(app):
    app.state.accounts.add("Root", "admin", PW)
    body = {"name": "Root", "password": PW}
    assert browser(app, "http://office.example", "10.0.0.7").post("/api/login", json=body).status_code == 403
    r = browser(app, "https://office.example", "10.0.0.7").post("/api/login", json=body)
    cookie = r.headers["set-cookie"].lower()
    assert r.status_code == 200 and all(x in cookie for x in ("httponly", "secure", "samesite=strict"))
    assert "max-age" in r.headers["strict-transport-security"]


def test_first_password_must_be_replaced(app):
    root = sign_in(app, "Boss", "admin")
    root.post("/api/users", json={"name": "Sam", "role": "staff", "password": PW})
    sam = browser(app)
    sam.post("/api/login", json={"name": "Sam", "password": PW})
    assert sam.get("/api/answers").status_code == 403
    assert sam.post("/api/password", json={"current": PW, "new": "short"}).status_code == 400
    assert sam.post("/api/password", json={"current": PW, "new": "copper-window-31-tea"}).status_code == 200
    assert sam.get("/api/answers").status_code == 200


def test_sessions_end(app, monkeypatch):
    sam = sign_in(app, "Sam", "staff")
    stolen = dict(sam.cookies)
    sam.post("/api/logout")
    assert (
        TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 1), cookies=stolen)
        .get("/api/answers")
        .status_code
        == 401
    )
    mei = sign_in(app, "Mei", "staff")
    app.state.accounts.remove("Mei")
    assert mei.get("/api/answers").status_code == 401
    ann = sign_in(app, "Ann", "staff")
    now = time.time()
    monkeypatch.setattr("recall_notice.security.time.time", lambda: now + 3 * 3600)
    assert ann.get("/api/answers").status_code == 401  # left alone for three hours


def test_the_last_admin_cannot_be_lost(app):
    a = app.state.accounts
    with pytest.raises(ValueError):
        a.add("Sam", "staff", PW)  # the first account has to be an admin
    a.add("Root", "admin", PW)
    for attempt in (lambda: a.remove("root"), lambda: a.set_role("Root", "staff")):
        with pytest.raises(ValueError):
            attempt()
    with pytest.raises(ValueError):
        a.add("ROOT", "staff", PW)  # same name, different capitals


def test_api_token(app, monkeypatch):
    monkeypatch.setenv("RECALL_NOTICE_ADMIN_TOKEN", "s3cret")
    c = browser(app)
    assert c.get("/api/answers").status_code == 401
    assert c.get("/api/answers", headers={"authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/api/answers", headers={"authorization": "Bearer s3cret"}).status_code == 200


# ------------------------------------------------------------------ what is stored
def test_nothing_secret_is_readable_in_the_database(tmp_path):
    a = Accounts(Store(tmp_path / "x" / "a.db"))
    a.add("Root", "admin", PW)
    token = a.start_session("Root")
    raw = (tmp_path / "x" / "a.db").read_bytes()
    assert PW.encode() not in raw and token.encode() not in raw
    h = hash_password(PW)
    assert check_password(PW, h) and not check_password(PW + "x", h) and h != hash_password(PW)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such permission bits")
def test_other_accounts_on_the_computer_cannot_open_the_database(tmp_path):
    old = tmp_path / "old.db"
    sqlite3.connect(old).close()
    old.touch()
    old.chmod(0o644)
    Store(old)
    assert stat.S_IMODE(old.stat().st_mode) == 0o600


def test_erasing_a_person_leaves_no_trace_in_the_file(tmp_path):
    rn = RecallNotice(tmp_path / "a.db", embedder=HashEmbedder(), reranker=OverlapReranker())
    rn.publish({"leave.md": DOC})
    rn.ask("How many paid hours to vote? My case is zebrafish", "Priya Example")
    rn.ask("How many hours of paid leave to vote?", "Sam")
    for r in rn.publish({"leave.md": DOC.replace("4", "2")})["recalls"]:
        rn.decide(r["id"], True, "Rita")
    Accounts(rn.store).log("Priya Example", "signed in", ip="10.1.2.3")
    assert rn.store.erase(asker="priya example") >= 1
    raw = (tmp_path / "a.db").read_bytes()
    assert b"zebrafish" not in raw and b"Priya" not in raw and b"10.1.2.3" not in raw
    assert {a["asker"] for a in rn.store.answers()} == {"Sam"}
    assert rn.ask("How many hours of paid leave to vote?", "Sam")["evidence"]


def test_old_answers_can_be_erased(tmp_path):
    rn = RecallNotice(tmp_path / "a.db", embedder=HashEmbedder(), reranker=OverlapReranker())
    rn.publish({"leave.md": DOC})
    rn.ask("How many hours of paid leave to vote?", "Old")
    rn.store.db.execute("UPDATE answers SET created=0")
    rn.store.db.commit()
    rn.ask("How many hours of paid leave to vote?", "New")
    assert cli.main(["--db", str(tmp_path / "a.db"), "erase", "--older-than", "30"]) == 0
    assert [a["asker"] for a in rn.store.answers()] == ["New"]


def test_activity_is_recorded_without_the_question(app):
    boss = sign_in(app, "Boss", "admin")
    boss.post("/api/ask", json={"question": "Do I get leave for my zebrafish?"})
    boss.get("/api/audit.csv")
    boss.post("/api/publish", json={"changes": {"new.md": "Something else entirely here."}})
    log = boss.get("/api/events").json()
    assert {"signed in", "downloaded the full record", "published"} <= {x["what"] for x in log}
    assert "zebrafish" not in str(log) and PW not in str(log)


# ------------------------------------------------------------------ hostile files and oversized requests
def word_file(xml: bytes) -> bytes:
    from docx import Document

    src, out = io.BytesIO(), io.BytesIO()
    Document().save(src)
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as b:
        for n in a.namelist():
            b.writestr(n, xml if n == "word/document.xml" else a.read(n))
    return out.getvalue()


NS = b'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
PARA = b"<w:p><w:r><w:t>one two three %s</w:t></w:r></w:p>"


def test_a_small_file_that_unpacks_to_gigabytes_is_refused():
    bomb = word_file(b"<w:document " + NS + b"><w:body>" + PARA * 1_200_000 + b"</w:body></w:document>")
    assert len(bomb) < 1_000_000
    with pytest.raises(UnreadableFile, match="bomb.docx: it unpacks"):
        read_file("bomb.docx", bomb)


def test_a_word_file_cannot_read_files_on_the_server(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET")
    head = b'<!DOCTYPE x [<!ENTITY e SYSTEM "file://%s">]>' % str(secret).encode()
    xml = head + b"<w:document " + NS + b"><w:body>" + PARA % b"&e;" + b"</w:body></w:document>"
    try:
        assert "TOPSECRET" not in read_file("x.docx", word_file(xml))
    except UnreadableFile:
        pass


def test_reading_a_file_has_a_time_limit(monkeypatch):
    monkeypatch.setattr(ingest, "READ_SECONDS", 0.001)
    with pytest.raises(UnreadableFile, match="too long"):
        read_file("a.pdf", b"%PDF-1.4")


def test_oversized_requests_are_refused(app):
    c = browser(app)
    assert c.post("/api/ask", content=b"x" * 100_000).status_code == 413
    assert c.post("/api/ask", content=(b"x" * 10_000 for _ in range(10))).status_code == 413  # no length given
    assert c.post("/api/publish", content=b"x" * 26_000_000).status_code == 413


def test_asking_is_rate_limited(app):
    c = browser(app)
    assert [c.post("/api/ask", json=ASK).status_code for _ in range(31)] == [200] * 30 + [429]


# ------------------------------------------------------------------ the page and the way out
def test_page_only_runs_its_own_script(app):
    r = browser(app).get("/")
    csp = r.headers["content-security-policy"]
    assert "unsafe" not in csp and "script-src 'sha256-" in csp and "frame-ancestors 'none'" in csp
    assert r.headers["x-content-type-options"] == "nosniff" and "onclick=" not in r.text and "style=" not in r.text
    assert browser(app).get("/docs").status_code == 404
    assert browser(app).get("/api/answers").headers["cache-control"] == "no-store"


def test_messages_only_leave_over_https_and_can_be_signed(app, monkeypatch):
    rn, sent = app.state.rn, []
    rn.ask("How many hours of paid leave to vote?", "Sam")
    for r in rn.publish({"leave.md": DOC.replace("4", "2")})["recalls"]:
        rn.decide(r["id"], True, "Rita")
    monkeypatch.setenv("RECALL_NOTICE_WEBHOOK", "http://hooks.example/x")
    assert browser(app).post("/api/outbox/deliver").status_code == 400

    class Ok:
        def raise_for_status(self): ...

    monkeypatch.setenv("RECALL_NOTICE_WEBHOOK", "https://hooks.example/x")
    monkeypatch.setenv("RECALL_NOTICE_WEBHOOK_SECRET", "k")
    monkeypatch.setattr("recall_notice.service.httpx.post", lambda url, **kw: sent.append(kw) or Ok())
    assert browser(app).post("/api/outbox/deliver").json()["sent"] == 1
    assert len(sent[0]["headers"]["x-recall-notice-signature"]) == 64


def test_server_will_not_open_to_the_network_without_accounts(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **kw: started.append(kw))
    db = str(tmp_path / "a.db")
    with pytest.raises(SystemExit, match="Create an admin first"):
        cli.main(["--db", db, "serve", "--host", "0.0.0.0"])
    monkeypatch.setattr("getpass.getpass", lambda _: PW)
    assert cli.main(["--db", db, "user", "add", "Root", "--role", "admin"]) == 0
    cli.main(["--db", db, "serve", "--host", "0.0.0.0"])
    assert len(started) == 1
