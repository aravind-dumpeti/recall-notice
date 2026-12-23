"""HTTP API and web app. Who may do what is decided in security.py; every route below names the role it needs."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .ingest import MAX_BYTES, UnreadableFile, read_file, safe_name
from .sandbox import Sandboxes
from .security import (
    COOKIE,
    DEMO_TEXT,
    SESSION_HOURS,
    Accounts,
    Guard,
    Limiter,
    User,
    hostname,
    identify,
    ip_of,
    is_loopback,
    is_open,
    visitor,
)
from .service import RecallNotice

WEB = Path(__file__).with_name("web")
MAX_DOC = 400_000


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    asker: str = Field(default="anonymous", max_length=120)


class Changes(BaseModel):
    """Paths mapped to their new text. Use null to delete a document."""

    changes: dict[str, str | None] = Field(min_length=1, max_length=500)
    label: str = Field(default="", max_length=120)


class Decision(BaseModel):
    approve: bool
    reviewer: str = Field(default="Reviewer", min_length=1, max_length=120)
    notice: str | None = Field(default=None, max_length=5000)


class Login(BaseModel):
    name: str = Field(max_length=120)
    password: str = Field(max_length=200)


class NewPassword(BaseModel):
    current: str = Field(max_length=200)
    new: str = Field(max_length=200)


class NewUser(BaseModel):
    name: str = Field(max_length=120)
    role: str = Field(default="staff", max_length=20)
    password: str = Field(max_length=200)


class ChangeUser(BaseModel):
    name: str = Field(max_length=120)
    role: str | None = Field(default=None, max_length=20)
    password: str | None = Field(default=None, max_length=200)


class Person(BaseModel):
    name: str = Field(min_length=1, max_length=120)


@contextmanager
def explain():
    """Turn a rule we broke into a readable message for the person who asked."""
    try:
        yield
    except KeyError as e:
        raise HTTPException(404, "there is no account with that name") from e
    except ValueError as e:
        text = str(e)
        raise HTTPException(400, text[0].upper() + text[1:] + ("" if text.endswith(".") else ".")) from e


def create_app(app_service: RecallNotice | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app_service is not None:
            app.state.rn = app_service
        else:
            app.state.rn = RecallNotice(os.environ.get("RECALL_NOTICE_DB", "var/recall.db"))
            if app.state.rn.store.rev == 0 and os.environ.get("RECALL_NOTICE_DEMO", "") == "1":
                from .demo import seed

                seed(app.state.rn)
        app.state.accounts = Accounts(app.state.rn.store)
        app.state.sandboxes = Sandboxes(app.state.rn)
        if is_open():
            app.state.sandboxes.warm()
        yield

    docs = os.environ.get("RECALL_NOTICE_DOCS", "") == "1"
    app = FastAPI(
        title="Recall Notice",
        version=__version__,
        lifespan=lifespan,
        description="RAG that takes back its old answers when the documents change.",
        docs_url=None,  # the bundled docs page loads scripts from another site
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.add_middleware(Guard, page=WEB / "index.html")
    limiter = Limiter()

    def rn() -> RecallNotice:
        if is_open() and not accounts().exist():
            with explain():
                return app.state.sandboxes.get(visitor.get())
        return app.state.rn

    def accounts() -> Accounts:
        return app.state.accounts

    def spend(what: str, each: int, u: User, request: Request) -> None:
        """Limit how often one person may do something, and in the public demo everybody together."""
        if u.via == "open":
            limiter.spend(f"{what} {visitor.get()}", each, 60)
            limiter.spend(f"{what} everyone", each * 3, 60)
        else:
            limiter.spend(f"{what} {u.name} {ip_of(request)}", each, 60)

    def need(role: str):
        def check(request: Request) -> User:
            user = identify(request, accounts())
            if user.must_change:
                raise HTTPException(403, "choose your own password first")
            if not user.can(role):
                raise HTTPException(403, f"only a {role} can do this")
            return user

        return check

    staff, reviewer, admin = Depends(need("staff")), Depends(need("reviewer")), Depends(need("admin"))

    @app.exception_handler(httpx.HTTPError)
    async def upstream(request: Request, e: httpx.HTTPError):
        return JSONResponse({"detail": "The connected AI model or webhook did not respond properly."}, 502)

    # ------------------------------------------------------------------ signing in
    @app.get("/api/me")
    def me(request: Request):
        try:
            u = identify(request, accounts())
        except HTTPException as e:
            if e.status_code == 401:
                return {"name": None, "accounts": accounts().exist()}
            raise
        return {
            "name": u.name,
            "role": u.role,
            "via": u.via,
            "must_change": u.must_change,
            "accounts": accounts().exist(),
        }

    @app.post("/api/login")
    def login(body: Login, request: Request, response: Response):
        ip, who = ip_of(request), body.name.lower().strip()
        https = request.url.scheme == "https"
        if not https and not (is_loopback(ip) and is_loopback(hostname(request.headers.get("host", "")))):
            raise HTTPException(
                403, "Signing in from another computer needs https, or your password could be read on the way."
            )
        window = 15 * 60
        if (
            limiter.full(f"name {who} {ip}", 5, window)
            or limiter.full(f"name {who}", 50, window)
            or limiter.full(f"ip {ip}", 30, window)
        ):
            raise HTTPException(429, "Too many wrong passwords. Wait 15 minutes and try again.")
        for key in (f"name {who} {ip}", f"name {who}", f"ip {ip}"):  # counted first, so parallel guesses cannot slip by
            limiter.add(key)
        name = accounts().verify(body.name, body.password)
        if name is None:
            accounts().log(body.name, "sign-in failed", ip=ip)
            raise HTTPException(401, "That name and password don't match.")
        limiter.forget(f"name {who} {ip}")
        accounts().log(name, "signed in", ip=ip)
        response.set_cookie(
            COOKIE,
            accounts().start_session(name),
            max_age=SESSION_HOURS * 3600,
            httponly=True,
            samesite="strict",
            secure=https,
        )
        return {"ok": True}

    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        accounts().end_session(request.cookies.get(COOKIE, ""))
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.post("/api/password")
    def password(body: NewPassword, request: Request, response: Response):
        u = identify(request, accounts())
        if u.via != "session":
            raise HTTPException(409, "there is no account to change")
        limiter.spend(f"password {u.name}", 10, 15 * 60)
        if accounts().verify(u.name, body.current) is None:
            raise HTTPException(400, "Your current password is not right.")
        if body.new == body.current:
            raise HTTPException(400, "Choose a password that is different from the current one.")
        with explain():
            accounts().set_password(u.name, body.new)
        accounts().log(u.name, "changed own password", ip=ip_of(request))
        https = request.url.scheme == "https"
        response.set_cookie(
            COOKIE,
            accounts().start_session(u.name),
            max_age=SESSION_HOURS * 3600,
            httponly=True,
            samesite="strict",
            secure=https,
        )
        return {"ok": True}

    # ------------------------------------------------------------------ people
    @app.get("/api/users", dependencies=[admin])
    def users():
        return accounts().all()

    @app.post("/api/users")
    def add_user(body: NewUser, request: Request, u: User = admin):
        with explain():
            # someone else picked this password, so its owner has to replace it. The first admin picked their own.
            accounts().add(body.name, body.role, body.password, must_change=accounts().exist())
        accounts().log(u.name, f"added {body.role}", body.name, ip_of(request))
        return {"ok": True}

    @app.post("/api/users/change")
    def change_user(body: ChangeUser, request: Request, u: User = admin):
        with explain():
            if body.role:
                accounts().set_role(body.name, body.role)
                accounts().log(u.name, f"made {body.role}", body.name, ip_of(request))
            if body.password:
                accounts().set_password(body.name, body.password, must_change=True)
                accounts().log(u.name, "reset a password", body.name, ip_of(request))
        return {"ok": True}

    @app.post("/api/users/remove")
    def remove_user(body: Person, request: Request, u: User = admin):
        with explain():
            accounts().remove(body.name)
        accounts().log(u.name, "removed an account", body.name, ip_of(request))
        return {"ok": True}

    @app.get("/api/events", dependencies=[admin])
    def events():
        return accounts().events()

    @app.post("/api/erase")
    def erase(body: Person, request: Request, u: User = admin):
        n = rn().store.erase(asker=body.name)
        accounts().log(u.name, "erased a person's answers", f"{n} answers", ip_of(request))
        return {"erased": n}

    @app.get("/healthz")
    def health():
        return {"ok": True, "version": __version__}

    @app.post("/api/ask")
    def ask(body: Ask, request: Request, u: User = staff):
        spend("ask", 30, u, request)
        try:
            # with accounts on, nobody can ask in someone else's name
            return rn().ask(body.question, u.name if u.via == "session" else body.asker)
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/api/stats")
    def stats(u: User = staff):
        full = rn().stats()
        return full if u.can("reviewer") else {k: full[k] for k in ("rev", "sends_out")}

    @app.get("/api/releases", dependencies=[reviewer])
    def releases():
        return rn().store.releases()

    @app.get("/api/documents", dependencies=[reviewer])
    def documents(rev: int | None = None):
        return [{"doc": d, "chars": len(t)} for d, t in rn().store.documents(rev).items()]

    @app.get("/api/documents/{path:path}", dependencies=[reviewer])
    def document(path: str, rev: int | None = None):
        docs = rn().store.documents(rev)
        if path not in docs:
            raise HTTPException(404, "no such document")
        return {"doc": path, "text": docs[path]}

    @app.post("/api/convert")
    async def convert(request: Request, name: str = Query(max_length=300), u: User = reviewer):
        """Read one uploaded file (raw request body) and return its text. Nothing is stored."""
        spend("upload", 10 if u.via == "open" else 120, u, request)
        data = bytearray()
        async for part in request.stream():
            data += part
            if len(data) > MAX_BYTES:
                raise HTTPException(413, f"{name}: larger than {MAX_BYTES // 1_000_000} MB. Split it and try again.")
        try:
            text = await run_in_threadpool(read_file, name, bytes(data))
        except UnreadableFile as e:
            raise HTTPException(422, str(e)) from e
        if u.via == "open" and len(text) > DEMO_TEXT:
            raise HTTPException(413, f"{name}: too long for this demo. Try a shorter file, or run the app yourself.")
        if len(text) > MAX_DOC:
            raise HTTPException(413, f"{name}: more than {MAX_DOC:,} characters of text. Split it and try again.")
        return {"name": safe_name(name), "text": text}

    @app.get("/api/audit.csv")
    def audit(request: Request, u: User = reviewer):
        accounts().log(u.name, "downloaded the full record", ip=ip_of(request))
        return Response(
            rn().audit_csv(),
            media_type="text/csv; charset=utf-8",
            headers={"content-disposition": 'attachment; filename="recall-notice-audit.csv"'},
        )

    @app.get("/api/answers")
    def answers(u: User = staff):
        return [a for a in rn().store.answers() if u.can("reviewer") or a["asker"].lower() == u.name.lower()]

    def check(body: Changes, u: User, request: Request):
        if u.via == "open":
            spend("publish", 10, u, request)
            if sum(len(t) for t in rn().merged(body.changes).values()) > DEMO_TEXT * 2:
                raise HTTPException(413, "That is too much text for this demo. Remove a document first.")
        if any(t and len(t) > MAX_DOC for t in body.changes.values()):
            raise HTTPException(413, f"a document is larger than {MAX_DOC} characters")

    @app.post("/api/preview")
    def preview(body: Changes, request: Request, u: User = reviewer):
        """Which past answers would this edit break? Nothing is published."""
        check(body, u, request)
        return rn().preview(rn().merged(body.changes))

    @app.post("/api/publish")
    def publish(body: Changes, request: Request, u: User = reviewer):
        check(body, u, request)
        accounts().log(u.name, "published", ", ".join(body.changes), ip_of(request))
        return rn().publish_changes(body.changes, body.label)

    @app.get("/api/recalls")
    def recalls(rev: int | None = None, state: str | None = None, u: User = staff):
        rows = rn().store.recalls(rev, state)
        if u.can("reviewer"):
            return rows
        return [r for r in rows if r["state"] == "approved" and r["asker"].lower() == u.name.lower()]

    @app.post("/api/recalls/{recall_id}/decision")
    def decision(recall_id: int, body: Decision, request: Request, u: User = reviewer):
        who = u.name if u.via == "session" else body.reviewer
        try:
            done = rn().decide(recall_id, body.approve, who, body.notice)
            accounts().log(
                who,
                "approved a correction" if body.approve else "rejected a correction",
                f"#{recall_id}",
                ip_of(request),
            )
            return done
        except KeyError as e:
            raise HTTPException(404, "no such recall") from e
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/api/outbox", dependencies=[reviewer])
    def outbox():
        return rn().store.outbox()

    @app.post("/api/outbox/deliver")
    def deliver(request: Request, u: User = reviewer):
        with explain():
            done = rn().deliver()
        accounts().log(u.name, "sent messages", f"{done['sent']} sent", ip_of(request))
        return done

    @app.get("/api/demo", dependencies=[reviewer])
    def demo_state():
        from .demo import upcoming

        return upcoming(rn())

    @app.post("/api/demo/start", dependencies=[reviewer])
    def demo_start():
        from .demo import seed

        if rn().store.rev:
            raise HTTPException(409, "documents are already loaded; start with an empty database to use the demo")
        seed(rn())
        return {"ok": True}

    @app.post("/api/demo/next", dependencies=[reviewer])
    def demo_next():
        from .demo import advance

        try:
            return advance(rn())
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    app.mount("/fonts", StaticFiles(directory=WEB / "fonts"), name="fonts")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(WEB / "index.html")

    return app


app = create_app()
