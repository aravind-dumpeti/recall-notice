"""HTTP API and web app.

Set RECALL_NOTICE_ADMIN_TOKEN to require a bearer token on every endpoint that publishes documents,
decides recalls or reads who asked what. Leave it unset only on your own machine or a public demo.
"""

from __future__ import annotations

import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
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
    reviewer: str = Field(min_length=1, max_length=120)
    notice: str | None = Field(default=None, max_length=5000)


def admin(authorization: str = Header(default="")) -> None:
    token = os.environ.get("RECALL_NOTICE_ADMIN_TOKEN", "")
    if token and not secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
        raise HTTPException(401, "admin token required")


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
        yield

    app = FastAPI(
        title="Recall Notice",
        version=__version__,
        lifespan=lifespan,
        description="RAG that takes back its old answers when the documents change.",
    )

    def rn() -> RecallNotice:
        return app.state.rn

    @app.get("/healthz")
    def health():
        return {"ok": True, "rev": rn().store.rev, "version": __version__}

    @app.post("/api/ask")
    def ask(body: Ask):
        try:
            return rn().ask(body.question, body.asker)
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/api/stats")
    def stats():
        return rn().stats()

    @app.get("/api/releases")
    def releases():
        return rn().store.releases()

    @app.get("/api/documents")
    def documents(rev: int | None = None):
        return [{"doc": d, "chars": len(t)} for d, t in rn().store.documents(rev).items()]

    @app.get("/api/documents/{path:path}")
    def document(path: str, rev: int | None = None):
        docs = rn().store.documents(rev)
        if path not in docs:
            raise HTTPException(404, "no such document")
        return {"doc": path, "text": docs[path]}

    @app.get("/api/answers", dependencies=[Depends(admin)])
    def answers():
        return rn().store.answers()

    def check(body: Changes):
        if any(t and len(t) > MAX_DOC for t in body.changes.values()):
            raise HTTPException(413, f"a document is larger than {MAX_DOC} characters")

    @app.post("/api/preview", dependencies=[Depends(admin)])
    def preview(body: Changes):
        """Which past answers would this edit break? Nothing is published."""
        check(body)
        return rn().preview(rn().merged(body.changes))

    @app.post("/api/publish", dependencies=[Depends(admin)])
    def publish(body: Changes):
        check(body)
        return rn().publish_changes(body.changes, body.label)

    @app.get("/api/recalls", dependencies=[Depends(admin)])
    def recalls(rev: int | None = None, state: str | None = None):
        return rn().store.recalls(rev, state)

    @app.post("/api/recalls/{recall_id}/decision", dependencies=[Depends(admin)])
    def decision(recall_id: int, body: Decision):
        try:
            return rn().decide(recall_id, body.approve, body.reviewer, body.notice)
        except KeyError as e:
            raise HTTPException(404, "no such recall") from e
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/api/outbox", dependencies=[Depends(admin)])
    def outbox():
        return rn().store.outbox()

    @app.post("/api/outbox/deliver", dependencies=[Depends(admin)])
    def deliver():
        return rn().deliver()

    @app.get("/api/demo", dependencies=[Depends(admin)])
    def demo_state():
        from .demo import upcoming

        return upcoming(rn())

    @app.post("/api/demo/next", dependencies=[Depends(admin)])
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
