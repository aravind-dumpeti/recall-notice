"""Who may do what: accounts, sessions, request limits and the browser-facing protections.

The server runs in one of three modes, decided fresh for every request:

* accounts   at least one account (or an API token) exists. Everybody has to sign in.
* local      no accounts. Only this computer may connect, and only by a loopback address.
* open       RECALL_NOTICE_OPEN=1 and no accounts. A public demo with no private data in it.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import os
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import HTTPException, Request
from starlette.responses import JSONResponse

visitor: ContextVar[str] = ContextVar("visitor", default="")  # which demo sandbox a request belongs to
ROLES = ("staff", "reviewer", "admin")  # each one can do everything the one before it can
COOKIE = "recall_notice_session"
SESSION_HOURS, IDLE_HOURS = 12, 2
MIN_PASSWORD = 12
N, R, P = 2**15, 8, 3  # scrypt cost, from the OWASP password storage guide
MAX_JSON, MAX_DOCUMENTS = 64_000, 25_000_000
DEMO_FILE, DEMO_TEXT = 2_000_000, 20_000  # a free demo server has a tenth of a processor
_NAME = re.compile(r"[\w][\w .@+'-]{0,118}[\w]")


# ------------------------------------------------------------------ passwords
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=N, r=R, p=P, maxmem=2**27)
    return f"scrypt${N}${R}${P}${salt.hex()}${key.hex()}"


def check_password(password: str, stored: str) -> bool:
    _, n, r, p, salt, key = stored.split("$")
    got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), maxmem=2**27)
    return secrets.compare_digest(got, bytes.fromhex(key))


def acceptable(password: str, name: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"use a password of at least {MIN_PASSWORD} characters. A few random words work well")
    if len(password) > 200:
        raise ValueError("use a password of at most 200 characters")
    if len(set(password.lower())) < 5 or name.lower() in password.lower() or "password" in password.lower():
        raise ValueError("that password is too easy to guess")


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@dataclass(frozen=True)
class User:
    name: str
    role: str
    via: str = "session"  # session | token | local | open
    must_change: bool = False

    def can(self, role: str) -> bool:
        return ROLES.index(self.role) >= ROLES.index(role)


class Accounts:
    """Accounts, sessions and the activity log. Lives in the same database as the answers."""

    def __init__(self, store):
        self.store = store
        self._dummy = hash_password(secrets.token_hex(16))

    def exist(self) -> bool:
        return bool(self.store._read("SELECT 1 FROM users LIMIT 1"))

    def all(self) -> list[dict]:
        return [dict(r) for r in self.store._read("SELECT name, role, created, must_change FROM users ORDER BY name")]

    def _get(self, name: str) -> dict:
        rows = self.store._read("SELECT * FROM users WHERE name=?", (name,))
        if not rows:
            raise KeyError(name)
        return dict(rows[0])

    def _keep_an_admin(self, name: str) -> None:
        others = self.store._read("SELECT 1 FROM users WHERE role='admin' AND name<>?", (name,))
        if self._get(name)["role"] == "admin" and not others:
            raise ValueError("this is the only admin. Make someone else an admin first")

    def add(self, name: str, role: str, password: str, must_change: bool = False) -> None:
        name = " ".join(name.split())
        if not _NAME.fullmatch(name):
            raise ValueError("use letters, numbers, spaces or an email address for the name")
        if role not in ROLES:
            raise ValueError(f"the role must be one of: {', '.join(ROLES)}")
        acceptable(password, name)
        hashed = hash_password(password)
        with self.store.lock, self.store.db:
            if not self.exist() and role != "admin":
                raise ValueError("the first account has to be an admin")
            if self.store._read("SELECT 1 FROM users WHERE name=?", (name,)):
                raise ValueError("there is already an account with that name")
            self.store.db.execute(
                "INSERT INTO users(name,role,password,must_change,created) VALUES(?,?,?,?,?)",
                (name, role, hashed, int(must_change), time.time()),
            )

    def set_role(self, name: str, role: str) -> None:
        if role not in ROLES:
            raise ValueError(f"the role must be one of: {', '.join(ROLES)}")
        with self.store.lock, self.store.db:
            if role != "admin":
                self._keep_an_admin(name)
            self._get(name)
            self.store.db.execute("UPDATE users SET role=? WHERE name=?", (role, name))

    def set_password(self, name: str, password: str, must_change: bool = False) -> None:
        """Changing a password signs that person out everywhere."""
        acceptable(password, name)
        hashed = hash_password(password)
        with self.store.lock, self.store.db:
            self._get(name)
            self.store.db.execute(
                "UPDATE users SET password=?, must_change=? WHERE name=?", (hashed, int(must_change), name)
            )
            self.store.db.execute("DELETE FROM sessions WHERE name=?", (name,))

    def remove(self, name: str) -> None:
        with self.store.lock, self.store.db:
            self._keep_an_admin(name)
            self.store.db.execute("DELETE FROM sessions WHERE name=?", (name,))
            self.store.db.execute("DELETE FROM users WHERE name=?", (name,))

    def verify(self, name: str, password: str) -> str | None:
        """The account's name if the password is right. Takes the same time for a name that does not exist."""
        rows = self.store._read("SELECT name, password FROM users WHERE name=?", (" ".join(name.split()),))
        ok = check_password(password, rows[0]["password"] if rows else self._dummy)
        return rows[0]["name"] if rows and ok else None

    # -------------------------------------------------------------- sessions: only a hash of the cookie is stored
    def start_session(self, name: str) -> str:
        token, now = secrets.token_urlsafe(32), time.time()
        with self.store.lock, self.store.db:
            self.store.db.execute("DELETE FROM sessions WHERE expires<? OR seen<?", (now, now - IDLE_HOURS * 3600))
            self.store.db.execute(
                "INSERT INTO sessions VALUES(?,?,?,?)", (_digest(token), name, now + SESSION_HOURS * 3600, now)
            )
        return token

    def session_user(self, token: str) -> User | None:
        now = time.time()
        rows = self.store._read(
            "SELECT u.name, u.role, u.must_change, s.seen FROM sessions s JOIN users u ON u.name=s.name "
            "WHERE s.id=? AND s.expires>? AND s.seen>?",
            (_digest(token), now, now - IDLE_HOURS * 3600),
        )
        if not rows:
            return None
        if now - rows[0]["seen"] > 60:
            with self.store.lock, self.store.db:
                self.store.db.execute("UPDATE sessions SET seen=? WHERE id=?", (now, _digest(token)))
        return User(rows[0]["name"], rows[0]["role"], must_change=bool(rows[0]["must_change"]))

    def end_session(self, token: str) -> None:
        with self.store.lock, self.store.db:
            self.store.db.execute("DELETE FROM sessions WHERE id=?", (_digest(token),))

    # -------------------------------------------------------------- activity log: never holds questions or passwords
    def log(self, who: str, what: str, detail: str = "", ip: str = "") -> None:
        if is_open() and not self.exist():
            return  # a public demo keeps nothing about its visitors
        with self.store.lock, self.store.db:
            self.store.db.execute(
                "INSERT INTO events(at,who,what,detail,ip) VALUES(?,?,?,?,?)",
                (time.time(), who[:120], what, detail[:300], ip),
            )

    def events(self, limit: int = 200) -> list[dict]:
        return [dict(r) for r in self.store._read("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))]


# ------------------------------------------------------------------ limits
class Limiter:
    """At most `n` events per `seconds` for each key. In memory, so it resets when the server restarts."""

    def __init__(self):
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def _recent(self, key: str, seconds: float) -> deque:
        q, now = self.hits[key], time.monotonic()
        while q and now - q[0] > seconds:
            q.popleft()
        return q

    def full(self, key: str, n: int, seconds: float) -> bool:
        with self.lock:
            if len(self.hits) > 20_000:  # a flood of new keys must not eat the memory
                self.hits.clear()
            return len(self._recent(key, seconds)) >= n

    def add(self, key: str) -> None:
        with self.lock:
            self.hits[key].append(time.monotonic())

    def forget(self, key: str) -> None:
        with self.lock:
            self.hits.pop(key, None)

    def spend(self, key: str, n: int, seconds: float) -> None:
        if self.full(key, n, seconds):
            raise HTTPException(429, "Too many requests. Wait a minute and try again.")
        self.add(key)


# ------------------------------------------------------------------ where a request comes from
def is_loopback(host: str) -> bool:
    host = host.strip("[]").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def hostname(value: str) -> str:
    return (urlsplit("//" + value).hostname or "").lower()


def allowed_hosts() -> list[str]:
    return [h.strip().lower() for h in os.environ.get("RECALL_NOTICE_HOSTS", "").split(",") if h.strip()]


def is_open() -> bool:
    return os.environ.get("RECALL_NOTICE_OPEN", "") == "1"


def api_token() -> str:
    return os.environ.get("RECALL_NOTICE_ADMIN_TOKEN", "")


def ip_of(request: Request) -> str:
    return request.client.host if request.client else ""


def identify(request: Request, accounts: Accounts) -> User:
    """Who is asking? Raises 401 or 403 when the answer is nobody we may talk to."""
    header = request.headers.get("authorization", "")
    token = api_token()
    if header:
        if token and secrets.compare_digest(header.encode(), f"Bearer {token}".encode()):
            return User("API", "admin", "token")
        raise HTTPException(401, "that API token is not valid")
    if accounts.exist():
        user = accounts.session_user(request.cookies.get(COOKIE, ""))
        if user is None:
            raise HTTPException(401, "sign in first")
        return user
    if token:
        raise HTTPException(401, "send the API token, or create an account with: recall-notice user add")
    if is_open():
        return User("Guest", "reviewer", "open")  # in a private sandbox, see sandbox.py
    # the Host check matters even here: without it any website could reach this server through your browser
    # and a forwarded request came through a proxy or tunnel, so it may be from anywhere
    forwarded = any(h in request.headers for h in ("forwarded", "x-forwarded-for", "x-forwarded-host"))
    if not forwarded and is_loopback(ip_of(request)) and is_loopback(hostname(request.headers.get("host", ""))):
        return User("Local", "admin", "local")
    raise HTTPException(403, "Sign-in is off, so only the computer it runs on may use this. Create an admin account.")


# ------------------------------------------------------------------ every request passes through this
def csp_for(page: str) -> str:
    """Allow exactly the script and style inside our own page, by hash. Anything injected later will not run."""

    def hashes(tag: str) -> str:
        blocks = re.findall(rf"<{tag}>(.*?)</{tag}>", page, re.S)
        return " ".join(f"'sha256-{base64.b64encode(hashlib.sha256(b.encode()).digest()).decode()}'" for b in blocks)

    return (
        f"default-src 'none'; script-src {hashes('script')}; style-src {hashes('style')}; font-src 'self'; "
        "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )


class Guard:
    """ASGI middleware: allowed hosts, cross-site requests, body size and response headers."""

    def __init__(self, app, page: Path):
        self.app = app
        self.csp = csp_for(page.read_text(encoding="utf-8"))

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        started = False

        async def reply(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                extra = {
                    "content-security-policy": self.csp,
                    "x-content-type-options": "nosniff",
                    "x-frame-options": "DENY",
                    "referrer-policy": "no-referrer",
                    "cross-origin-opener-policy": "same-origin",
                    "cross-origin-resource-policy": "same-origin",
                    "permissions-policy": "camera=(), microphone=(), geolocation=()",
                }
                extra["cache-control"] = "no-store" if scope["path"].startswith("/api") else "no-cache"
                if scope.get("scheme") == "https":
                    extra["strict-transport-security"] = "max-age=31536000"
                message = {
                    **message,
                    "headers": [*message["headers"], *((k.encode(), v.encode()) for k, v in extra.items())],
                }
            await send(message)

        problem = self.problem(scope, headers)
        visitor.set(headers.get("x-recall-notice-visitor", ""))
        limit = MAX_DOCUMENTS if scope["path"] in ("/api/convert", "/api/preview", "/api/publish") else MAX_JSON
        if is_open():
            limit = min(limit, DEMO_FILE)
        if (
            problem is None
            and headers.get("content-length", "0").isdigit()
            and int(headers.get("content-length", 0)) > limit
        ):
            problem = 413, "That is too much to send at once. Add fewer or smaller documents at a time."
        if problem:
            return await JSONResponse({"detail": problem[1]}, problem[0])(scope, receive, reply)

        size = 0

        async def counted():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > limit:  # a body sent in pieces has no content-length to check beforehand
                raise HTTPException(413, "That is too much to send at once. Add fewer or smaller documents at a time.")
            return message

        await self.app(scope, counted, reply)

    @staticmethod
    def problem(scope, headers) -> tuple[int, str] | None:
        host, hosts = hostname(headers.get("host", "")), allowed_hosts()
        if hosts and host not in hosts and not is_loopback(host):
            return 421, "This server does not answer to that address. Add it to RECALL_NOTICE_HOSTS."
        if scope["method"] in ("GET", "HEAD", "OPTIONS"):
            return None
        # browsers fill in sec-fetch-site themselves, and unlike a host name it survives any proxy in between
        site, origin = headers.get("sec-fetch-site", ""), headers.get("origin", "")
        if site:
            same = site in ("same-origin", "none")
        else:
            same = not origin or urlsplit(origin).netloc.lower() == headers.get("host", "").lower()
        if not same:
            return 403, "This request came from another website, so it was blocked."
        return None
