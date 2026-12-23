"""Turn uploaded files into the plain markdown the rest of the system reads: .md, .txt, .docx and .pdf."""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import threading
import zipfile
from pathlib import PurePosixPath

SUPPORTED = (".md", ".txt", ".docx", ".pdf")
MAX_BYTES = 20_000_000
MAX_PAGES = 800
MAX_UNPACKED = 40_000_000  # a small Word file can unpack to gigabytes
READ_SECONDS, READ_MEMORY = 45, 1_500_000_000


class UnreadableFile(ValueError):
    """The message is shown to the person who uploaded the file, so it says what to do next."""


def safe_name(name: str) -> str:
    """Keep folders and readable names, drop anything that could escape or confuse a path."""
    parts = [p for p in PurePosixPath(name.replace("\\", "/")).parts if p not in ("/", ".", "..")]
    clean = "/".join(re.sub(r"[^\w .()&+-]", "_", p).strip() for p in parts)
    return clean[-200:] or "document.txt"


def to_text(name: str, data: bytes) -> str:
    ext = PurePosixPath(name.lower()).suffix
    if ext not in SUPPORTED:
        raise UnreadableFile(f"{name}: this file type is not supported. Use {', '.join(SUPPORTED)}.")
    if len(data) > MAX_BYTES:
        raise UnreadableFile(f"{name}: larger than {MAX_BYTES // 1_000_000} MB. Split it and try again.")
    try:
        text = {".docx": _docx, ".pdf": _pdf}.get(ext, _plain)(data)
    except UnreadableFile as e:
        raise UnreadableFile(f"{name}: {e}") from e
    except Exception as e:  # a damaged file can fail anywhere inside a parser
        raise UnreadableFile(f"{name}: the file is damaged or is not really a {ext} file.") from e
    if len(text.split()) < 3:
        hint = " It may be a scan. Run text recognition (OCR) on it first." if ext == ".pdf" else ""
        raise UnreadableFile(f"{name}: no text found.{hint}")
    return text


_slots = threading.BoundedSemaphore(2)


def read_file(name: str, data: bytes) -> str:
    """to_text for files we did not write. PDF and Word parsing runs in a separate process.

    That process has a time limit, a memory limit where the system supports one, and none of the
    server's environment, so a hostile file can neither hang the server nor see its API keys.
    """
    ext = PurePosixPath(name.lower()).suffix
    if ext not in (".pdf", ".docx") or len(data) > MAX_BYTES:
        return to_text(name, data)
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
    with _slots:
        try:
            done = subprocess.run(
                [sys.executable, "-I", __file__, ext], input=data, capture_output=True, timeout=READ_SECONDS, env=env
            )
        except subprocess.TimeoutExpired as e:
            raise UnreadableFile(f"{name}: took too long to read. Split it, or save it again and retry.") from e
    if done.returncode == 3:
        raise UnreadableFile(done.stderr.decode("utf-8", "replace").replace("file" + ext, name, 1).strip())
    if done.returncode:
        raise UnreadableFile(f"{name}: the file is damaged or needs too much memory to read.")
    return done.stdout.decode("utf-8")


def _worker(ext: str) -> int:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (READ_MEMORY, READ_MEMORY))
    except (ImportError, ValueError, OSError):  # Windows has no such limit and macOS may refuse it
        pass
    try:
        text = to_text("file" + ext, sys.stdin.buffer.read())
    except UnreadableFile as e:
        sys.stderr.buffer.write(str(e).encode())
        return 3
    sys.stdout.buffer.write(text.encode("utf-8", "replace"))
    return 0


def _plain(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def _docx(data: bytes) -> str:
    from docx import Document
    from docx.table import Table

    if (
        sum(i.file_size for i in zipfile.ZipFile(io.BytesIO(data)).infolist() if i.filename.endswith((".xml", ".rels")))
        > MAX_UNPACKED
    ):
        raise UnreadableFile("it unpacks to far more text than a normal document. Split it and try again.")
    out = []
    for block in Document(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            rows = [[" ".join(c.text.split()) for c in r.cells] for r in block.rows]
            out += table_lines(rows)
            continue
        text = " ".join(block.text.split())
        style = (block.style.name if block.style else "") or ""
        level = re.match(r"Heading (\d)", style)
        if not text:
            continue
        if style == "Title":
            out.append(f"# {text}")
        elif level:
            out.append(f"{'#' * min(int(level[1]), 6)} {text}")
        elif style.startswith("List"):
            out.append(f"- {text}")
        else:
            out.append(text)
    return "\n".join(out)


def table_lines(rows: list[list[str]]) -> list[str]:
    """One sentence per row, each cell named by its column, so a changed cell is one changed sentence."""
    if len(rows) < 2:
        return [" | ".join(r) for r in rows]
    head = rows[0]
    return ["- " + "; ".join(f"{h}: {c}" if h else c for h, c in zip(head, r) if c) for r in rows[1:] if any(r)]


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise UnreadableFile("the PDF is password protected. Save a copy without a password and try again.")
    if len(reader.pages) > MAX_PAGES:
        raise UnreadableFile(f"more than {MAX_PAGES} pages. Split it and try again.")
    pages = [[" ".join(x.split()) for x in (p.extract_text() or "").splitlines()] for p in reader.pages]
    return unwrap(drop_running_lines(pages))


def drop_running_lines(pages: list[list[str]]) -> list[str]:
    """Remove page numbers, and headers or footers that repeat on most pages."""
    edge: dict[str, int] = {}

    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.lower())

    for p in pages:
        lines = [x for x in p if x]
        for k in {key(x) for x in lines[:2] + lines[-2:]}:
            edge[k] = edge.get(k, 0) + 1
    repeated = {k for k, n in edge.items() if len(pages) >= 3 and n > len(pages) / 2}
    out = []
    for p in pages:
        lines = [x for x in p if x]
        for i, x in enumerate(lines):
            at_edge = i < 2 or i >= len(lines) - 2
            if at_edge and (key(x) in repeated or re.fullmatch(r"(page )?\d+( of \d+)?", x.lower())):
                continue
            out.append(x)
    return out


_BULLET = re.compile(r"^(?:[•●▪◦‣·–*-]|\(?[a-z0-9]{1,2}[.)])\s+", re.I)
_NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z][^.!?]{2,70}$")


def unwrap(lines: list[str]) -> str:
    """PDF text has a line break at every line end. Join those back into paragraphs and spot headings."""
    out: list[str] = []
    cur = ""
    for i, line in enumerate(lines):
        after = lines[i + 1] if i + 1 < len(lines) else ""
        done = not cur or cur[-1] in ".!?:"
        words = line.split()
        titled = sum(w[0].isupper() for w in words if w[0].isalpha()) >= max(1, len(words) * 0.5)
        heading = done and (
            _NUMBERED_HEADING.match(line)
            or (len(words) <= 9 and line[0].isupper() and line[-1] not in ".!?,;:" and titled and after[:1].isupper())
        )
        if heading or _BULLET.match(line):
            if cur:
                out.append(cur)
            cur = ""
            if heading:
                out.append(f"## {line}")
                continue
            cur = "- " + _BULLET.sub("", line)
        elif cur.endswith("-") and cur[-2:-1].isalpha() and line[0].islower():
            cur = cur[:-1] + line
        else:
            cur = f"{cur} {line}".strip()
    if cur:
        out.append(cur)
    return "\n".join(out)


if __name__ == "__main__":
    raise SystemExit(_worker(sys.argv[1]))
