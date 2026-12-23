"""Rebuild data/handbook.json.gz from the public TTS Handbook git history.

Usage: git clone https://github.com/18F/handbook tts && python scripts/build_corpus.py tts

The handbook is a US Government work released under CC0. We take one snapshot per
year and keep only the policy sections (staff directories and team pages are dropped).
"""

import gzip
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

RELEASES = [f"{y}-01-01" for y in range(2019, 2027)] + ["2026-06-05"]
KEEP = (
    "travel-and-leave",
    "travel-leave",
    "policies",
    "general-information-and-resources",
    "getting-started",
    "welcome-to-TTS",
    "performance-management",
    "tools",
    "software-tools",
    "training-and-development",
    "training-development",
    "hiring",
    "how-we-work",
    "general",
)
SHARED = (
    "kc-payroll.finance@gsa.gov",
    "kc-travel.finance@gsa.gov",
    "hspd12.security@gsa.gov",
    "ext-vendor.help@gsa.gov",
    "gsa-github.support@gsa.gov",
    "cpc.employeedocuments@gsa.gov",
    "inquiries.tts@gsa.gov",
)
DROP = ("guilds", "history", "emoji", "locations", "/offices")


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, check=True).stdout.decode("utf-8", "replace")


def clean(raw: str) -> str:
    title = ""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", raw, re.S)
    if m:
        t = re.search(r"^title:\s*[\"']?(.+?)[\"']?\s*$", m.group(1), re.M)
        title = t.group(1) if t else ""
        raw = raw[m.end() :]
    raw = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    raw = re.sub(r"\{%.*?%\}|\{#.*?#\}", "", raw, flags=re.S)
    raw = re.sub(r"\{\{.*?\}\}", "", raw, flags=re.S)
    raw = re.sub(r"\{:.*?\}|\{#[^}]*\}", "", raw)
    raw = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", raw)
    raw = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", raw)
    raw = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", raw)
    raw = re.sub(r"^\[[^\]]+\]:.*$", "", raw, flags=re.M)
    raw = re.sub(r"<h([1-6])[^>]*>(.*?)</h\1>", lambda m: "\n" + "#" * int(m[1]) + " " + m[2] + "\n", raw, flags=re.S)
    raw = re.sub(r"<li[^>]*>", "\n- ", raw)
    raw = re.sub(r"</?(p|div|br|tr|table|ul|ol)[^>]*>", "\n", raw)
    raw = re.sub(r"</?[a-zA-Z][^>]*>", " ", raw)
    raw = re.sub(r"(\*\*|__|`)", "", raw)
    # individual staff addresses are masked; shared inboxes are kept
    raw = re.sub(
        r"(?<![\w-])[a-z][\w-]*[a-z.]*\.[a-z]+@gsa\.gov",
        lambda m: m[0] if m[0] in SHARED else "[staff email]",
        raw,
        flags=re.I,
    )
    raw = raw.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"').replace("&nbsp;", " ")
    # unwrap hard-wrapped paragraphs: one block per line
    blocks, cur = [], ""
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            if cur:
                blocks.append(cur)
            cur = ""
        elif re.match(r"^(#{1,6}\s|[-*+]\s|\d+[.)]\s|\|)", s):
            if cur:
                blocks.append(cur)
            cur = re.sub(r"^[*+]\s", "- ", s)
            if s.startswith("#"):
                blocks.append(cur)
                cur = ""
        else:
            cur = (cur + " " + s).strip()
    if cur:
        blocks.append(cur)
    body = "\n".join(re.sub(r"\s+", " ", b).strip() for b in blocks if len(b.strip()) > 2)
    return (f"# {title}\n" if title else "") + body


def main(repo):
    blobs, releases = {}, []
    for date in RELEASES:
        sha = git(repo, "rev-list", "-1", f"--before={date}", "HEAD").strip()
        files = {}
        for p in git(repo, "ls-tree", "-r", "--name-only", sha).splitlines():
            if not p.endswith(".md"):
                continue
            q = re.sub(r"^_?pages/", "", p)
            if not q.startswith(KEEP) or any(d in q for d in DROP):
                continue
            text = clean(git(repo, "show", f"{sha}:{p}"))
            if len(text) < 120:
                continue
            h = hashlib.sha256(text.encode()).hexdigest()[:16]
            blobs[h] = text
            files[q] = h
        releases.append({"date": date, "commit": sha, "files": files})
        print(date, sha[:8], len(files), "docs")
    out = Path(__file__).resolve().parent.parent / "data" / "handbook.json.gz"
    payload = json.dumps(
        {"source": "https://github.com/18F/handbook", "licence": "CC0-1.0", "releases": releases, "blobs": blobs},
        sort_keys=True,
    ).encode()
    out.write_bytes(gzip.compress(payload, 9, mtime=0))
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main(sys.argv[1])
