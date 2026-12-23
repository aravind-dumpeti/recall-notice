"""Command line: publish a folder of markdown, ask, and see which past answers an edit breaks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def read_folder(folder: str) -> dict[str, str]:
    root = Path(folder)
    if not root.is_dir():
        sys.exit(f"not a folder: {folder}")
    docs = {
        p.relative_to(root).as_posix(): p.read_text("utf-8", "replace")
        for ext in ("*.md", "*.txt")
        for p in sorted(root.rglob(ext))
        if p.is_file()
    }
    if not docs:
        sys.exit(f"no .md or .txt files in {folder}")
    return docs


def show(report: dict) -> None:
    print(
        f"{report['changed_sentences']} sentences changed, {report['checked']} past answers checked, "
        f"{len(report['recalls'])} need a recall"
    )
    for r in report["recalls"]:
        print(f"\n  {r['verdict'].upper()}  ({r['score']:.2f})  {r['asker']}: {r['question']}")
        print(f"    was: {r['old_evidence']}")
        print(f"    now: {r['new_evidence'] or '(removed)'}")
        print(f"    why: {r['reason']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="recall-notice", description=__doc__)
    ap.add_argument("--db", default=os.environ.get("RECALL_NOTICE_DB", "var/recall.db"))
    ap.add_argument("--json", action="store_true", help="machine readable output")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("publish", help="publish a folder as the complete knowledge base")
    p.add_argument("folder")
    p.add_argument("--label", default="")
    p = sub.add_parser("check", help="dry run: which past answers would this folder break?")
    p.add_argument("folder")
    p.add_argument("--fail-on-recall", action="store_true", help="exit 1 if any answer breaks (for CI)")
    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("--as", dest="asker", default="cli")
    sub.add_parser("recalls", help="list recalls waiting for review")
    p = sub.add_parser("serve", help="run the web app and API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--demo", action="store_true", help="start with the real handbook demo")
    sub.add_parser("models", help="download and verify the local models")
    a = ap.parse_args(argv)

    if a.cmd == "models":
        from .models import download_models

        print("models ready in", download_models())
        return 0
    if a.cmd == "serve":
        import uvicorn

        os.environ["RECALL_NOTICE_DB"] = a.db
        if a.demo:
            os.environ["RECALL_NOTICE_DEMO"] = "1"
        uvicorn.run("recall_notice.api:app", host=a.host, port=a.port)
        return 0

    from .service import RecallNotice

    rn = RecallNotice(a.db)
    if a.cmd == "publish":
        r = rn.publish(read_folder(a.folder), a.label)
    elif a.cmd == "check":
        r = rn.preview(read_folder(a.folder))
    elif a.cmd == "ask":
        try:
            ans = rn.ask(a.question, a.asker)
        except ValueError as e:
            sys.exit(str(e))
        if a.json:
            print(json.dumps(ans, indent=2))
        else:
            print(ans["answer"])
            for e in ans["evidence"]:
                print(f"  - {e['doc']} > {e['heading']}")
        return 0
    else:
        rows = rn.store.recalls(state="pending")
        r = {"changed_sentences": 0, "checked": 0, "recalls": rows}
        if not a.json:
            print(f"{len(rows)} waiting for review")
            for x in rows:
                print(f"  #{x['id']} {x['verdict']:10} {x['asker']}: {x['question']}")
            return 0
    print(json.dumps(r, indent=2)) if a.json else show(r)
    return 1 if a.cmd == "check" and a.fail_on_recall and r["recalls"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
