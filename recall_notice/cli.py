"""Command line: publish a folder of documents, ask, and see which past answers an edit breaks."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from pathlib import Path

from .ingest import SUPPORTED, UnreadableFile, read_file
from .security import ROLES, Accounts, api_token, is_loopback, is_open
from .store import Store


def read_folder(folder: str) -> dict[str, str]:
    root = Path(folder)
    if not root.is_dir():
        sys.exit(f"not a folder: {folder}")
    docs = {}
    for p in sorted(root.rglob("*")):
        hidden = any(x.startswith((".", "~$")) for x in p.relative_to(root).parts)
        if p.is_file() and not hidden and p.suffix.lower() in SUPPORTED:
            try:
                docs[p.relative_to(root).as_posix()] = read_file(p.name, p.read_bytes())
            except UnreadableFile as e:
                sys.exit(f"stopped, nothing was published. {e}")  # skipping it would look like a deleted document
    if not docs:
        sys.exit(f"no {', '.join(SUPPORTED)} files in {folder}")
    return docs


def show(report: dict) -> None:
    print(
        f"{report['changed_sentences']} sentences changed, {report['checked']} past answers checked, "
        f"{len(report['recalls'])} need a recall"
    )
    for r in report["recalls"]:
        print(f"\n  {r['verdict'].upper()}  ({r['score']:.2f})  {r['asker']}: {r['question']}")
        print(f"    was: {r['old_evidence'] or '(no answer)'}")
        print(f"    now: {r['new_evidence'] or '(removed)'}")
        print(f"    why: {r['reason']}")


def user_command(accounts: Accounts, a) -> int:
    if a.action == "list":
        for u in accounts.all():
            print(f"{u['role']:9} {u['name']}")
        return 0
    if not a.name:
        sys.exit(f"give a name:  recall-notice user {a.action} NAME")
    try:
        if a.action in ("add", "password"):
            # typed, never an argument: arguments end up in the shell history
            pw = getpass.getpass("New password (12 characters or more): ")
            if pw != getpass.getpass("Type it again: "):
                sys.exit("the two passwords are different. Nothing was changed")
            accounts.add(a.name, a.role, pw) if a.action == "add" else accounts.set_password(a.name, pw)
        elif a.action == "role":
            accounts.set_role(a.name, a.role)
        else:
            accounts.remove(a.name)
    except KeyError:
        sys.exit(f"there is no account called {a.name}")
    except ValueError as e:
        sys.exit(str(e))
    accounts.log("Command line", f"user {a.action}", a.name)
    print("done")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="recall-notice", description=__doc__)
    ap.add_argument("--db", default=os.environ.get("RECALL_NOTICE_DB", ""), help="database file")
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
    p = sub.add_parser("audit", help="save every answer and what became of it as a CSV file")
    p.add_argument("file")
    sub.add_parser("recalls", help="list recalls waiting for review")
    p = sub.add_parser("serve", help="run the web app and API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--demo", action="store_true", help="start with the real handbook demo")
    p.add_argument("--certfile", help="https certificate, for people on other computers")
    p.add_argument("--keyfile", help="private key of that certificate")
    p = sub.add_parser("user", help="manage accounts. Adding the first one turns sign-in on")
    p.add_argument("action", choices=["add", "list", "role", "password", "remove"])
    p.add_argument("name", nargs="?", default="")
    p.add_argument("--role", choices=ROLES, default="staff")
    p = sub.add_parser("erase", help="permanently delete stored questions and answers")
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument("--person", help="everything this person asked")
    who.add_argument("--older-than", type=int, metavar="DAYS", help="everything asked more than this many days ago")
    sub.add_parser("models", help="download and verify the local models")
    a = ap.parse_args(argv)

    # the demo gets its own database so it never mixes with real documents
    a.db = a.db or ("var/demo.db" if getattr(a, "demo", False) else "var/recall.db")

    if a.cmd == "models":
        from .models import download_models

        print("models ready in", download_models())
        return 0
    if a.cmd == "serve":
        import uvicorn

        os.environ["RECALL_NOTICE_DB"] = a.db
        if a.demo:
            os.environ["RECALL_NOTICE_DEMO"] = "1"
        if not is_loopback(a.host) and not is_open() and not api_token() and not Accounts(Store(a.db)).exist():
            sys.exit(
                "stopped. Other computers could reach this address, and nobody would have to sign in.\n"
                f"Create an admin first:  recall-notice --db {a.db} user add YOUR-NAME --role admin"
            )
        uvicorn.run(
            "recall_notice.api:app", host=a.host, port=a.port, ssl_certfile=a.certfile, ssl_keyfile=a.keyfile,
            server_header=False,
        )  # fmt: skip
        return 0

    if a.cmd == "user":
        return user_command(Accounts(Store(a.db)), a)
    if a.cmd == "erase":
        if a.older_than is not None and a.older_than < 1:
            sys.exit("give a number of days, 1 or more")
        store = Store(a.db)
        old = None if a.person else time.time() - a.older_than * 86400
        n = store.erase(asker=a.person, before=old)
        Accounts(store).log(
            "Command line", "erased a person's answers" if a.person else "erased old answers", f"{n} answers"
        )
        print(f"erased {n} answers")
        return 0

    from .service import RecallNotice

    rn = RecallNotice(a.db)
    if a.cmd == "publish":
        r = rn.publish(read_folder(a.folder), a.label)
    elif a.cmd == "audit":
        Path(a.file).write_text(rn.audit_csv(), encoding="utf-8-sig", newline="")
        print("saved", a.file)
        return 0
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
