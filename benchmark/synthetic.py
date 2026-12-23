"""Controlled edits for training the judge.

56 real dev cases are too few to learn from, and only three of them are additions. So we take the same
dev questions and the same old text, and apply edits whose effect is known by construction:

    material      number, contact, reversal, deletion, addition (a hand-written new rule)
    not material  typo, format, move, unrelated addition elsewhere in the same section

No test-period text or question is used.
"""
import json
import os
import random
import re
from pathlib import Path

from common import ROOT, cache_store, cases, chunks_of, corpus, gold_evidence, release_docs

from recall_notice.models import CrossEncoder, MiniLM, model_dir
from recall_notice.recall import RecallEngine, ReleaseDiff
from recall_notice.retrieve import Index
from recall_notice.text import facts, normalise

NEW_RULES = {
    "How do I get a travel vendor ID?": "Contractors must ask their contracting officer to request the travel vendor ID for them.",
    "How do I request extra peripherals such as chargers or dongles?": "From July, chargers and dongles over $50 also need approval from your division director.",
    "Which virtual desktop software do I use to reach HR Links?": "HR Links no longer works inside the virtual desktop; use the new web portal instead.",
    "How do I request leave without pay?": "Requests for leave without pay must now be submitted at least 30 days in advance on the LWOP request form.",
    "Do I need an SF-182 for a conference?": "Free one-day conferences do not need an SF-182.",
    "How do I send my Apple ID password to IT securely?": "Never send your Apple ID password to anyone, including IT; reset it together on a call.",
    "Where do I go in HR Links to change my TSP contribution?": "TSP contribution changes are paused in HR Links until the new payroll system launches.",
    "What should I do if I stop getting email on my work phone?": "If email stops on your work phone, first restart it and re-enter your password in Settings.",
    "Does my FSA renew automatically every year?": "Employees on the high deductible plan are now renewed into their FSA automatically.",
    "How many weeks of FMLA leave can I take?": "Employees caring for an injured servicemember may take up to 26 weeks of FMLA leave.",
    "How long is my lunch break?": "Staff on compressed schedules must take a full one-hour lunch break.",
    "What format is my travel employee ID?": "Employee IDs issued after March start with the letter T instead of E.",
    "How many years of service do I need for FERS payments?": "Law enforcement staff need 10 years of service before FERS payments begin.",
    "Who do I contact about media requests or podcast interviews?": "Podcast interviews now go through the outreach team first, not the press office.",
    "Can my total 401k and TSP contributions go over the annual limit?": "If you are 50 or older, you can contribute an extra catch-up amount above the annual limit.",
    "How long can unpaid leave be without special approval?": "New employees may not take unpaid leave during their first 90 days.",
    "When does the travel vendor ID arrive after I request it?": "During the end-of-year freeze a travel vendor ID can take up to 10 business days.",
    "How much parental leave can I take?": "Term employees can take parental leave only up to the end date of their term.",
    "How do I get replacement peripherals for my computer?": "Replacement peripherals can only be ordered once every two years.",
    "How should I back up my work Mac?": "Backups to personal drives are prohibited; back up your work Mac to Google Drive only.",
    "What do I do about my benefits after getting married or having a child?": "After a marriage or birth you must also upload a certificate within 15 days or the change is cancelled.",
    "Where in HR Links do I update my phone number?": "Phone number changes now have to be confirmed by the security office before they take effect.",
    "Where can I find my old Aloha time off history?": "Aloha will be switched off in March; export your time off history before then.",
    "Can benefit forms be signed digitally?": "Life insurance forms must be signed by hand and mailed; digital signatures are not accepted.",
    "How do I install macOS updates?": "Critical macOS security updates must be installed by you within 48 hours of the notice.",
    "Can I request court leave in HR Links?": "Court leave longer than two weeks must be requested by email to the HR specialist.",
    "What email do I get once my leave request is approved?": "Approval emails for leave have been turned off; check the status in HR Links instead.",
    "How often must full-time telework arrangements be resubmitted?": "Telework arrangements for supervisors must be resubmitted every six months.",
    "How many weeks of FMLA leave can I take in a year?": "FMLA leave in your first year is limited to 6 weeks.",
    "What number do I call to rebook a cancelled flight?": "For international flights, call the overseas travel desk to rebook instead.",
    "How long do full-time telework arrangements take to get approved?": "Telework arrangements outside the 50 states can take up to 120 days to be approved.",
    "Does my FSA renew automatically?": "Dependent care FSA accounts now renew automatically each January.",
    "How long do I have to enroll in dental insurance?": "Term employees have only 30 days to enroll in dental insurance.",
    "How should I name my travel card certificate files?": "Travel card certificate files must also include the year in the file name.",
    "What do I do if I stop getting email on my phone?": "If your phone stops getting email after a password change, re-enroll it in device management.",
    "What kind of laptop will I be issued?": "Contract staff are issued a Chromebook instead of a laptop with admin rights.",
    "Will GSA IT give me a keyboard and monitor for working from home?": "Employees with an approved accommodation will be sent a keyboard and monitor for home use.",
    "Can my business unit buy me a wireless mouse?": "Wireless mice are banned in secure buildings and can no longer be purchased for staff based there.",
    "Who do I email if the wrong supervisor appears on my SF-182?": "You can now correct the supervisor on your own SF-182 without emailing anyone.",
    "How do I get approval to buy a book with my training budget?": "Books that cost less than $30 no longer need approval.",
    "How will I receive my work phone?": "Remote staff outside the mainland must collect their work phone in person.",
    "How long does it take for my leave balance to transfer from another agency?": "Leave balances from the Department of Defense transfer immediately.",
    "Whose approval do I need for leave without pay?": "Leave without pay for education also needs approval from the training office.",
    "Which security training must I take before getting Concur access?": "Concur access also requires the new fraud awareness training.",
    "How do I edit a leave request I already submitted?": "Leave requests that are already approved can no longer be edited; ask your supervisor to cancel them.",
    "How many hours of disabled veteran leave can I get?": "Part-time employees receive disabled veteran leave in proportion to their schedule.",
    "How many days of military leave do I get each year?": "Reservists supporting a declared emergency receive an additional 22 days of military leave.",
    "How many weeks of paid parental leave do I get?": "Paid parental leave is reduced to 6 weeks for a second child born in the same year.",
    "How much sick leave can I use for bereavement?": "Bereavement for extended family is limited to 3 days of sick leave.",
    "How long does an employee have to work before being entitled to FMLA?": "Employees returning from military service are entitled to FMLA from their first day.",
    "Can I request part of a day off in the middle of a longer leave request?": "Partial days inside a longer leave request are now allowed for medical appointments.",
    "Can unpaid leave be requested for less than four weeks?": "Unpaid leave of less than one week no longer needs a request.",
    "Can I store CUI on a personal computer?": "CUI may be opened on a personal computer only through the approved secure browser.",
    "What number do I call to confirm my new travel card?": "New travel cards can no longer be confirmed by phone; use the bank website.",
    "When can I change benefits after a life event?": "If you move to a new state you have 90 days to change your benefits.",
    "Does GSA IT have a Mac loaner program?": "A Mac loaner program is now available to teams preparing for a security audit.",
}


def typo(s, rng):
    words = s.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) > 6 and w.isalpha()]
    for i in rng.sample(idx, min(len(idx), 2)):
        w = words[i]
        j = rng.randrange(1, len(w) - 2)
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def fmt(s, rng):
    s = s.replace("*", "_") if "*" in s else re.sub(r"\b(\w{5,})\b", r"**\1**", s, count=1)
    s = s.replace("do not", "don't").replace("you will", "you'll").replace("You will", "You'll").replace("e-mail", "email")
    return s.replace("employees", "staff members", 1) if rng.random() < 0.4 else s


def number(s, rng):
    m = [x for x in re.finditer(r"(?<![\w.@-])\d[\d,]*", s) if not re.match(r"\d+[.)]\s", s[x.start():])]
    if not m:
        return None
    x = rng.choice(m)
    old = int(x[0].replace(",", "") or 0)
    new = rng.choice([max(1, old // 2), old + max(1, old // 4), old * 2])
    return s[: x.start()] + str(new if new != old else old + 1) + s[x.end():]


def contact(s, rng):
    found = facts(s)["contact"]
    if not found:
        return None
    c = max(found, key=len)
    return re.sub(re.escape(c), rng.choice(["service-hub@gsa.gov", "help-center@gsa.gov"]), s, flags=re.I)


def reverse(s, rng):
    for a, b in (("cannot", "can"), ("can't", "can"), (" can ", " can no longer "), (" may ", " may no longer "),
                 (" must ", " no longer need to "), (" will ", " will no longer "), (" is ", " is no longer "),
                 (" are ", " are no longer "), (" does not ", " now does "), (" need to ", " no longer need to ")):
        if a in s:
            return s.replace(a, b, 1)
    return None


EDITS = {"typo": 0, "format": 0, "move": 0, "unrelated": 0, "number": 1, "contact": 1, "reversal": 1, "deletion": 1,
         "addition": 1}


def build(step, kind, docs, items, rng):
    """Apply one kind of edit to every question's evidence. Returns the new documents and the usable cases."""
    docs, used = dict(docs), []
    pages = sorted(docs)
    for k, ev in items:
        doc, sent = ev[0]["doc"], ev[0]["sentence"]
        if sent not in docs[doc]:
            continue
        rule = NEW_RULES[k["question"]]
        if kind == "typo":
            new = typo(sent, rng)
        elif kind == "format":
            new = fmt(sent, rng)
        elif kind in ("number", "contact", "reversal"):
            new = {"number": number, "contact": contact, "reversal": reverse}[kind](sent, rng)
        elif kind == "deletion":
            new = ""
        elif kind == "addition":
            if rng.random() < 0.5:  # same passage
                new = f"{sent} {rule}"
            else:                   # a different page
                other = rng.choice([p for p in pages if p.split("/")[0] == doc.split("/")[0]] or pages)
                docs[other] += f"\n## Policy update\n{rule}"
                new = sent
        elif kind == "unrelated":
            # draw from other steps only, and from topics nobody in this step asks about: every edit of a
            # kind lands in one release, so a rule that matters to a neighbour would be mislabelled
            here = [q["question"] for q, _ in items]
            others = [q for q in NEW_RULES if q not in here and not any(related(q, h) for h in here)]
            pick = rng.choice(others) if others else None
            new = f"{sent} {NEW_RULES[pick]}" if pick else None
        elif kind == "move":
            other = rng.choice(pages)
            docs[other] += f"\n## {ev[0]['heading'].split(' > ')[-1]}\n{sent}"
            new = ""
        if new is None or (kind != "addition" and new == sent):
            continue
        docs[doc] = docs[doc].replace(sent, new)
        used.append((k, ev))
    return docs, used


# Left out of the background set because a real edit that year arguably does touch the answer.
NOT_BACKGROUND = {(1, "s3-043"), (1, "s3-051")}


def background(dev, step, own, old, new):
    """Dev questions from other years whose evidence sentence is untouched by this year's real edits."""
    a = {normalise(s) for c in old for s in c.sentences}
    b = {normalise(s) for c in new for s in c.sentences}
    return [(k, own[k["id"]]) for k in dev if k["step"] != step and (step, k["id"]) not in NOT_BACKGROUND
            and all(normalise(e["sentence"]) in a & b for e in own[k["id"]])]


def related(a, b):
    stop = set("""how do i a an the my what is to for can in of does get if on are from much many who which when where will
    have has it its at be after before new work gsa tts leave long year days hours need use take was me an""".split())
    wa, wb = ({w for w in re.findall(r"\w+", x.lower()) if w not in stop} for x in (a, b))
    return len(wa & wb) >= 1


def main():
    folder = Path(os.environ.get("RECALL_NOTICE_MODELS", model_dir()))
    emb, rer = MiniLM(folder), CrossEncoder(folder)
    c, store, engine = corpus(), cache_store(), RecallEngine(emb, rer)
    out = []
    dev = cases("dev")
    assert {k["question"] for k in dev} == set(NEW_RULES)
    for step in (1, 2, 3):
        docs = release_docs(c, step)
        old = chunks_of(docs)
        items = [(k, gold_evidence(k, old, rer)) for k in dev if k["step"] == step]
        for kind, label in EDITS.items():
            new_docs, used = build(step, kind, docs, items, random.Random(f"{step}{kind}"))
            new = chunks_of(new_docs)
            diff, index = ReleaseDiff(old, new, store, emb), Index(new, store, emb, rer)
            for k, ev in used:
                r = engine.inspect(k["question"], ev, diff, index)
                out.append({"group": k["id"], "kind": kind, "needs_recall": label, "features": r.features})
            print(step, kind, len(used), flush=True)
    # A year of real edits produces over a thousand new sentences. The judge has to stay quiet through that
    # noise (label 0) and still notice one new rule buried in it (label 1).
    own = {k["id"]: gold_evidence(k, chunks_of(release_docs(c, k["step"])), rer) for k in dev}
    for step in (0, 1, 2, 3):
        old, docs = chunks_of(release_docs(c, step)), release_docs(c, step + 1)
        pairs = background(dev, step, own, old, chunks_of(docs))
        rng = random.Random(f"background{step}")
        for kind, label in (("background", 0), ("background_addition", 1)):
            new_docs = dict(docs)
            if label:
                for k, ev in pairs:
                    rule, home = NEW_RULES[k["question"]], [p for p in docs if ev[0]["sentence"] in docs[p]]
                    if home and rng.random() < 0.5:
                        new_docs[home[0]] = new_docs[home[0]].replace(ev[0]["sentence"], f"{ev[0]['sentence']} {rule}", 1)
                    else:
                        new_docs[rng.choice(sorted(docs))] += f"\n## Policy update\n{rule}"
            new = chunks_of(new_docs)
            diff, index = ReleaseDiff(old, new, store, emb), Index(new, store, emb, rer)
            for k, ev in pairs:
                r = engine.inspect(k["question"], ev, diff, index)
                out.append({"group": k["id"], "kind": kind, "needs_recall": label, "features": r.features})
            print(step, kind, len(pairs), flush=True)
    (ROOT / "benchmark" / "features_synthetic.json").write_text(json.dumps(out))
    print(len(out), "synthetic cases")


if __name__ == "__main__":
    main()
