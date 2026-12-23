"""How long does a release check take? Asks every benchmark question once, then publishes the next edition."""

import time

from common import ROOT, cases  # noqa: F401

from recall_notice.demo import docs_at
from recall_notice.service import RecallNotice

rn = RecallNotice()
rn.publish(docs_at(7), "Handbook 2026-01-01")
questions = list(dict.fromkeys(k["question"] for k in cases()))
for q in questions:
    rn.ask(q)
t = time.perf_counter()
r = rn.publish(docs_at(8), "Handbook 2026-06-05")
s = time.perf_counter() - t
lat = rn.stats()["latency_p50_ms"]
print(
    f"{r['checked']} answers checked against {r['changed_sentences']} changed sentences in {s:.1f} s "
    f"({1000 * s / r['checked']:.0f} ms each), {len(r['recalls'])} recalls; median time to answer {lat:.0f} ms"
)
