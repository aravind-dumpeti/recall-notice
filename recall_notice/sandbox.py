"""Public demo: every visitor works in a private copy of the sample, held in memory and thrown away after an hour."""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict

from .demo import SAMPLE_CHANGED, seed_sample
from .service import RecallNotice

IDLE_SECONDS, MOST = 3600, 30


class Sandboxes:
    def __init__(self, base: RecallNotice):
        self.base = base
        self.lock = threading.Lock()
        self.live: OrderedDict[str, tuple[float, RecallNotice]] = OrderedDict()
        self.sample: RecallNotice | None = None

    def _new(self) -> RecallNotice:
        return RecallNotice(embedder=self.base.embedder, reranker=self.base.reranker, generator=self.base.generator)

    def warm(self) -> None:
        """Do the slow work once, before the first visitor arrives."""
        with self.lock:
            if self.sample is None:
                sample = self._new()
                seed_sample(sample)
                sample.preview(SAMPLE_CHANGED)
                self.sample = sample

    def get(self, who: str) -> RecallNotice:
        if not re.fullmatch(r"[0-9a-f]{32}", who):
            raise ValueError("open the demo page in a browser to use it")
        self.warm()
        with self.lock:
            now = time.monotonic()
            for old in [k for k, (seen, _) in self.live.items() if now - seen > IDLE_SECONDS]:
                del self.live[old]
            rn = self.live.pop(who, (0, None))[1]
            if rn is None:
                while len(self.live) >= MOST:
                    self.live.popitem(last=False)  # the one left alone the longest
                rn = self._new()
                with self.sample.store.lock:
                    self.sample.store.db.backup(rn.store.db)
            self.live[who] = (now, rn)
            return rn
