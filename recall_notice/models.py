"""Local ONNX models: a sentence embedder and a cross-encoder reranker. CPU only, no API key.

Weights are pinned by SHA-256 so a changed or tampered download fails loudly.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

HF = "https://huggingface.co"
FILES = {
    "minilm/model_quantized.onnx": (
        f"{HF}/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx",
        "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
    ),
    "minilm/tokenizer.json": (f"{HF}/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json", None),
    "msmarco/model.onnx": (
        f"{HF}/Xenova/ms-marco-MiniLM-L-6-v2/resolve/main/onnx/model.onnx",
        "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870",
    ),
    "msmarco/tokenizer.json": (f"{HF}/Xenova/ms-marco-MiniLM-L-6-v2/resolve/main/tokenizer.json", None),
}


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> np.ndarray: ...


def model_dir() -> Path:
    return Path(os.environ.get("RECALL_NOTICE_MODELS", Path.home() / ".cache" / "recall-notice"))


def download_models(target: Path | None = None) -> Path:
    target = target or model_dir()
    for name, (url, sha) in FILES.items():
        path = target / name
        if path.exists() and (sha is None or _sha256(path) == sha):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if sha and _sha256(tmp) != sha:
            tmp.unlink()
            raise RuntimeError(f"checksum mismatch for {name}; the file was not installed")
        tmp.replace(path)
    return target


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class _Onnx:
    def __init__(self, folder: Path, model: str, max_len: int):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(max_len)
        self.tok.enable_padding()
        self.sess = ort.InferenceSession(str(folder / model), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def run(self, batch):
        enc = self.tok.encode_batch(batch)
        feed = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
        }
        out = self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        return out, feed["attention_mask"]


def _batches(texts, size):
    size = int(os.environ.get("RECALL_NOTICE_BATCH", size))  # smaller batches need less memory
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
    for i in range(0, len(order), size):
        yield order[i : i + size]


class MiniLM:
    dim = 384

    def __init__(self, folder: Path | None = None):
        self.net = _Onnx((folder or model_dir()) / "minilm", "model_quantized.onnx", 256)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for idx in _batches(texts, 32):
            hidden, mask = self.net.run([texts[i] for i in idx])
            m = mask[..., None]
            vec = (hidden * m).sum(1) / np.maximum(m.sum(1), 1)
            out[idx] = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
        return out


class CrossEncoder:
    """ms-marco MiniLM. Returns a raw relevance logit, roughly -11 (unrelated) to +11 (answers it)."""

    def __init__(self, folder: Path | None = None):
        self.net = _Onnx((folder or model_dir()) / "msmarco", "model.onnx", 256)
        self._cache: dict[tuple[str, str], float] = {}

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if (query, t) not in self._cache))
        for idx in _batches(missing, 32):
            logits, _ = self.net.run([(query, missing[i]) for i in idx])
            for i, v in zip(idx, logits.reshape(-1)):
                self._cache[(query, missing[i])] = float(v)
        result = np.array([self._cache[(query, t)] for t in texts], dtype=np.float32)
        if len(self._cache) > 200_000:
            self._cache.clear()
        return result


# ------------------------------------------------------------------ tiny stand-ins for fast tests
class HashEmbedder:
    """Bag-of-words hashing. Deterministic and instant; used in tests, not for real results."""

    dim = 512

    def embed(self, texts):
        from .text import content_tokens, stem

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in content_tokens(t):
                h = int(hashlib.md5(stem(tok).encode(), usedforsecurity=False).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class OverlapReranker:
    def score(self, query, texts):
        from .text import content_tokens, stem

        q = {stem(t) for t in content_tokens(query)}
        vals = []
        for t in texts:
            s = {stem(x) for x in content_tokens(t)}
            vals.append(-6 + 14 * len(q & s) / max(len(q), 1))
        return np.array(vals, dtype=np.float32)


def load_models(kind: str | None = None) -> tuple[Embedder, Reranker]:
    kind = kind or os.environ.get("RECALL_NOTICE_BACKEND", "onnx")
    if kind == "toy":
        return HashEmbedder(), OverlapReranker()
    download_models()
    return MiniLM(), CrossEncoder()
