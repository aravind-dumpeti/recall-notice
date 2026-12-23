"""Text handling: sentence splitting, normalisation, chunking and fact extraction.

The recall engine reasons about *sentences*, not chunks. Chunks are what we retrieve; sentences
are what an answer actually relied on.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

_ABBREV = re.compile(r"(?:\b(?:e\.g|i\.e|etc|vs|approx|No|St|Dr|Mr|Ms|Mrs|U\.S|D\.C|p\.m|a\.m)\.)$")
_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[_*]*[A-Z0-9])")
_LIST = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_TABLE_RULE = re.compile(r"^\|?[\s:|-]+\|?$")


def split_sentences(block: str) -> list[str]:
    """Split one paragraph or list item into sentences without breaking on 'U.S.' or 'e.g.'."""
    out, start = [], 0
    for m in _BOUNDARY.finditer(block):
        head = block[start : m.start()]
        if _ABBREV.search(head.rstrip("\"')]")) or re.fullmatch(r"\s*\d+[.)]", head):
            continue
        out.append(head.strip())
        start = m.end()
    out.append(block[start:].strip())
    return [s for s in out if s]


def normalise(text: str) -> str:
    """Canonical form used to decide that two sentences are the same apart from formatting."""
    text = _LIST.sub("", text)
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"[*_`\\]+", "", text)
    text = re.sub(r"(?<=\w)[-\u2010-\u2015](?=\w)", "", text)  # re-booked == rebooked
    text = re.sub(r"\s*[-\u2010-\u2015]\s+", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text.strip(" .,:;!?\"'|")


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:20]


@dataclass(frozen=True)
class Chunk:
    doc: str
    heading: str
    sentences: tuple[str, ...]
    id: str = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "id", fingerprint(f"{self.doc}\n{self.heading}\n{self.text}"))

    @property
    def text(self) -> str:
        return " ".join(self.sentences)

    @property
    def indexed_text(self) -> str:
        return f"{self.heading}. {self.text}"


def chunk_markdown(doc: str, text: str, max_words: int = 110) -> list[Chunk]:
    """Split a markdown document on headings, then pack whole blocks up to max_words."""
    title = doc.rsplit("/", 1)[-1].removesuffix(".md").replace("-", " ").capitalize()
    stack: list[tuple[int, str]] = []
    chunks: list[Chunk] = []
    buf: list[str] = []
    words = 0

    def heading() -> str:
        parts = [h for _, h in stack]
        return " > ".join(parts) if parts else title

    def flush():
        nonlocal buf, words
        if buf:
            chunks.append(Chunk(doc, heading(), tuple(buf)))
        buf, words = [], 0

    for line in text.splitlines():
        line = line.strip()
        if not line or _TABLE_RULE.match(line):
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            level = len(m[1])
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m[2].strip(" #")))
            continue
        sents = split_sentences(line)
        n = len(line.split())
        # keep a list with the sentence that introduces it
        if words and words + n > max_words and not (buf and buf[-1].endswith(":")):
            flush()
        buf.extend(sents)
        words += n
    flush()
    return chunks


# --------------------------------------------------------------------------------------- facts
_NUMBER_WORDS = {
    w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())
}
_FACTS = {
    "contact": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|https?://\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:gov|com|org)\b"),
    "number": re.compile(r"#?\$?\d[\d,]*(?:\.\d+)?%?"),
}
_NEGATION = re.compile(r"\b(?:not|no|never|cannot|can't|don't|doesn't|won't|isn't|without|neither|nor|unless|except)\b")
_MODAL = re.compile(r"\b(?:must|may|should|can|only|required?|optional|eligible|need(?:s|ed)?|prohibited|allowed)\b")


def facts(sentence: str) -> dict[str, set[str]]:
    """Hard facts in a sentence: numbers, contacts, negation and obligation words."""
    s = sentence.lower()
    contacts = {c.rstrip(".,)") for c in _FACTS["contact"].findall(s)}
    rest = _FACTS["contact"].sub(" ", s)
    rest = re.sub(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", lambda m: _NUMBER_WORDS[m[1]], rest)
    numbers = {n.replace(",", "").rstrip(".") for n in _FACTS["number"].findall(rest)}
    return {
        "contact": contacts,
        "number": numbers,
        "negation": {"neg"} if _NEGATION.search(rest) else set(),
        "modal": set(_MODAL.findall(rest)),
    }


_STOP = set(
    """a an the of to in on at for from by with and or but if as is are was were be been being it its this that
these those you your we our they their he she his her i me my do does did has have had will would there here then than so
such into over under about up out off when where which who whom what how why also any all each more most other some very
just via per etc e.g i.e please note""".split()
)


def content_tokens(sentence: str) -> list[str]:
    toks = re.findall(r"[\w$#@%][\w.@%$'-]*", normalise(sentence))
    return [t.strip(".'") for t in toks if t.strip(".'") and t.strip(".'") not in _STOP]


def stem(token: str) -> str:
    """Small suffix stripper; enough to match 'approval' with 'approved' and 'rebooked' with 'rebook'."""
    for suf in (
        "ization",
        "ations",
        "ation",
        "ments",
        "ment",
        "ings",
        "ing",
        "ies",
        "ied",
        "als",
        "al",
        "ers",
        "er",
        "ed",
        "es",
        "s",
        "e",
    ):
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            return token[: -len(suf)]
    return token
