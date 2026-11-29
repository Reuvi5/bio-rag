"""Small, dependency-free text helpers shared by the rest of the pipeline.

Everything here is pure and deterministic so that chunk IDs, BM25 scores and
audit results are reproducible across runs and machines.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = [
    "normalize_text",
    "tokenize",
    "stem",
    "stems",
    "split_sentences",
    "slugify",
    "content_tokens",
    "content_stems",
    "STOPWORDS",
]

_WS_RUN = re.compile(r"[ \t  -   　]+")
_BLANK_RUN = re.compile(r"\n{3,}")
_TRAILING_WS = re.compile(r"[ \t]+\n")
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SLUG_STRIP = re.compile(r"[^a-z0-9]+")

# Sentence boundary: terminal punctuation, optional quote/bracket, then
# whitespace followed by something that can start a sentence. Common
# abbreviations are protected below.
# A sentence ends at terminal punctuation, optionally followed by a closing
# quote and by any citation markers the model attached, and then by whitespace
# or the end of the line. Citations must be swallowed into the sentence they
# belong to: the audit decides whether a sentence is sourced by looking at the
# citations inside it, so a marker that landed in the next sentence would make
# one sentence look uncited and the next look doubly cited.
_SENT_END = re.compile(
    r"""
    [.!?]["')\]]?                  # terminal punctuation, maybe a closing quote
    (?:\s*\[[^\[\]]{1,160}\])*     # trailing citation markers, if any
    (?=\s|$)                       # followed by whitespace or end of line
    """,
    re.VERBOSE,
)
_TRAILING_CITES = re.compile(r"(?:\s*\[[^\[\]]{1,160}\])+\s*$")

_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "rev", "hon", "st", "sr", "jr",
    "capt", "col", "gen", "lt", "sgt", "gov", "pres", "esq",
    "vs", "etc", "al", "ca", "cf", "ibid", "viz", "approx",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "no", "vol", "pp", "ed", "eds", "fig", "inc", "ltd", "co",
    "u.s", "u.k", "a.m", "p.m", "b.c", "a.d", "ph.d", "m.a", "b.a",
}

# Function words plus the interrogatives and framing verbs that the 20 query
# templates are built from ("what", "did", "about", "like"). Those carry no
# information about whether a chunk answers the question, and a rare one can
# otherwise score high enough on its own to drag an off-topic chunk through the
# relevance gate.
STOPWORDS = frozenset(
    """
    a about above after again all also am an and any are as at be because been before
    being between both but by can cannot could did do does doing done down during each
    few for from further had has have having he her here hers herself him himself his
    how i if in into is it its itself just like me more most much must my myself no nor
    not now of off on once only or other others ought our ours ourselves out over own
    same she should so some such than that the their theirs them themselves then there
    these they this those through to too under until up upon very was we were what when
    where whether which while who whom whose why will with would you your yours yourself
    """.split()
)

# Suffix rewrites applied in order, longest first. Approximate by design: the
# goal is that "marry", "married" and "marries" agree, not linguistic truth.
_SUFFIX_RULES: tuple[tuple[str, str], ...] = (
    ("ousness", "ous"), ("iveness", "ive"), ("fulness", "ful"),
    ("ization", "ize"), ("ational", "ate"),
    ("iness", "y"), ("sses", "ss"), ("iest", "y"), ("ying", "y"),
    ("ies", "y"), ("ied", "y"), ("ier", "y"),
    ("ments", "ment"), ("ingly", ""), ("edly", ""),
    ("ing", ""), ("ed", ""), ("ly", ""), ("es", ""), ("s", ""),
)
_MIN_STEM = 3


def normalize_text(text: str) -> str:
    """Canonicalise whitespace and unicode without destroying paragraphs.

    Guarantees, relied on by :mod:`app.chunking`:

    * the result is NFC-normalised,
    * no carriage returns, no tabs, no exotic spaces,
    * runs of blank lines collapse to exactly one blank line,
    * no leading or trailing whitespace overall,
    * applying the function twice changes nothing (it is idempotent).
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", "\n").replace(" ", "\n\n")
    text = _WS_RUN.sub(" ", text)
    text = _TRAILING_WS.sub("\n", text)
    text = _BLANK_RUN.sub("\n\n", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, with possessives folded onto the bare noun.

    ``"Marlowe's"`` becomes ``marlowe``. This matters more than it looks: the
    query templates say "{person}'s parents", and if the possessive form did
    not fold onto the name, the subject's own name would survive the filter
    that keeps it out of the relevance gate.
    """
    out = []
    for token in _WORD.findall(text.lower()):
        if token.endswith("'s") and len(token) > 2:
            token = token[:-2]
        out.append(token.rstrip("'"))
    return [t for t in out if t]


def stem(token: str) -> str:
    """Reduce a token to a crude stem so inflections of a word agree.

    Deliberately simple and deliberately approximate. Retrieval and support
    scoring both need "marry" to match "married"; neither needs a linguist.
    Short tokens are left alone, since stemming them loses more than it gains.
    """
    if len(token) <= _MIN_STEM:
        return token
    out = token
    # Run the rules to a fixed point: "siblings" loses its plural to become
    # "sibling", which must then lose "ing" exactly as a bare "sibling" would.
    # Applying one rule and stopping would leave the two forms disagreeing,
    # and would make the function non-idempotent.
    for _pass in range(3):
        before = out
        for suffix, replacement in _SUFFIX_RULES:
            if out.endswith(suffix) and len(out) - len(suffix) + len(replacement) >= _MIN_STEM:
                out = out[: len(out) - len(suffix)] + replacement
                break
        if out == before:
            break
    # travelled -> travell -> travel; passed -> pass -> pas (consistently).
    if len(out) > _MIN_STEM and out[-1] == out[-2] and out[-1] not in "aeiou":
        out = out[:-1]
    # marry -> marri, so it meets married -> marry -> marri.
    if out.endswith("y") and len(out) > _MIN_STEM:
        out = out[:-1] + "i"
    return out


def stems(text: str) -> list[str]:
    """Stemmed tokens, in order."""
    return [stem(t) for t in tokenize(text)]


def content_tokens(text: str) -> list[str]:
    """Tokens with stopwords and single characters removed."""
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def content_stems(text: str) -> list[str]:
    """Stems of the content words, which is what topical overlap is measured on."""
    return [stem(t) for t in content_tokens(text)]


def _ends_with_abbreviation(fragment: str) -> bool:
    tail = _TRAILING_CITES.sub("", fragment).rstrip()
    if not tail.endswith("."):
        return False
    word = re.split(r"[\s(\[\"']", tail)[-1].rstrip(".").lower()
    if word in _ABBREV:
        return True
    # Single initials such as "J." or acronyms such as "U.S.A."
    return bool(re.fullmatch(r"(?:[a-z]\.)+[a-z]?", word + ".")) and len(word) <= 3


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences, keeping markdown headings as their own unit.

    Deliberately conservative: the audit counts sentences, so over-splitting
    would inflate the number of "uncited" fragments and under-splitting would
    let an unsourced claim ride along inside a cited sentence.
    """
    if not text or not text.strip():
        return []

    # Prose arrives hard-wrapped: a sentence routinely spans two or three
    # lines, and Wikipedia extracts separate paragraphs with a single newline.
    # So consecutive non-heading lines are rejoined into one block before
    # splitting; treating every line break as a sentence end would shred one
    # sentence into fragments and make the audit count claims that are really
    # halves of other claims.
    blocks: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            blocks.append(" ".join(buffer))
            buffer.clear()

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            flush()
            continue
        if line.startswith("#") or line.startswith("---"):
            flush()
            blocks.append(line)
            continue
        buffer.append(line)
    flush()

    out: list[str] = []
    for block in blocks:
        if block.startswith("#") or block.startswith("---"):
            out.append(block)
            continue

        pieces: list[str] = []
        cursor = 0
        for match in _SENT_END.finditer(block):
            piece = block[cursor : match.end()].strip()
            if piece:
                pieces.append(piece)
            cursor = match.end()
        tail = block[cursor:].strip()
        if tail:
            pieces.append(tail)

        merged: list[str] = []
        for piece in pieces:
            if merged and _ends_with_abbreviation(merged[-1]):
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)
        out.extend(p.strip() for p in merged if p.strip())
    return out


def slugify(value: str, *, max_length: int = 60) -> str:
    """ASCII slug suitable for filenames, document IDs and run directories."""
    value = unicodedata.normalize("NFKD", value or "")
    value = value.encode("ascii", "ignore").decode("ascii").lower()
    value = _SLUG_STRIP.sub("-", value).strip("-")
    if len(value) > max_length:
        value = value[:max_length].rstrip("-")
    return value or "untitled"
