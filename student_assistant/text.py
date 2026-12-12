"""Text utilities: tokenisation and sentence splitting (standard library only)."""

from __future__ import annotations

import re

# A small, explicit English stopword list. Kept in code (not downloaded) so the
# project works offline and behaves identically everywhere.
STOPWORDS = frozenset(
    """
    a an the and or but if then else when while of at by for with about against
    between into through during before after above below to from up down in out
    on off over under again further once here there all any both each few more
    most other some such no nor not only own same so than too very can will just
    should now i you he she it we they them his her its our their this that these
    those am is are was were be been being have has had having do does did doing
    would could shall may might must as also what which who whom how why where
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z][a-z'-]*")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Lowercase word tokens. Numbers and punctuation are dropped.

    >>> tokenize("The Cat sat.")
    ['cat', 'sat']
    """
    tokens = [t.strip("'-") for t in _TOKEN_RE.findall(text.lower())]
    tokens = [t for t in tokens if len(t) > 1]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences.

    Simple rule-based splitter: a boundary is sentence-ending punctuation
    followed by whitespace and a capital/digit. Abbreviations such as "e.g."
    can cause a false split; that is a documented limitation.
    """
    if not text or not text.strip():
        return []
    # Drop Markdown-style heading/comment lines so titles are not treated
    # as note sentences.
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    # Treat blank lines as paragraph breaks, single newlines as spaces.
    paragraphs = re.split(r"\n\s*\n", "\n".join(lines).strip())
    sentences: list[str] = []
    for paragraph in paragraphs:
        flat = re.sub(r"\s+", " ", paragraph).strip()
        if not flat:
            continue
        for part in _SENTENCE_BOUNDARY_RE.split(flat):
            part = part.strip()
            # Skip headings / fragments with no real words.
            if len(tokenize(part, remove_stopwords=False)) >= 3:
                sentences.append(part)
    return sentences
