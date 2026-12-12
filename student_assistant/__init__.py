"""Extractive student assistant: QA, summarisation and MCQs over your own notes.

No generative model and no external API are used; see README.md.
"""

from .core import Answer, MCQ, StudyAssistant
from .text import split_sentences, tokenize
from .tfidf import TfidfVectorizer, cosine_similarity

__all__ = [
    "Answer",
    "MCQ",
    "StudyAssistant",
    "TfidfVectorizer",
    "cosine_similarity",
    "split_sentences",
    "tokenize",
]

__version__ = "1.0.0"
