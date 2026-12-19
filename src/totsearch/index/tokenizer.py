"""Tokenizer shared by indexing and querying: lowercase, alphanumeric tokens,
stopword removal, Porter stemming (cached per distinct word)."""
from __future__ import annotations

import re

import snowballstemmer

_TOKEN = re.compile(r"[a-z0-9]+")
_stemmer = snowballstemmer.stemmer("porter")
_cache: dict[str, str] = {}

# Standard English stopwords (Lucene/NLTK-style).
STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most
my myself no nor not now of off on once only or other our ours ourselves out over own same she should
so some such than that the their theirs them themselves then there these they this those through to
too under until up very was we were what when where which while who whom why will with would you your
yours yourself yourselves s t d ll m o re ve y
""".split())


def stem(word: str) -> str:
    s = _cache.get(word)
    if s is None:
        s = _cache[word] = _stemmer.stemWord(word)
    return s


def tokenize(text: str) -> list[str]:
    return [stem(w) for w in _TOKEN.findall(text.lower()) if w not in STOPWORDS]
