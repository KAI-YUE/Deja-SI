"""Hand-written rules: how sentiment words combine in a sentence."""
import re
from functools import lru_cache

import numpy as np

from lexicon import BAD_PHRASES, GOOD_PHRASES, NEGATORS, WORDS

GOOD = [re.compile(p) for p in GOOD_PHRASES]
BAD = [re.compile(p) for p in BAD_PHRASES]
CLAUSE_END = set(", . ; : -- ( ) ! ? but and".split())
TURNS = {"but", "yet", "however", "nevertheless", "nonetheless", "still"}
CONCESSIONS = {"although", "though", "while", "despite", "if", "even"}
SUFFIXES = [("fully", ""), ("lessly", "less"), ("ingly", "ing"), ("edly", "ed"), ("ly", ""), ("ness", ""),
            ("iest", "y"), ("ier", "y"), ("ies", "y"), ("est", ""), ("er", ""), ("ing", ""), ("ed", ""),
            ("es", ""), ("s", ""), ("ity", ""), ("ful", "")]
PREFIX = re.compile(r"^(un|dis|mis|over)(?=\w{4,})")
UNREAL = re.compile(r"\b(could|should|would|might|must) (have|'ve)\b"
                    r"|\b(supposed|tries|try|trying|attempts?|wants?|intended|meant|pretends|aims|strains|hoping|hopes) (to|for)\b"
                    r"|\bif (only|it|you|they|the)\b|\btoo\b|\bless than\b|\brather than\b|\binstead of\b|\bas (if|though)\b")
SPLIT = re.compile(r"(?<= )(?:,|;|:|--|\.\.\.|\.|but|and|although|though|while|because|if|that|which|who|than|with)(?= )")


@lru_cache(None)
def polarity(w):
    """Sentiment of one word, from the list or from a listed word it is built on."""
    if w in WORDS:
        return WORDS[w]
    for end, new in SUFFIXES:
        if w.endswith(end) and len(w) - len(end) > 2:
            r = w[:-len(end)] + new
            for x in (r, r + "e", r[:-1] if len(r) > 3 and r[-1] == r[-2] else r):
                if x in WORDS:
                    return WORDS[x]
    if "-" in w and len(w) > 3:
        parts = [polarity(x) for x in w.split("-") if x]
        if any(parts):
            return max(-2, min(2, sum(parts)))
    if w.endswith("less") and len(w) > 6:
        return -1
    if PREFIX.match(w) and not w.startswith("under") and polarity(PREFIX.sub("", w)) > 0:
        return -1
    return 0


def parse(s):
    """Words, which of them are negated, and where the clause that carries the verdict starts."""
    w = s.split()
    negated, left = [], 0
    for x in w:
        if x in CLAUSE_END:
            left = 0
        negated.append(left > 0)
        left = 6 if x in NEGATORS else max(0, left - 1)
    turn = max([i for i, x in enumerate(w) if x in TURNS and i > 0], default=-1)
    for i, x in enumerate(w):  # "although X , Y": the verdict is in Y
        if x in CONCESSIONS and (i == 0 or w[i - 1] in ",.;:--") and "," in w[i:]:
            turn = max(turn, w.index(",", i))
    return w, negated, turn


def summary(s):
    """The rules' view of a sentence, as numbers. The first one alone is a usable classifier."""
    w, negated, turn = parse(s)
    raw = [polarity(x) for x in w]
    v = [-.6 * a if n else a for a, n in zip(raw, negated)]
    good, bad, root = sum(a for a in v if a > 0), -sum(a for a in v if a < 0), max(1, len(w)) ** .5
    after = sum(v[turn + 1:]) if turn >= 0 else 0
    before = sum(v[:turn]) if turn >= 0 else 0
    seen = [a for a in v if a] or [0]
    unreal = UNREAL.search(s)
    start = len(s[:unreal.start()].split()) if unreal else len(w)
    return [good - bad, (good - bad) / root, good / root, bad / root, np.sign(good - bad),
            after, before, np.sign(after), seen[0], seen[-1], max(v + [0]), min(v + [0]), sum(v[start:]),
            sum(a for a, n in zip(raw, negated) if n and a > 0), sum(a for a, n in zip(raw, negated) if n and a < 0),
            sum(x in NEGATORS for x in w) / root, unreal is not None, turn >= 0, "?" in w, "!" in w, "..." in w,
            "too" in w, any(x in ("would", "could", "should") for x in w), len(w) / 20,
            sum(p.search(s) is not None for p in GOOD), sum(p.search(s) is not None for p in BAD)]


def tokens(s, sentiment_tags=False, phrases=False):
    """Words, word pairs, and copies marked as negated or as before/after a turn."""
    w, negated, turn = parse(s)
    out = []
    if phrases:
        out += [f"GOOD{i}" for i, p in enumerate(GOOD) if p.search(s)] + [f"BAD{i}" for i, p in enumerate(BAD) if p.search(s)]
    for i, x in enumerate(w):
        out.append(x)
        if negated[i]:
            out.append("NOT_" + x)
        if turn >= 0:
            out.append(("BEFORE_" if i < turn else "AFTER_") + x)
        if i + 1 < len(w):
            out.append(x + " " + w[i + 1])
        if sentiment_tags and polarity(x):
            out.append(f"TAG{polarity(x)}{'n' if negated[i] else ''}")
    return out


def letters(s):
    """Letter groups inside longer words, so unseen words can borrow from their relatives."""
    return [y[i:i + n] for x in s.split() if len(x) > 3 for y in (f"<{x}>",)
            for n in (3, 4, 5, 6) for i in range(len(y) - n + 1)]


def pieces(s):
    """The clauses of a sentence, and its halves and thirds."""
    clauses = [x.strip() for x in SPLIT.split(f" {s} ") if len(x.strip()) > 2] or [s]
    w = s.split()
    n = len(w)
    cuts = [(0, n // 2), (n // 2, n), (0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)]
    return clauses, [" ".join(w[a:b]) or s for a, b in cuts]
