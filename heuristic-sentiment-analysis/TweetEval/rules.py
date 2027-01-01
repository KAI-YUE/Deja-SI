"""Hand-written rules: tweet spelling, and how sentiment words combine."""
import html
import re
from functools import lru_cache

import numpy as np

from lexicon import (BAD_PHRASES, BOOSTERS, CRITICISM, GOOD_PHRASES, NEGATORS, NEUTRAL_CUES, PRAISE, STRONG_CRITICISM,
                     STRONG_PRAISE)

WORDS = {w: v for v, ws in ((1, PRAISE), (-1, CRITICISM), (2, STRONG_PRAISE), (-2, STRONG_CRITICISM)) for w in ws}
CUES, NOT, MORE = set(NEUTRAL_CUES), set(NEGATORS), set(BOOSTERS)
GOOD, BAD = ([re.compile(p) for p in ps] for ps in (GOOD_PHRASES, BAD_PHRASES))
HAPPY = re.compile(r"^(?:[:;=8x]['`]?[-o^]?[)\]dp3*]+|[(\[]+[-o^]?[:;=]|<3+|\^[_.]*\^|xd+|:-?\*)$", re.I)
UNHAPPY = re.compile(r"^(?:[:;=]['`]?[-o^]?[(\[/\\|@$c]+|[)\]]+[-o^]?[:;=]|</3+|-[_.]+-|d:|>[_.]?<|t[_.]t)$", re.I)
TOKEN = re.compile(r"""(?:[:;=8][-o^'`]{0,2}[)\](\[dDpP3*/\\|@$c]+(?!\w)|[xX]D+\b|</?3+|\^[_.]*\^|-[_.]+-|T[_.]T)
                       |https?\S*|@\w+|\#\w+|\d+(?:[:.,]\d+)*(?:st|nd|rd|th|am|pm)?|[A-Za-z]+(?:['’][A-Za-z]+)*(?:-[A-Za-z]+)*
                       |\.{2,}|[!?]+|[^\s\w]|\w+""", re.X)
SUFFIXES = [("fully", ""), ("ingly", "ing"), ("edly", "ed"), ("ly", ""), ("ness", ""), ("iest", "y"), ("ier", "y"),
            ("ies", "y"), ("est", ""), ("er", ""), ("ing", ""), ("in", ""), ("ed", ""), ("es", ""), ("s", ""), ("y", "")]


def clean(s):
    """Undo escapes such as \\u2019 and &amp; that are left in the data."""
    s = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), s)
    s = html.unescape(html.unescape(s)).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"@\w+", "@user", re.sub(r"https?\S*", "http", s))  # who is named or linked never matters
    return s.replace('""', '"').replace("\\n", " ").replace('\\"', '"').strip().strip('"')


@lru_cache(None)
def polarity(w):
    """Sentiment of one lower-case word, also through its ending, stretched letters or hashtag."""
    if w in WORDS:
        return WORDS[w]
    if HAPPY.match(w):
        return 1.5
    if UNHAPPY.match(w):
        return -1.5
    short = re.sub(r"(.)\1{2,}", r"\1\1", w), re.sub(r"(.)\1{1,}", r"\1", w)
    if re.search(r"(.)\1\1", w):
        for x in short:
            if x in WORDS:
                return WORDS[x] * 1.3
    if w.startswith("#") and len(w) > 4:
        h = w[1:]
        if polarity(h):
            return polarity(h)
        inside = [x for x in WORDS if len(x) > 4 and (h.startswith(x) or h.endswith(x))]
        return WORDS[max(inside, key=len)] if inside else 0
    for end, new in SUFFIXES:
        if w.endswith(end) and len(w) - len(end) > 2:
            r = w[:-len(end)] + new
            for x in (r, r + "e", r[:-1] if r[-1] == r[-2] else r):
                if x in WORDS:
                    return WORDS[x]
    return 0


@lru_cache(100000)
def parse(s):
    """Words as written, in lower case, and which of them are negated."""
    raw = TOKEN.findall(clean(s))
    low = [x.lower() for x in raw]
    negated, left = [], 0
    for x in low:
        if re.match(r"^[.,;:!?]+$", x) or x == "but":
            left = 0
        negated.append(left > 0)
        left = 4 if x in NOT or x.endswith("n't") else max(0, left - 1)
    return raw, low, negated


@lru_cache(100000)
def summary(s):
    """The rules' view of a tweet, as numbers."""
    raw, w, neg = parse(s)
    n, text = max(1, len(w)), " ".join(w)
    v = []
    for i, x in enumerate(w):
        a = polarity(x)
        if a and i and w[i - 1] in MORE:
            a *= 1.4
        if a and len(raw[i]) > 2 and raw[i].isupper() and not text.isupper():
            a *= 1.3
        v.append(-.6 * a if neg[i] else a)
    turn = max([i for i, x in enumerate(w) if x in ("but", "however", "though", "yet")], default=-1)
    good, bad = sum(a for a in v if a > 0), -sum(a for a in v if a < 0)
    seen = [a for a in v if a] or [0]
    gp, bp = sum(p.search(text) is not None for p in GOOD), sum(p.search(text) is not None for p in BAD)
    caps = sum(len(x) > 2 and x.isupper() for x in raw)
    names = sum(x[0].isupper() and not x.isupper() for x in raw[1:])
    return [good, bad, good - bad, np.sign(good - bad), good > 0, bad > 0, good > 0 and bad > 0, good + bad == 0,
            max(v + [0]), min(v + [0]), seen[0], seen[-1], sum(v[turn + 1:]) if turn >= 0 else 0, turn >= 0,
            gp, bp, gp + good > 0, bp + bad > 0, sum(neg) > 0, sum(x in NOT for x in w),
            text.count("!"), "!" in text, text.count("?"), "?" in text, w[-1:] == ["?"], "..." in text,
            any(HAPPY.match(x) for x in w), any(UNHAPPY.match(x) for x in w),
            caps, caps > 2, caps > n / 2, bool(re.search(r"([a-z])\1\1", text)),
            sum(x in CUES for x in w), sum(x[0].isdigit() for x in w), names / n,
            text.count("@user"), w[0:1] == ["@user"], sum(x[0] == "#" for x in w), '"' in text, n / 20,
            any(x in ("i", "my", "me", "i'm", "im") for x in w), any(x in ("you", "u", "your") for x in w),
            any(x in ("they", "them", "their", "these", "people") for x in w)]


def tokens(s):
    """Words, pairs, triples and gapped pairs, with negated copies and sentiment tags."""
    raw, w, neg = parse(s)
    w = ["0" * len(x) if x.isdigit() else re.sub(r"([a-z])\1{2,}", r"\1\1\1", x) for x in w]
    out = []
    for i, x in enumerate(w):
        out.append(x)
        if neg[i]:
            out.append("NOT_" + x)
        if x[0] == "#":
            out.append(x[1:])
        if polarity(x):
            out.append(f"TAG{int(polarity(x))}{'n' if neg[i] else ''}")
        for k in (1, 2, 3):
            if i + k < len(w):
                out.append(x + " " + w[i + 1] if k == 1 else " ".join(w[i:i + 3]) if k == 2 else x + " _ " + w[i + 2])
    return out + ["<s> " + w[0], w[-1] + " </s>"] if w else out


def letters(s):
    """Letter groups inside words, for spelling variants."""
    t = " ".join(parse(s)[1])
    return [y[i:i + n] for x in t.split() for y in (f"<{x}>",) for n in (3, 4, 5) for i in range(len(y) - n + 1)]
