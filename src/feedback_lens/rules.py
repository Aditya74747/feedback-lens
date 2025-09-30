"""Keyword backend. Needs no model, so it is instant and works anywhere."""

import re
from functools import cache

from .taxonomy import OTHER, load_taxonomy
from .text import fold

_ARABIC_PREFIX = r"(?:[وف]?(?:ال|بال|لل|كال|[بلك])?)"

NEGATIVE = """
bad worst terrible awful horrible poor rude dirty broken disappoint* frustrat* annoy* angry
unacceptable complain* problem* issue* never worse expensive crash* smell* crowded overcrowded
packed useless ignored twice wrong fail* shame waste
سيء* سيئ* اسوا زفت خربان* عطلان* وسخ* وسخه مشكله* مشاكل شكوي ازعاج زحمه مزدحم* غالي* للاسف
مستاء* محد ما حد غير مقبول تاخير يعلق ريحه تعبنا فشل
""".split()
POSITIVE = """
great good excellent amazing love loved best thank thanks perfect awesome friendly helpful
wonderful happy fantastic clean
ممتاز* رائع* شكرا جميل* افضل احب حلو* يعطيكم العافيه مشكورين محترم* راقي* نظيف*
""".split()
_QUESTION = re.compile(
    r"[?؟]|^(?:how|what|when|where|which|who|is|are|do|does|can i)\b"
    r"|(?<!\w)(?:هل|كم|بكم|متي|وين|كيف|ايش|وش)(?!\w)"
)
_REQUEST = re.compile(
    r"\b(?:please|pls|could you|can you|i want|i would like|i'd like|i need)\b"
    r"|(?<!\w)(?:ابغي|ابي|اريد|ارجو|الرجاء|لو سمحت\w*|نبي|نبغي|ممكن)(?!\w)"
)


@cache
def _pattern(keyword: str) -> re.Pattern:
    keyword = fold(keyword)
    ending = r"\w*" if keyword.endswith("*") else ""
    body = re.escape(keyword.rstrip("*"))
    prefix = _ARABIC_PREFIX if re.match(r"[\u0621-\u064a]", keyword) else ""
    return re.compile(rf"(?<!\w){prefix}{body}{ending}(?!\w)")


def _hits(folded: str, keywords) -> int:
    return sum(bool(_pattern(k).search(folded)) for k in keywords)


def classify(text: str, language: str = "") -> dict:
    """Return topic, intent, sentiment and an empty translation for one message."""
    folded = fold(text)
    scores = {t.id: _hits(folded, t.keywords) for t in load_taxonomy().topics}
    best = max(scores, key=scores.get)  # the first topic wins a tie
    topic = best if scores[best] else OTHER

    balance = _hits(folded, POSITIVE) - _hits(folded, NEGATIVE)
    sentiment = "positive" if balance > 0 else "negative" if balance < 0 else "neutral"

    if sentiment == "negative":
        intent = "complaint"
    elif _QUESTION.search(folded):
        intent = "question"
    elif _REQUEST.search(folded):
        intent = "request"
    else:
        intent = "praise" if sentiment == "positive" else "other"
    return {"topic": topic, "intent": intent, "sentiment": sentiment, "english": ""}
