"""Text helpers: PII redaction, Arabic normalisation and language detection."""

import re

_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_HANDLE = re.compile(r"(?<!\w)@\w+")
# Nine or more digits, optionally separated: phone numbers, national IDs, card numbers.
# \d also matches Arabic-Indic digits.
_LONG_NUMBER = re.compile(r"\+?\d(?:[\s\-()]{0,2}\d){8,}")

# Shorter unbroken runs, such as membership or booking numbers. Four digits are left for prices
# and years.
_ID_NUMBER = re.compile(r"\d{5,}")
# Names are only recognised where the wording gives them away.
_NAME = re.compile(
    r"""
    (?P<cue>
        \b(?i:my\ (?:full\ )?name\ is|my\ name's)\s+
      | \b(?i:mr|mrs|ms|dr|coach|captain|trainer)\b\.?\s+(?=[A-Z][a-z])
      | (?<!\w)(?:اسمي|إسمي)\s+
    )
    (?P<name>
        [^\W\d_][\w'’-]*
        (?:\s+(?:[A-Z][a-z][\w'’-]*|(?:ال|آل\ |بن\ )[\u0621-\u064a]+))*
    )
    """,
    re.X,
)

_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u0640]")
_ARABIC = re.compile(r"[\u0621-\u064a\u066e-\u06d3]")
_LATIN = re.compile(r"[A-Za-z]")
_ARABIC_FOLD = str.maketrans("أإآٱىةؤئ", "اااايهوي")


def redact(text: str) -> str:
    """Replace links, emails, handles, long numbers and introduced names with placeholders.

    Names are found after phrases like "my name is" or "Coach". Other names and street addresses
    are not found.
    """
    text = _URL.sub("[link]", text)
    text = _EMAIL.sub("[email]", text)
    text = _HANDLE.sub("[user]", text)
    text = _LONG_NUMBER.sub("[number]", text)
    text = _ID_NUMBER.sub("[number]", text)
    text = _NAME.sub(r"\g<cue>[name]", text)
    return re.sub(r"\s+", " ", text).strip()


def fold(text: str) -> str:
    """Lowercase and unify Arabic spelling variants so keywords match reliably."""
    return _DIACRITICS.sub("", text).translate(_ARABIC_FOLD).lower()


def detect_language(text: str) -> str:
    """Return "ar", "en" or "unknown" from the script the message is written in.

    Placeholders added by `redact` are ignored. Any Latin-script text counts as "en".
    """
    text = re.sub(r"\[(?:link|email|user|number|name)\]", "", text)
    arabic, latin = len(_ARABIC.findall(text)), len(_LATIN.findall(text))
    if arabic + latin == 0:
        return "unknown"
    return "ar" if arabic >= 0.3 * (arabic + latin) else "en"
