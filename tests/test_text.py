import pytest

from feedback_lens.text import detect_language, fold, redact


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("call me on 0500 000 000", "call me on [number]"),
        ("رقمي ٠٥٠٠٠٠٠٠٠٠", "رقمي [number]"),
        ("write to a.b@example.com now", "write to [email] now"),
        ("@some_user see https://example.com/x?y=1", "[user] see [link]"),
        ("membership 48213 costs 1500", "membership [number] costs 1500"),
        ("My name is sara and I want a refund", "My name is [name] and I want a refund"),
        ("my name is Sara Example. Hello", "my name is [name]. Hello"),
        ("Coach Omar was great", "Coach [name] was great"),
        ("the coach was great", "the coach was great"),
        ("اسمي محمد العمري وأريد الاشتراك", "اسمي [name] وأريد الاشتراك"),
        ("open 24/7 since 2019", "open 24/7 since 2019"),
    ],
)
def test_redact(raw, clean):
    assert redact(raw) == clean


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("How much is it?", "en"),
        ("كم السعر؟", "ar"),
        ("متى يفتح فرع Riyadh", "ar"),
        ("[user] شكرا", "ar"),
        ("👍 123", "unknown"),
        ("[link]", "unknown"),
        ("[name] شكرا", "ar"),
    ],
)
def test_detect_language(text, language):
    assert detect_language(text) == language


def test_fold_unifies_arabic_spelling():
    assert fold("إلغاءُ") == fold("الغاء")
    assert fold("حصة") == fold("حصه")
