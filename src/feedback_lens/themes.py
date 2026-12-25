"""Group messages by wording, to find subjects the taxonomy does not cover yet."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .text import fold

_ARABIC_STOP_WORDS = """
في من على عن الى مع هذا هذه هل ما لا يا او ان انا انتم كل بعد قبل لو كم وين متى كيف السلام
عليكم ورحمة الله وبركاته هو هي كان لكن عندي عندكم لكم لي
""".split()
_PLACEHOLDERS = ["link", "email", "user", "number", "name"]


def find_themes(texts: pd.Series, n_themes: int = 6, n_terms: int = 5) -> pd.DataFrame:
    """Return one row per theme: size, characteristic terms and the most typical message."""
    texts = texts.dropna().reset_index(drop=True)
    n_themes = min(n_themes, texts.map(fold).nunique())
    if n_themes < 2:
        raise ValueError("Not enough different messages to group.")
    stop_words = [*ENGLISH_STOP_WORDS, *map(fold, _ARABIC_STOP_WORDS), *_PLACEHOLDERS]
    vectorizer = TfidfVectorizer(
        preprocessor=fold, stop_words=stop_words, ngram_range=(1, 2), sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(texts)
    model = KMeans(n_clusters=n_themes, n_init=10, random_state=0).fit(matrix)
    terms = vectorizer.get_feature_names_out()
    distances = model.transform(matrix)

    rows = []
    for theme, centre in enumerate(model.cluster_centers_):
        members = model.labels_ == theme
        top = [terms[i] for i in centre.argsort()[::-1][:n_terms] if centre[i] > 0]
        typical = texts[members].iloc[distances[members, theme].argmin()]
        rows.append({"messages": int(members.sum()), "terms": ", ".join(top), "example": typical})
    return pd.DataFrame(rows).sort_values("messages", ascending=False, ignore_index=True)
