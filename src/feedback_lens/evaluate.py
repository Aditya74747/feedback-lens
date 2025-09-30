"""Score a classifier against hand-labelled messages."""

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .pipeline import Classifier, analyse
from .text import detect_language, redact

FIELDS = ["topic", "intent", "sentiment"]


def evaluate(gold: pd.DataFrame, classify: Classifier, on_progress=lambda *_: None):
    """Return (scores, mistakes). A message the classifier failed on counts as wrong."""
    messages = pd.DataFrame({"text": gold["text"].map(redact)})
    messages["language"] = messages["text"].map(detect_language)
    predicted = analyse(messages, classify, on_progress).fillna({f: "failed" for f in FIELDS})

    scores = []
    for field in FIELDS:
        truth, guess = gold[field], predicted[field]
        row = {
            "label": field,
            "accuracy": accuracy_score(truth, guess),
            "macro_f1": f1_score(
                truth, guess, average="macro", labels=sorted(set(truth)), zero_division=0
            ),
        }
        for language in ("ar", "en"):
            mask = messages["language"] == language
            row[f"accuracy_{language}"] = accuracy_score(truth[mask], guess[mask])
        scores.append(row)

    wrong = predicted[FIELDS].ne(gold[FIELDS]).any(axis=1)
    mistakes = gold.loc[wrong, ["text", *FIELDS]].join(predicted[FIELDS].add_prefix("predicted_"))
    return pd.DataFrame(scores), mistakes
