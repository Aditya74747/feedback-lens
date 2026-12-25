"""Run a classifier over a set of messages."""

from collections.abc import Callable

import pandas as pd

LABELS = ["topic", "intent", "sentiment", "english"]
Classifier = Callable[[str, str], dict | None]
TEXT_COLUMNS = ["text", "english"]


def hide_text(results: pd.DataFrame) -> pd.DataFrame:
    """Drop what customers wrote and keep the labels, so the result is safer to share."""
    return results.drop(columns=TEXT_COLUMNS, errors="ignore")


def complaint_changes(results: pd.DataFrame) -> pd.DataFrame:
    """Compare complaints per topic in the second half of the period with the first half."""
    days = (results["date"].max() - results["date"].min()).days + 1
    # An odd number of days leaves the middle day out, so both halves are equally long.
    half = pd.Timedelta(days=days // 2)
    complaints = results[results["intent"] == "complaint"]
    earlier = complaints["date"] < results["date"].min() + half
    later = complaints["date"] > results["date"].max() - half
    table = pd.DataFrame(
        {
            "earlier": complaints[earlier]["topic"].value_counts(),
            "later": complaints[later]["topic"].value_counts(),
        }
    )
    table = table.fillna(0).astype(int).rename_axis("topic").reset_index()
    table["change"] = table["later"] - table["earlier"]
    return table.sort_values("change", ascending=False, ignore_index=True)


def analyse(
    messages: pd.DataFrame,
    classify: Classifier,
    on_progress: Callable[[int, int], None] = lambda done, total: None,
) -> pd.DataFrame:
    """Add topic, intent, sentiment and english columns.

    Each distinct text is classified once and the answer copied to every row that has it, so
    message counts stay right. Rows the classifier could not label are left empty.
    """
    distinct = messages[["text", "language"]].drop_duplicates("text")
    answers = {}
    for done, (text, language) in enumerate(distinct.itertuples(index=False), start=1):
        answers[text] = classify(text, language) or dict.fromkeys(LABELS)
        on_progress(done, len(distinct))
    labels = pd.DataFrame(
        [answers[t] for t in messages["text"]], index=messages.index, columns=LABELS
    )
    return messages.join(labels)
