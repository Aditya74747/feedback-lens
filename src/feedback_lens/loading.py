"""Read a social-inbox CSV export and reduce it to one row per customer message."""

import re
from dataclasses import dataclass

import pandas as pd

from .text import detect_language, redact

DATE_FORMATS = [
    f"{day}{time}"
    for day in ("%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d.%m.%Y")
    for time in ("", " %H:%M", " %H:%M:%S", " %I:%M %p")
] + ["%Y-%m-%dT%H:%M:%S"]
REQUIRED = ["Type", "Network", "Message"]
REPLY_TEXT, REPLY_ID = "In Response To: Message", "In Response To: Message ID"


class ExportError(ValueError):
    """The export can't be read as given."""


@dataclass
class LoadReport:
    rows_read: int
    without_text: int
    messages: int
    duplicates_removed: int = 0
    recovered_from_replies: int = 0

    def __str__(self) -> str:
        return (
            f"{self.rows_read} rows read, {self.duplicates_removed} duplicates removed, "
            f"{self.recovered_from_replies} messages recovered from replies, "
            f"{self.without_text} without text skipped, {self.messages} customer messages kept"
        )


def read_csv(source) -> pd.DataFrame:
    """Read a CSV path or uploaded file with every value as text."""
    # Message IDs are too long for floats, so nothing may be converted here.
    raw = pd.read_csv(source, dtype=str, encoding="utf-8-sig")
    raw.columns = [re.sub(r"\s+", " ", c).strip() for c in raw.columns]
    return raw


def matching_date_formats(values: pd.Series) -> list[str]:
    """Return every known format that fits all the values. More than one means ambiguous."""
    distinct = pd.Series(values.unique())
    return [
        f for f in DATE_FORMATS if pd.to_datetime(distinct, format=f, errors="coerce").notna().all()
    ]


def parse_dates(values: pd.Series, date_format: str | None = None) -> pd.Series:
    """Parse to whole days. Raise rather than guess or silently drop rows."""
    if date_format is None:
        fitting = matching_date_formats(values)
        if len(fitting) > 1:
            raise ExportError(
                f"The dates could be read in more than one way: {', '.join(fitting)}. "
                "Choose the right date format."
            )
        if not fitting:
            raise ExportError(
                f"The date format was not recognised, for example {values.iloc[0]!r}. "
                "Give the date format, such as %d/%m/%Y %H:%M."
            )
        date_format = fitting[0]
    dates = pd.to_datetime(values, format=date_format, errors="coerce")
    if dates.isna().any():
        raise ExportError(
            f"{int(dates.isna().sum())} of {len(values)} timestamps don't match the date format "
            f"{date_format!r}, for example {values[dates.isna()].iloc[0]!r}."
        )
    return dates.dt.normalize()


def timestamp_column(raw: pd.DataFrame) -> str | None:
    return next((c for c in raw.columns if re.fullmatch(r"Timestamp( \(.+\))?", c)), None)


def is_inbox_export(raw: pd.DataFrame) -> bool:
    return timestamp_column(raw) is not None and set(REQUIRED) <= set(raw.columns)


def load_table(
    raw: pd.DataFrame, text_column: str, date_column: str, date_format: str | None = None
) -> tuple[pd.DataFrame, LoadReport]:
    """Load any table with one customer message per row. Same result as `load_export`."""
    for column in (text_column, date_column):
        if column not in raw.columns:
            raise ExportError(f"There is no column {column!r}. Found: {', '.join(raw.columns)}")
    if raw.empty:
        raise ExportError("The file has no rows.")
    messages = pd.DataFrame(
        {
            "date": parse_dates(raw[date_column], date_format),
            "network": raw.get("Network", "Not given"),
            "message_type": raw.get("Message Type", "Not given"),
            "text": raw[text_column],
        }
    )
    return _finish(messages, rows_read=len(raw))


def load_export(
    raw: pd.DataFrame, date_format: str | None = None
) -> tuple[pd.DataFrame, LoadReport]:
    """Return customer messages with columns date, network, message_type, language, text.

    Incoming rows are customer messages. A Sent row is the company's reply; the message it
    answers is used only if that message is not in the export already, so a conversation is
    never counted twice. Customer names are never read into the result.
    """
    missing = [c for c in REQUIRED if c not in raw.columns]
    stamp = timestamp_column(raw)
    if stamp is None:
        missing.append("Timestamp")
    if missing:
        raise ExportError(
            f"This is not a social-inbox export; it has no {', '.join(missing)} column. "
            "For other files, choose the text and date columns."
        )
    if raw.empty:
        raise ExportError("The file has no rows.")
    raw = raw.assign(date=parse_dates(raw[stamp], date_format))
    for optional in ("Message Type", "Message ID", REPLY_TEXT, REPLY_ID):
        if optional not in raw.columns:
            raw[optional] = pd.NA

    dates = pd.to_datetime(raw[stamp], format=date_format, errors="coerce")
    if dates.isna().any():
        example = raw.loc[dates.isna(), stamp].iloc[0]
        raise ExportError(
            f"{int(dates.isna().sum())} of {len(raw)} timestamps don't match the date format "
            f"{date_format!r}, for example {example!r}. Pass the right one with --date-format."
        )
    raw["date"] = dates.dt.normalize()

    kind = raw["Type"].str.strip().str.lower()
    incoming = _select(raw[kind == "incoming"], "Message", "Message ID")
    replied_to = _select(raw[kind == "sent"], REPLY_TEXT, REPLY_ID)

    n_incoming = len(incoming)
    incoming = _drop_duplicates(incoming)
    known_ids = set(incoming["id"].dropna())
    known_texts = set(incoming["text"].dropna())
    seen = replied_to["id"].isin(known_ids) | (
        (replied_to["id"].isna() | incoming["id"].isna().all())
        & replied_to["text"].isin(known_texts)
    )
    recovered = _drop_duplicates(replied_to[~seen & replied_to["text"].notna()])

    messages = pd.concat([incoming, recovered], ignore_index=True)
    return _finish(
        messages,
        rows_read=len(raw),
        duplicates_removed=n_incoming - len(incoming),
        recovered_from_replies=len(recovered),
    )


def _finish(messages: pd.DataFrame, **counts) -> tuple[pd.DataFrame, LoadReport]:
    """Redact, detect the language and drop messages without words."""
    messages["text"] = messages["text"].fillna("").map(redact)
    messages["language"] = messages["text"].map(detect_language)
    has_text = messages["language"] != "unknown"
    report = LoadReport(**counts, without_text=int((~has_text).sum()), messages=int(has_text.sum()))
    columns = ["date", "network", "message_type", "language", "text"]
    return messages.loc[has_text, columns].reset_index(drop=True), report


def _select(rows: pd.DataFrame, text: str, id_: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": rows["date"],
            "network": rows["Network"],
            "message_type": rows["Message Type"],
            "id": rows[id_],
            "text": rows[text],
        }
    )


def _drop_duplicates(rows: pd.DataFrame) -> pd.DataFrame:
    """Drop repeats of the same message, not different people sending the same words.

    Rows without an ID are dropped only if every field, including the date, is the same.
    """
    repeated = rows["id"].notna() & rows["id"].duplicated()
    identical = rows["id"].isna() & rows.duplicated()
    return rows[~repeated & ~identical]
