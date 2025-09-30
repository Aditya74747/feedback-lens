import pandas as pd
import pytest

from feedback_lens.loading import ExportError, load_export, load_table, parse_dates, read_csv

COLUMNS = [
    "Timestamp (AT)", "Type", "Network", "Message", "Message ID",
    "In Response To: Message", "In Response To: Message ID", "Received From (Network Name)",
]  # fmt: skip


@pytest.fixture
def export(tmp_path):
    def write(*rows, drop=()):
        path = tmp_path / "export.csv"
        pd.DataFrame(rows, columns=COLUMNS).drop(columns=list(drop)).to_csv(path, index=False)
        return read_csv(path)

    return write


def incoming(text, id_, when="4/29/2025 14:26"):
    return [when, "Incoming", "Twitter", text, id_, None, None, "real_name"]


def sent(answers, answers_id, when="4/29/2025 15:00"):
    return [when, "Sent", "Twitter", "Our reply", "r1", answers, answers_id, None]


def test_reply_does_not_count_the_message_twice(export):
    messages, report = load_export(export(incoming("Is it open?", "1"), sent("Is it open?", "1")))
    assert messages["text"].tolist() == ["Is it open?"]
    assert report.recovered_from_replies == 0


def test_message_missing_from_export_is_recovered_from_the_reply(export):
    messages, _ = load_export(export(incoming("Hello", "1"), sent("Too expensive", "2")))
    assert messages["text"].tolist() == ["Hello", "Too expensive"]


def test_same_words_from_two_people_count_twice_but_a_repeated_row_does_not(export):
    path = export(incoming("Price?", "1"), incoming("Price?", "2"), incoming("Price?", "2"))
    messages, report = load_export(path)
    assert len(messages) == 2
    assert report.duplicates_removed == 1


def test_works_without_id_columns(export):
    path = export(
        incoming("Price?", "1"),
        sent("Price?", "1"),
        drop=["Message ID", "In Response To: Message ID"],
    )
    assert len(load_export(path)[0]) == 1


def test_ambiguous_first_date_is_read_month_first(export):
    path = export(incoming("a b", "1", "4/5/2025 10:00"), incoming("c d", "2"))
    messages, _ = load_export(path)
    assert messages["date"].dt.strftime("%Y-%m-%d").tolist() == ["2025-04-05", "2025-04-29"]


def test_wrong_date_format_is_an_error_not_missing_rows(export):
    with pytest.raises(ExportError, match="1 of 1 timestamps"):
        load_export(export(incoming("a b", "1", "2025-04-29 10:00")), "%m/%d/%Y %H:%M")


def test_missing_column_is_named(export):
    with pytest.raises(ExportError, match="Network"):
        load_export(export(incoming("a b", "1"), drop=["Network"]))


def test_customer_details_do_not_reach_the_result(export):
    messages, _ = load_export(export(incoming("call 0500000000 or @me", "1")))
    assert "real_name" not in messages.to_csv()
    assert messages["text"].tolist() == ["call [number] or [user]"]


def test_messages_without_words_are_skipped_and_counted(export):
    messages, report = load_export(export(incoming("👍", "1"), incoming(None, "2")))
    assert messages.empty
    assert report.without_text == 2


def test_ambiguous_dates_are_refused_until_a_format_is_given():
    dates = pd.Series(["4/5/2025", "6/7/2025"])
    with pytest.raises(ExportError, match="more than one way"):
        parse_dates(dates)
    assert parse_dates(dates, "%d/%m/%Y").dt.month.tolist() == [5, 7]


def test_any_table_can_be_loaded_by_naming_its_columns():
    raw = pd.DataFrame({"review": ["Great pool", "Great pool"], "day": ["2025-04-29"] * 2})
    messages, report = load_table(raw, "review", "day")
    assert len(messages) == report.messages == 2  # two reviews, not a duplicate
    with pytest.raises(ExportError, match="'nope'"):
        load_table(raw, "nope", "day")
