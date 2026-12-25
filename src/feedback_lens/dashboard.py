"""Streamlit dashboard for a results file. Start it with `feedback-lens dashboard`."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from feedback_lens import rules
from feedback_lens.llm import DEFAULT_MODEL, BackendError, OllamaClassifier
from feedback_lens.loading import (
    is_inbox_export,
    load_export,
    load_table,
    matching_date_formats,
    read_csv,
    timestamp_column,
)
from feedback_lens.pipeline import TEXT_COLUMNS, analyse, complaint_changes, hide_text
from feedback_lens.taxonomy import SENTIMENTS, load_taxonomy

SAMPLE = Path("data/sample/results.csv")
# Two opposite hues around a neutral grey, readable with colour-vision deficiency.
COLORS = {"negative": "#ec4647", "neutral": "#a3a3a3", "positive": "#338ced"}
LANGUAGES = {"ar": "Arabic", "en": "English"}


def for_display(data: pd.DataFrame) -> pd.DataFrame:
    data = data.assign(
        date=pd.to_datetime(data["date"]),
        topic=data["topic"].map(load_taxonomy().labels).fillna("Not labelled"),
        language=data["language"].replace(LANGUAGES),
    )
    if "english" in data:
        data["english"] = data["english"].astype("string")
    return data


@st.cache_data
def load_results(path: str, modified: float) -> pd.DataFrame:
    """`modified` is part of the cache key, so a new analysis shows up on refresh."""
    return pd.read_csv(path, encoding="utf-8-sig")


def upload_form() -> None:
    """Let the user analyse their own file. The result is kept for this session only."""
    st.header("Analyse a file")
    upload = st.file_uploader("CSV with customer messages", type="csv")
    if upload is None:
        return
    try:
        raw = read_csv(upload)
    except ValueError as error:
        st.error(str(error), title="This CSV can't be read")
        return

    inbox = is_inbox_export(raw)
    if inbox:
        st.caption("Recognised as a social-inbox export.")
        date_column = timestamp_column(raw)
    else:
        text_column = st.selectbox("Message column", raw.columns)
        date_column = st.selectbox("Date column", raw.columns, index=None)
        if date_column is None:
            return
    formats = matching_date_formats(raw[date_column])
    if len(formats) == 1:
        date_format = formats[0]
    elif formats:
        date_format = st.selectbox(
            "Date format",
            formats,
            index=None,
            help="These dates fit more than one format. %d is the day and %m the month.",
        )
    else:
        date_format = st.text_input("Date format", placeholder="%d/%m/%Y %H:%M")
    method = st.radio(
        "Method",
        ["Keywords", "Local AI model"],
        captions=["Instant", "Slower, more accurate, adds translations. Needs Ollama."],
    )
    model = st.text_input("Model", DEFAULT_MODEL) if method == "Local AI model" else None
    if not st.button("Analyse", type="primary", disabled=not date_format):
        return

    progress = st.progress(0.0, "Reading messages")
    try:
        if inbox:
            messages, report = load_export(raw, date_format)
        else:
            messages, report = load_table(raw, text_column, date_column, date_format)
        if messages.empty:
            raise ValueError("There are no customer messages in this file.")
        classify = OllamaClassifier(model) if model else rules.classify
        st.session_state.uploaded = analyse(
            messages,
            classify,
            lambda done, total: progress.progress(done / total, f"{done} of {total} messages"),
        )
        st.session_state.report = f"{upload.name}: {report}."
    except (BackendError, ValueError) as error:
        st.error(str(error), title="The analysis stopped")
    finally:
        progress.empty()


def sentiment_series(category: str, horizontal: bool) -> list[dict]:
    return [
        {
            "type": "bar",
            "stack": "sentiment",
            "name": name,
            "itemStyle": {"color": COLORS[name]},
            "barMaxWidth": 18,
            "encode": {"y": category, "x": name} if horizontal else {"x": category, "y": name},
        }
        for name in SENTIMENTS
    ]


def count_sentiment(data: pd.DataFrame, by: str) -> pd.DataFrame:
    return pd.crosstab(data[by], data["sentiment"]).reindex(columns=SENTIMENTS, fill_value=0)


path = Path(sys.argv[1]) if len(sys.argv) > 1 else SAMPLE
st.set_page_config(page_title="Customer feedback", page_icon=":material/forum:", layout="wide")
st.title("Customer feedback")
with st.sidebar:
    upload_form()

is_sample = False
if "uploaded" in st.session_state:
    results = for_display(st.session_state.uploaded)
    st.caption(st.session_state.report)
elif path.exists():
    results = for_display(load_results(str(path), path.stat().st_mtime))
    is_sample = path.resolve() == SAMPLE.resolve()
    if is_sample:
        st.caption("Showing made-up sample data. Analyse your own file in the sidebar.")
else:
    st.error(f"There is no results file at {path}. Analyse a file in the sidebar.")
    st.stop()

with st.container(horizontal=True, vertical_alignment="bottom"):
    first, last = results["date"].min().date(), results["date"].max().date()
    period = st.date_input("Dates", (first, last), min_value=first, max_value=last)
    chosen = {
        column: st.multiselect(label, sorted(results[column].dropna().unique()), placeholder="All")
        for column, label in [
            ("network", "Network"),
            ("language", "Language"),
            ("topic", "Topic"),
            ("intent", "Intent"),
        ]
    }
if len(period) != 2:
    st.info("Pick an end date.")
    st.stop()

view = results[results["date"].between(*map(pd.Timestamp, period))]
for column, values in chosen.items():
    if values:
        view = view[view[column].isin(values)]
if view.empty:
    st.info("No messages match these filters.")
    st.stop()

complaints = view[view["intent"] == "complaint"]
with st.container(horizontal=True):
    st.metric("Messages", f"{len(view):,}", border=True)
    st.metric("Complaints", f"{len(complaints):,}", border=True)
    st.metric("Negative", f"{(view['sentiment'] == 'negative').mean():.0%}", border=True)
    top = complaints["topic"].mode()
    st.metric("Most complaints about", top.iloc[0] if len(top) else "None", border=True)

left, right = st.columns(2)
topics = count_sentiment(view, "topic")
topics = topics.loc[topics.sum(axis=1).sort_values().index].reset_index()
with left.card("Topics", caption="Messages by topic and sentiment"):
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 8, "right": 16, "bottom": 8, "top": 36, "containLabel": True},
            "dataset": {"source": topics},
            "xAxis": {"type": "value", "minInterval": 1},
            "yAxis": {"type": "category"},
            "series": sentiment_series("topic", horizontal=True),
        },
        height=440,
        key="topics",
        alt=f"Messages by topic and sentiment. Most messages: {topics['topic'].iloc[-1]}",
    )

# Reindex so weeks without messages show as gaps rather than disappearing.
view = view.assign(week=view["date"].dt.to_period("W").dt.start_time)
weeks = count_sentiment(view, "week")
weeks = weeks.reindex(pd.date_range(weeks.index.min(), weeks.index.max(), freq="7D"), fill_value=0)
weeks.insert(0, "week", weeks.index.strftime("%d %b %Y"))
with right.card("Over time", caption="Messages per week, by the Monday it starts"):
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 8, "right": 16, "bottom": 8, "top": 36, "containLabel": True},
            "dataset": {"source": weeks},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "minInterval": 1},
            "series": sentiment_series("week", horizontal=False),
        },
        height=440,
        key="weeks",
        alt=f"Messages per week by sentiment, {len(weeks)} weeks",
    )

changes = complaint_changes(view)
with st.card(
    "Complaints rising and falling",
    caption="Second half of the selected dates compared with the first half",
):
    if changes.empty:
        st.write("No complaints in this selection.")
    else:
        st.dataframe(
            changes,
            hide_index=True,
            alt="Complaints per topic in each half of the period, biggest increase first",
            column_config={
                "topic": "Topic",
                "earlier": "First half",
                "later": "Second half",
                "change": st.column_config.NumberColumn("Change", format="%+d"),
            },
        )

with st.card("Messages"):
    # Real messages stay hidden, on screen and in the download, until someone asks for them.
    if "text" in view and not st.toggle(
        "Show message text",
        value=is_sample,
        key=f"show_text_{is_sample}",
        help="Personal details are masked, but some names can be missed.",
    ):
        view = hide_text(view)
    columns = ["date", "network", "topic", "intent", "sentiment"]
    columns += [c for c in TEXT_COLUMNS if c in view]
    st.dataframe(
        view[columns].sort_values("date", ascending=False),
        hide_index=True,
        alt="The filtered messages with their labels",
        column_config={
            "date": st.column_config.DateColumn("Date"),
            "text": st.column_config.TextColumn("Message", width="large"),
            "english": st.column_config.TextColumn("English translation", width="large"),
        }
        | {c: c.capitalize() for c in ["network", "topic", "intent", "sentiment"]},
    )
    st.download_button(
        "Download these messages",
        view.drop(columns="week").to_csv(index=False).encode("utf-8-sig"),
        "messages.csv",
        "text/csv",
        icon=":material/download:",
    )
