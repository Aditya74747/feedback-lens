import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import ollama
import pandas as pd
import pytest

from feedback_lens import llm, rules
from feedback_lens.evaluate import FIELDS, evaluate
from feedback_lens.pipeline import analyse, complaint_changes
from feedback_lens.taxonomy import SENTIMENTS, load_taxonomy
from feedback_lens.text import redact
from feedback_lens.themes import find_themes

SAMPLE = Path(__file__).parents[1] / "data" / "sample"


@pytest.mark.parametrize(
    ("text", "topic", "intent"),
    [
        # The first version of this project labelled all of these "General Inquiry".
        ("Price inquiry, how much is it?", "pricing_offers", "question"),
        ("Refund inquiry please", "freeze_cancel", "request"),
        ("Job inquiry: are you hiring?", "jobs", "question"),
        ("بكم الاشتراك؟", "pricing_offers", "question"),
        ("والمسبح وسخ جدا", "pool_spa", "complaint"),
        ("blue elephants", "other", "other"),
    ],
)
def test_rules(text, topic, intent):
    result = rules.classify(text)
    assert (result["topic"], result["intent"]) == (topic, intent)


def test_keywords_match_whole_words():
    assert rules.classify("I had an accident")["topic"] == "other"  # contains "ac"


def test_sample_labels_are_valid():
    gold = pd.read_csv(SAMPLE / "labelled.csv", encoding="utf-8-sig")
    taxonomy = load_taxonomy()
    assert set(gold["topic"]) == set(taxonomy.topic_ids)
    assert set(gold["intent"]) <= set(taxonomy.intents)
    assert set(gold["sentiment"]) <= set(SENTIMENTS)
    assert gold["text"].is_unique


def test_each_text_is_classified_once_and_failures_stay_empty():
    calls = []

    def classify(text, language):
        calls.append(text)
        return None if text == "bad" else rules.classify(text)

    messages = pd.DataFrame({"text": ["price", "bad", "price"], "language": "en"})
    results = analyse(messages, classify)
    assert calls == ["price", "bad"]
    assert results["topic"].tolist()[::2] == ["pricing_offers"] * 2
    assert results["topic"].isna().tolist() == [False, True, False]


def test_evaluate_counts_failures_as_wrong():
    gold = pd.read_csv(SAMPLE / "labelled.csv", encoding="utf-8-sig")
    answers = gold.set_index(gold["text"].map(redact))[FIELDS].to_dict("index")
    scores, mistakes = evaluate(gold, lambda text, _: answers[text])
    assert (scores["accuracy"] == 1).all() and mistakes.empty
    scores, mistakes = evaluate(gold, lambda *_: None)
    assert (scores["accuracy"] == 0).all() and len(mistakes) == len(gold)


def test_themes_separate_different_subjects():
    texts = pd.Series(["swimming pool cold"] * 3 + ["parking space far"] * 2)
    themes = find_themes(texts, n_themes=2)
    assert themes["messages"].tolist() == [3, 2]
    assert "pool" in themes["terms"][0]


class FakeClient:
    reply = ""
    calls = 0

    def __init__(self, **_):
        pass

    def show(self, model):
        if model == "missing":
            raise ollama.ResponseError("model not found")

    def chat(self, **_):
        type(self).calls += 1
        return SimpleNamespace(message=SimpleNamespace(content=self.reply))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(llm.ollama, "Client", FakeClient)
    monkeypatch.setattr(FakeClient, "calls", 0)
    return FakeClient


GOOD = {"topic": "jobs", "intent": "question", "sentiment": "neutral"}


def test_llm_answers_are_saved_for_the_next_run(client, tmp_path, monkeypatch):
    monkeypatch.setattr(client, "reply", json.dumps(GOOD))
    for _ in range(2):
        classify = llm.OllamaClassifier("m", tmp_path / "c.sqlite")
        assert classify("hiring?", "en") == GOOD | {"english": ""}
    assert client.calls == 1


@pytest.mark.parametrize(
    "reply", ["Okay, please provide the message.", json.dumps(GOOD | {"topic": "invented"})]
)
def test_unusable_llm_answers_are_not_kept(client, tmp_path, monkeypatch, reply):
    monkeypatch.setattr(client, "reply", reply)
    classify = llm.OllamaClassifier("m", tmp_path / "c.sqlite")
    assert classify("hiring?", "en") is None
    assert classify("hiring?", "en") is None
    assert client.calls == 2


def test_missing_model_is_explained(client, tmp_path):
    with pytest.raises(llm.BackendError, match="ollama pull missing"):
        llm.OllamaClassifier("missing", tmp_path / "c.sqlite")


def test_lost_connection_is_explained(client, tmp_path, monkeypatch):
    def disconnect(*_, **__):
        raise httpx.RemoteProtocolError("Server disconnected")

    monkeypatch.setattr(client, "chat", disconnect)
    with pytest.raises(llm.BackendError, match="run again to resume"):
        llm.OllamaClassifier("m", tmp_path / "c.sqlite")("hiring?", "en")


def test_complaint_changes_compares_equal_halves():
    days = ["2025-01-01", "2025-01-03", "2025-01-05", "2025-01-05"]
    results = pd.DataFrame(
        {
            "date": pd.to_datetime(days),
            "topic": ["pool", "pool", "app", "app"],
            "intent": "complaint",
        }
    )
    changes = complaint_changes(results).set_index("topic")["change"]
    assert changes.to_dict() == {"app": 2, "pool": -1}
