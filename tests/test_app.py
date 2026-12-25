import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from feedback_lens import cli

ROOT = Path(__file__).parents[1]
APP = ROOT / "src" / "feedback_lens" / "dashboard.py"


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["feedback-lens", *map(str, args)])
    return cli.main()


@pytest.fixture
def results(tmp_path, monkeypatch):
    path = tmp_path / "out" / "results.csv"
    assert run_cli(monkeypatch, "analyze", ROOT / "data/sample/export.csv", "-o", path) == 0
    return path


def test_dashboard_shows_and_filters_results(results, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["dashboard.py", str(results)])
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    total = int(app.metric[0].value)
    app.multiselect[1].select("Arabic").run()
    assert not app.exception
    assert 0 < int(app.metric[0].value) < total


def test_dashboard_explains_missing_results(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["dashboard.py", str(tmp_path / "none.csv")])
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert app.error


def test_themes_command(results, monkeypatch, capsys):
    assert run_cli(monkeypatch, "themes", results, "-n", 3) == 0
    assert capsys.readouterr().out.count("e.g.") == 3


def test_missing_file_gives_a_short_error(monkeypatch, capsys):
    assert run_cli(monkeypatch, "analyze", "nope.csv") == 1
    assert capsys.readouterr().err.startswith("Error:")


def test_uploading_any_csv(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["dashboard.py", str(ROOT / "data/sample/results.csv")])
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    csv = "review,day\nThe pool is dirty,2025-04-29\nHow much is it?,2025-05-01\n"
    app.file_uploader[0].upload("reviews.csv", csv.encode(), "text/csv").run()
    app.sidebar.selectbox[1].select("day").run()
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "2"
    # What customers wrote stays hidden until it is asked for.
    assert "text" not in app.dataframe[-1].value
    app.toggle[0].set_value(True).run()
    assert "The pool is dirty" in app.dataframe[-1].value["text"].tolist()


def test_hide_text_saves_only_labels(tmp_path, monkeypatch, capsys):
    path = tmp_path / "labels.csv"
    export = ROOT / "data/sample/export.csv"
    assert run_cli(monkeypatch, "analyze", export, "-o", path, "--hide-text") == 0
    saved = pd.read_csv(path, encoding="utf-8-sig")
    assert "topic" in saved and not {"text", "english"} & set(saved)

    monkeypatch.setattr(sys, "argv", ["dashboard.py", str(path)])
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert not app.toggle

    assert run_cli(monkeypatch, "themes", path) == 1
    assert "--hide-text" in capsys.readouterr().err
