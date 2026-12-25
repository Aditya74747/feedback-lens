"""Command line interface."""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from .llm import DEFAULT_MODEL, BackendError, OllamaClassifier
from .loading import load_export, load_table, read_csv


def _progress(done: int, total: int) -> None:
    if done == total or done % 25 == 0:
        print(f"  {done}/{total} distinct messages", file=sys.stderr)


def _classifier(args):
    if args.backend == "ollama":
        return OllamaClassifier(args.model)
    from .rules import classify

    return classify


def _analyze(args) -> None:
    from .pipeline import analyse, hide_text

    if bool(args.text_column) != bool(args.date_column):
        raise ValueError("--text-column and --date-column must be used together.")
    raw = read_csv(args.export)
    if args.text_column:
        messages, report = load_table(raw, args.text_column, args.date_column, args.date_format)
    else:
        messages, report = load_export(raw, args.date_format)
    print(report)
    if messages.empty:
        raise ValueError("There are no customer messages to analyse.")
    if args.limit:
        messages = messages.head(args.limit)
    results = analyse(messages, _classifier(args), _progress)
    failed = int(results["topic"].isna().sum())
    if failed:
        print(
            f"{failed} messages could not be labelled and are left empty. Run again to retry them."
        )
    if args.hide_text:
        results = hide_text(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(results)} messages to {args.output}")


def _themes(args) -> None:
    from .themes import find_themes

    results = pd.read_csv(args.results, encoding="utf-8-sig")
    if "text" not in results:
        raise ValueError("This file was saved with --hide-text, so there is no wording to group.")
    if args.topic:
        results = results[results["topic"] == args.topic]
    texts = results["english"].astype("string").fillna(results["text"])
    for row in find_themes(texts, args.n).itertuples():
        print(f"{row.messages:>5}  {row.terms}\n       e.g. {row.example[:100]}")


def _evaluate(args) -> None:
    from .evaluate import evaluate

    gold = pd.read_csv(args.labelled, encoding="utf-8-sig")
    scores, mistakes = evaluate(gold, _classifier(args), _progress)
    print(scores.round(2).to_string(index=False))
    print(f"{len(mistakes)} of {len(gold)} messages have at least one wrong label")
    if args.mistakes:
        mistakes.to_csv(args.mistakes, index=False, encoding="utf-8-sig")
        print(f"Saved them to {args.mistakes}")


def _dashboard(args) -> int:
    app = Path(__file__).with_name("dashboard.py")
    command = [sys.executable, "-m", "streamlit", "run", str(app), "--", str(args.results)]
    try:
        return subprocess.call(command)
    except KeyboardInterrupt:
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="feedback-lens", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    backend = argparse.ArgumentParser(add_help=False)
    backend.add_argument("--backend", choices=["rules", "ollama"], default="rules")
    backend.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model (%(default)s)")

    p = commands.add_parser("analyze", parents=[backend], help="label every customer message")
    p.add_argument("export", type=Path, help="CSV file with messages")
    p.add_argument("-o", "--output", type=Path, default=Path("output/results.csv"))
    p.add_argument("--text-column", help="for files that are not a social-inbox export")
    p.add_argument("--date-column", help="for files that are not a social-inbox export")
    p.add_argument("--date-format", help="such as %%d/%%m/%%Y; detected if left out")
    p.add_argument("--limit", type=int, help="only analyse the first N messages")
    p.add_argument(
        "--hide-text", action="store_true", help="save only labels, not what customers wrote"
    )
    p.set_defaults(run=_analyze)

    p = commands.add_parser("themes", help="group messages by wording")
    p.add_argument("results", type=Path)
    p.add_argument("--topic", help='only this topic id, for example "other"')
    p.add_argument("-n", type=int, default=6, help="number of groups (%(default)s)")
    p.set_defaults(run=_themes)

    p = commands.add_parser("evaluate", parents=[backend], help="score against labelled messages")
    p.add_argument("labelled", type=Path)
    p.add_argument("--mistakes", type=Path, help="save wrongly labelled messages to this CSV")
    p.set_defaults(run=_evaluate)

    p = commands.add_parser("dashboard", help="open the dashboard")
    p.add_argument("results", type=Path, nargs="?", default=Path("output/results.csv"))
    p.set_defaults(run=_dashboard)
    return parser


def main() -> int:
    # Windows consoles and pipes often default to an encoding without Arabic.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    try:
        return args.run(args) or 0
    except (BackendError, ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
