# Feedback Lens

Find out what customers are writing about, in Arabic and English, without sending their messages
to anyone. Feedback Lens reads a CSV of customer messages, labels each one with a **topic**, an
**intent** and a **sentiment**, and shows the result in a dashboard. Everything runs on your own
machine.

![Dashboard with topic and weekly charts for the sample data](docs/dashboard.png)

Originally built as a set of notebooks in September 2025; rebuilt as a full application in December
2026. The notebooks were for a gym chain's social-media inbox, so the topics are about gyms. You can
change them in one file.

## Try it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/Aditya74747/feedback-lens.git
cd feedback-lens
uv sync
uv run feedback-lens dashboard data/sample/results.csv
```

The dashboard opens with made-up sample data. To use your own, upload a CSV in the sidebar.

## Use your own messages

Two kinds of file work, in the dashboard and on the command line:

- **A social-inbox export** with `Timestamp`, `Type`, `Network` and `Message` columns, like
  [the sample](data/sample/export.csv). Company replies are recognised and not counted.
- **Any other CSV** with one message per row. You say which columns hold the text and the date.

```bash
uv run feedback-lens analyze export.csv
uv run feedback-lens analyze reviews.csv --text-column review --date-column day
uv run feedback-lens dashboard
```

### Two ways to label

| `--backend` | Needs | Good for |
|---|---|---|
| `rules` (default) | Nothing | Instant results from keyword lists |
| `ollama` | [Ollama](https://ollama.com) and `ollama pull gemma3:4b` | Better labels, plus English translations of Arabic messages |

Model answers are saved in `.cache/`, so an interrupted run continues where it stopped.

### Find topics you have not thought of

```bash
uv run feedback-lens themes output/results.csv --topic other
```

This groups messages with similar wording, to show what your topic list is missing.

## How it works

```mermaid
flowchart LR
    A[CSV] --> B[Keep customer messages<br>and drop repeats]
    B --> C[Remove links, emails,<br>handles and long numbers]
    C --> D[Detect language]
    D --> E{Backend}
    E -->|rules| F[Keyword lists]
    E -->|ollama| G[Local model limited<br>to valid labels]
    F --> H[results.csv]
    G --> H
    H --> I[Dashboard]
```

- **Each distinct message is labelled once**, but every copy is counted, so common questions keep
  their real weight.
- **Dates are never guessed.** If `4/5/2025` could mean April or May, you are asked.
- **The model can only answer with labels from the list.** Anything else is left empty and
  reported.

## Accuracy

Share of correct labels on the 90 messages in
[data/sample/labelled.csv](data/sample/labelled.csv):

| | Topic | Intent | Sentiment |
|---|---|---|---|
| `rules` | 82% | 79% | 82% |
| `ollama` with `gemma3:4b` | 89% | 90% | 99% |

These messages were written for this project and are shorter and cleaner than real ones, so expect
lower scores on real data. To measure your own, label some messages in the same format and run:

```bash
uv run feedback-lens evaluate my_labels.csv --backend ollama --mistakes output/mistakes.csv
```

## Adapt it to another business

Edit the topics, descriptions and keywords in
[taxonomy.yaml](src/feedback_lens/taxonomy.yaml). The model's instructions also say "gym chain" in
[llm.py](src/feedback_lens/llm.py). The sample labels and some tests use the gym topics, so
update those too.

## Privacy

Links, email addresses, handles and numbers of nine or more digits are removed before analysis, and
the customer-name column is ignored. Names written inside a message are **not** removed, so treat
`output/` and `.cache/` as confidential. Git ignores both, along with every CSV outside
`data/sample/`.

## Known limits

- Any message in Latin letters is treated as English, including Arabic written in Latin letters.
- A message gets one topic, even if it mentions several.
- Sarcasm and dialect are hard, especially for the `rules` backend.

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
```

`uv run python scripts/make_sample.py` rebuilds the sample export.

## License

[MIT](LICENSE)
