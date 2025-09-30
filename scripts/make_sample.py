"""Build data/sample/export.csv: a made-up inbox export using the labelled messages.

The file has the quirks of a real export: replies that quote the customer's message,
repeated rows, messages without text, and handles, links and phone numbers to redact.
Every name, number and link in it is invented.
"""

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

SAMPLE = Path(__file__).parents[1] / "data" / "sample"
START, DAYS, MESSAGES = datetime(2025, 3, 3), 84, 600
NETWORKS = {"Instagram": 5, "Twitter": 3, "Facebook": 2}
EXTRAS = [" @example_gym", " https://example.com/post/1", " 0500000000"]


def main() -> None:
    rng = random.Random(7)
    texts = pd.read_csv(SAMPLE / "labelled.csv", encoding="utf-8-sig")["text"].tolist()
    # Some messages are far more common than others, as in a real inbox.
    weights = [rng.paretovariate(1.5) for _ in texts]
    rows = []
    for number in range(MESSAGES):
        when = START + timedelta(minutes=rng.randrange(DAYS * 24 * 60))
        text = rng.choices(texts, weights)[0]
        if rng.random() < 0.1:
            text += rng.choice(EXTRAS)
        if rng.random() < 0.03:
            text = rng.choice(["👍", "❤️❤️", ""])
        common = {
            "Network": rng.choices(list(NETWORKS), NETWORKS.values())[0],
            "Message Type": rng.choice(["Direct Message", "Comment"]),
        }
        incoming = {
            "Timestamp (AT)": when,
            "Type": "Incoming",
            **common,
            "Received From (Network Name)": f"sample_user_{rng.randrange(400)}",
            "Message": text,
            "Message ID": f"m{number}",
        }
        if rng.random() < 0.95:
            rows.append(incoming)
        if rng.random() < 0.5:
            rows.append(
                {
                    "Timestamp (AT)": when + timedelta(minutes=rng.randrange(5, 600)),
                    "Type": "Sent",
                    **common,
                    "Message": "Thank you for your message. We will get back to you.",
                    "Message ID": f"r{number}",
                    "In Response To: Message": text,
                    "In Response To: Message ID": f"m{number}",
                }
            )
    rows += rng.sample(rows, 15)
    export = pd.DataFrame(rows).sort_values("Timestamp (AT)", ascending=False)
    export["Timestamp (AT)"] = export["Timestamp (AT)"].dt.strftime("%m/%d/%Y %H:%M")
    export.to_csv(SAMPLE / "export.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
