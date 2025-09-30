"""Topic definitions, loaded from taxonomy.yaml."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml

OTHER = "other"
SENTIMENTS = ["negative", "neutral", "positive"]


@dataclass(frozen=True)
class Topic:
    id: str
    label: str
    description: str
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class Taxonomy:
    topics: tuple[Topic, ...]
    intents: dict[str, str]

    @property
    def topic_ids(self) -> list[str]:
        return [t.id for t in self.topics] + [OTHER]

    @property
    def labels(self) -> dict[str, str]:
        return {t.id: t.label for t in self.topics} | {OTHER: "Other"}


@cache
def load_taxonomy() -> Taxonomy:
    path = Path(__file__).with_name("taxonomy.yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    topics = tuple(
        Topic(t["id"], t["label"], t["description"], tuple(str(k) for k in t["keywords"]))
        for t in data["topics"]
    )
    return Taxonomy(topics, data["intents"])
