"""Read CLINC150 into labelled splits: 150 supported intents, plus out-of-scope requests labelled -1.

CLINC150 is a set of short requests to a virtual assistant, such as "what's the weather like in
Paris", each labelled with one of 150 intents (the job the user wants done). It also holds requests
that match none of them, which a deployed assistant should decline. These are out-of-scope.
"""

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src import config
from src.download import fetch

OOS_LABEL = -1


@dataclass(frozen=True)
class Split:
    texts: tuple[str, ...]
    labels: tuple[int, ...]  # an index into Dataset.intents, or OOS_LABEL

    def __len__(self) -> int:
        return len(self.texts)

    def where(self, keep) -> "Split":
        rows = [(text, label) for text, label in zip(self.texts, self.labels) if keep(label)]
        return Split(tuple(text for text, _ in rows), tuple(label for _, label in rows))

    @property
    def in_scope(self) -> "Split":
        return self.where(lambda label: label != OOS_LABEL)

    @property
    def out_of_scope(self) -> "Split":
        return self.where(lambda label: label == OOS_LABEL)


@dataclass(frozen=True)
class Dataset:
    intents: tuple[str, ...]
    train: Split  # in-scope only: the models never see an out-of-scope request while training
    val: Split
    test: Split


def load(path: Path) -> Dataset:
    """Read a file in CLINC150's format. The out-of-scope training requests are deliberately left out."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    intents = tuple(sorted({intent for _, intent in raw["train"]}))
    if config.OOS_INTENT in intents:
        raise ValueError(f"the in-scope training split contains '{config.OOS_INTENT}' requests")
    index = {intent: i for i, intent in enumerate(intents)}

    def split(in_scope_rows, oos_rows) -> Split:
        texts, labels = [], []
        for text, intent in in_scope_rows:
            if intent not in index:
                raise ValueError(f"'{intent}' appears outside the training split only")
            texts.append(text)
            labels.append(index[intent])
        for text, intent in oos_rows:
            if intent != config.OOS_INTENT:
                raise ValueError(f"an out-of-scope split holds a request labelled '{intent}'")
            texts.append(text)
            labels.append(OOS_LABEL)
        return Split(tuple(texts), tuple(labels))

    return Dataset(
        intents=intents,
        train=split(raw["train"], []),
        val=split(raw["val"], raw["oos_val"]),
        test=split(raw["test"], raw["oos_test"]),
    )


def check_counts(dataset: Dataset) -> None:
    """Refuse a copy whose sizes differ from the ones Larson and others published."""
    expected = config.CLINC_COUNTS
    found = {
        "intents": len(dataset.intents),
        "train": len(dataset.train),
        "val": len(dataset.val.in_scope),
        "test": len(dataset.test.in_scope),
        "oos_val": len(dataset.val.out_of_scope),
        "oos_test": len(dataset.test.out_of_scope),
    }
    if found != expected:
        raise ValueError(f"CLINC150 counts {found} differ from the published {expected}")
    for name, split, per_intent in (("train", dataset.train, 100), ("val", dataset.val, 20), ("test", dataset.test, 30)):
        counts = Counter(label for label in split.labels if label != OOS_LABEL)
        uneven = sorted(dataset.intents[label] for label, count in counts.items() if count != per_intent)
        if uneven:
            raise ValueError(f"these intents do not have {per_intent} {name} requests each: {uneven}")


def halves(labels, seed: int) -> tuple[list[int], list[int]]:
    """Split row positions into two halves with the same number of rows of each label, chosen at
    random with `seed`. For an odd count the second half gets the extra row."""
    rng = random.Random(seed)
    first, second = [], []
    for label in sorted(set(labels)):
        rows = [i for i, value in enumerate(labels) if value == label]
        rng.shuffle(rows)
        first += rows[: len(rows) // 2]
        second += rows[len(rows) // 2 :]
    return sorted(first), sorted(second)


def normalise(text: str) -> str:
    """Lower-case, drop punctuation and collapse spaces, so trivially different copies of a request match."""
    text = re.sub(r"['’]", "", text.lower())
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def repeats(dataset: Dataset) -> dict[str, int]:
    """Count requests in one split whose wording, once normalised, also appears in another.

    A test request worded exactly like a training request lets a model score by memory, so these
    counts show how much of the test set is not new to the model.
    """
    train = {normalise(text) for text in dataset.train.texts}
    val = {normalise(text) for text in dataset.val.texts}
    test = dataset.test
    return {
        "validation requests also in training": sum(normalise(text) in train for text in dataset.val.texts),
        "test requests also in training": sum(normalise(text) in train for text in test.texts),
        "test requests also in validation": sum(normalise(text) in val for text in test.texts),
        "out-of-scope test requests also in training": sum(normalise(text) in train for text in test.out_of_scope.texts),
    }


def main() -> None:
    dataset = load(fetch(config.CLINC_FULL))
    check_counts(dataset)
    print(f"CLINC150, full version, from commit {config.CLINC_COMMIT[:7]} of clinc/oos-eval")
    print(f"  {len(dataset.intents)} intents")
    print(f"  training:   {len(dataset.train):,} requests, all in scope")
    for name, split in (("validation", dataset.val), ("test", dataset.test)):
        print(f"  {name + ':':<11} {len(split.in_scope):,} in scope and {len(split.out_of_scope):,} out of scope")
    print("Requests worded like one in another split, ignoring case and punctuation:")
    for name, count in repeats(dataset).items():
        print(f"  {name}: {count:,}")


if __name__ == "__main__":
    main()
