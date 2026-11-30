"""Read CLINC150 into labelled splits: 150 supported intents, plus out-of-scope requests labelled -1.

CLINC150 is a set of short requests to a virtual assistant, such as "what's the weather like in
Paris", each labelled with one of 150 intents (the job the user wants done). It also holds requests
that match none of them, which a deployed assistant should decline. These are out-of-scope.
"""

import hashlib
import json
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
                raise ValueError(f"'{intent}' appears only outside the training split")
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
    if len(dataset.intents) != config.CLINC_INTENTS:
        raise ValueError(f"CLINC150 has {len(dataset.intents)} intents, not the published {config.CLINC_INTENTS}")
    for name, split in (("train", dataset.train), ("val", dataset.val), ("test", dataset.test)):
        per_intent = config.CLINC_PER_INTENT[name]
        counts = Counter(label for label in split.labels if label != OOS_LABEL)
        uneven = sorted(intent for label, intent in enumerate(dataset.intents) if counts[label] != per_intent)
        if uneven:
            raise ValueError(f"these intents do not have {per_intent} {name} requests each: {uneven[:10]}")
        out_of_scope = len(split.out_of_scope)
        if out_of_scope != config.CLINC_OUT_OF_SCOPE.get(name, 0):
            raise ValueError(f"the {name} split has {out_of_scope} out-of-scope requests, not {config.CLINC_OUT_OF_SCOPE.get(name, 0)}")


def halves(labels, seed: int) -> tuple[list[int], list[int]]:
    """Split row positions into two halves with the same number of rows of each label. Rows are
    ordered by a hash of the seed and their position, so the halves are the same on every
    Python version; Python's own shuffle doesn't promise that. For an odd count the second half
    gets the extra row."""
    first, second = [], []
    for label in sorted(set(labels)):
        rows = [i for i, value in enumerate(labels) if value == label]
        rows.sort(key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
        first += rows[: len(rows) // 2]
        second += rows[len(rows) // 2 :]
    return sorted(first), sorted(second)


def normalise(text: str) -> str:
    """Lower-case, drop punctuation and collapse spaces, so trivially different copies of a request match."""
    text = re.sub(r"['’]", "", text.lower())
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def repeats(dataset: Dataset) -> dict[str, dict[str, int]]:
    """Requests in one split whose wording, once normalised, also appears in another, and how many
    of those carry a different label there.

    A test request worded exactly like a training request lets a model score by memory, so these
    counts show how much of the test set is not new to the model. One with a different intent is a
    labelling conflict that no model can get right for both."""

    def wordings(split: Split) -> dict[str, set[int]]:
        seen: dict[str, set[int]] = {}
        for text, label in zip(split.texts, split.labels):
            seen.setdefault(normalise(text), set()).add(label)
        return seen

    def count(split: Split, seen: dict[str, set[int]]) -> dict[str, int]:
        found = [(normalise(text), label) for text, label in zip(split.texts, split.labels) if normalise(text) in seen]
        return {"requests": len(found), "with another label": sum(label not in seen[text] for text, label in found)}

    train, val = wordings(dataset.train), wordings(dataset.val.in_scope)
    return {
        "in-scope validation requests like a training request": count(dataset.val.in_scope, train),
        "in-scope test requests like a training request": count(dataset.test.in_scope, train),
        "in-scope test requests like a validation request": count(dataset.test.in_scope, val),
        "out-of-scope test requests like a training request": count(dataset.test.out_of_scope, train),
    }


def mean_words(dataset: Dataset) -> float:
    """The average number of words per request, over every request the project uses."""
    texts = dataset.train.texts + dataset.val.texts + dataset.test.texts
    return sum(len(text.split()) for text in texts) / len(texts)


def main() -> None:
    dataset = load(fetch(config.CLINC_FULL))
    check_counts(dataset)
    first, second = halves(dataset.val.labels, config.HALVES_SEED)
    print(f"CLINC150, full version, from commit {config.CLINC_COMMIT[:7]} of clinc/oos-eval")
    print(f"  {len(dataset.intents)} intents")
    print(f"  training:   {len(dataset.train):,} requests, all in scope")
    for name, split in (("validation", dataset.val), ("test", dataset.test)):
        print(f"  {name + ':':<11} {len(split.in_scope):,} in scope and {len(split.out_of_scope):,} out of scope")
    print(f"  validation halves: {len(first):,} and {len(second):,} requests")
    print(f"  {mean_words(dataset):.1f} words per request on average, over all {len(dataset.train) + len(dataset.val) + len(dataset.test):,}")
    print("Requests worded like one in another split, ignoring case and punctuation:")
    for name, found in repeats(dataset).items():
        conflicts = "" if name.startswith("out-of-scope") else f", of which {found['with another label']:,} with another intent"
        print(f"  {name}: {found['requests']:,}{conflicts}")


if __name__ == "__main__":
    main()
