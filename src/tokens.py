"""Turn requests into BERT's word pieces and pad them into batches.

BERT reads text as word pieces from a fixed vocabulary of 30,522: common words stay whole and rarer
ones split into parts, such as "itinerary" into "it", "##iner" and "##ary". Every request starts
with the special piece [CLS], whose vector the classifiers read, and ends with [SEP].
"""

from pathlib import Path

import torch
from tokenizers import Tokenizer

PAD_ID = 0


def load_tokenizer(path: Path, max_length: int) -> Tokenizer:
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.enable_truncation(max_length)
    tokenizer.no_padding()
    return tokenizer


def pieces(tokenizer: Tokenizer, texts) -> list[list[int]]:
    """The word-piece ids of each request, unpadded."""
    return [encoding.ids for encoding in tokenizer.encode_batch(list(texts))]


def pad(rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad id lists to the longest, returning the ids and a mask that is True on real pieces."""
    if not rows:
        raise ValueError("there are no requests to pad")
    width = max(len(row) for row in rows)
    ids = torch.full((len(rows), width), PAD_ID, dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.tensor(row)
    lengths = torch.tensor([len(row) for row in rows])
    return ids, torch.arange(width) < lengths[:, None]


def encode(tokenizer: Tokenizer, texts) -> tuple[torch.Tensor, torch.Tensor]:
    return pad(pieces(tokenizer, texts))


def main() -> None:
    from src import config
    from src.data import load
    from src.download import fetch

    data = load(fetch(config.CLINC_FULL))
    uncut = Tokenizer.from_file(str(fetch(config.BERT_FILES["tokenizer.json"])))
    uncut.no_truncation()
    counts = [len(row) for row in pieces(uncut, data.train.texts + data.val.texts + data.test.texts)]
    print(f"BERT's tokeniser: requests average {sum(counts) / len(counts):.1f} word pieces, counting [CLS] and [SEP].")
    print(f"  The longest has {max(counts)}; {sum(c > config.MAX_PIECES for c in counts)} exceed the limit of {config.MAX_PIECES}.")


if __name__ == "__main__":
    main()
