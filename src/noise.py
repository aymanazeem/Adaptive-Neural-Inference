"""Typing slips, for testing whether harder versions of a request get more computation."""

import random
import string

SLIPS = ("drop", "double", "swap", "replace")


def add_typos(text: str, rate: float, seed: int) -> str:
    """Corrupt about `rate` of a request's letters with a slip: the letter dropped, doubled, swapped
    with the next one or replaced by a random letter. The same text, rate and seed give the same
    result on every Python version: every choice comes from `random()`, whose sequence for a given
    seed Python promises not to change, unlike `choice` and `shuffle`."""
    rng = random.Random(f"{seed}:{rate}:{text}")
    letters = list(text)
    out = []
    i = 0
    while i < len(letters):
        letter = letters[i]
        if not letter.isalpha() or rng.random() >= rate:
            out.append(letter)
            i += 1
            continue
        slip = SLIPS[int(rng.random() * len(SLIPS))]
        if slip == "double":
            out += [letter, letter]
        elif slip == "swap" and i + 1 < len(letters) and letters[i + 1].isalpha():
            out += [letters[i + 1], letter]
            i += 1
        elif slip == "replace":
            others = [c for c in string.ascii_lowercase if c != letter.lower()]
            out.append(others[int(rng.random() * len(others))])
        elif slip == "swap":
            out.append(letter)
        i += 1
    return "".join(out)
