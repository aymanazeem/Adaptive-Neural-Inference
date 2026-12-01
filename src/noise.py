"""Typing slips, for testing whether harder versions of a request get more computation."""

import random
import string

SLIPS = ("drop", "double", "swap", "replace")


def add_typos(text: str, rate: float, seed: int) -> str:
    """Give about `rate` of a request's letters a slip: the letter dropped, doubled, swapped with the
    next one or replaced by a random letter. A swap with something other than a letter leaves the
    letter as it was. The same text, rate and seed give the same result on every Python version:
    every choice comes from `random()`, whose sequence Python promises not to change for a given
    seed under its version 2 seeding, unlike `choice` and `shuffle`."""
    rng = random.Random()
    rng.seed(f"{seed}:{rate}:{text}", version=2)
    letters = list(text)
    out = []
    i = 0
    while i < len(letters):
        letter = letters[i]
        if not letter.isalpha() or rng.random() >= rate:
            out.append(letter)
        else:
            slip = SLIPS[int(rng.random() * len(SLIPS))]
            if slip == "drop":
                pass
            elif slip == "double":
                out += [letter, letter]
            elif slip == "replace":
                others = [c for c in string.ascii_lowercase if c != letter.lower()]
                out.append(others[int(rng.random() * len(others))])
            elif i + 1 < len(letters) and letters[i + 1].isalpha():
                out += [letters[i + 1], letter]
                i += 1
            else:
                out.append(letter)
        i += 1
    return "".join(out)
