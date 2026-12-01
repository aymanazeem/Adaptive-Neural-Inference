from src.noise import add_typos

TEXT = "how much money is in my checking account at the moment, 2 days before payday"


def test_no_rate_means_no_slips():
    assert add_typos(TEXT, 0.0, seed=0) == TEXT


def test_the_same_text_rate_and_seed_give_the_same_slips():
    assert add_typos(TEXT, 0.2, seed=0) == add_typos(TEXT, 0.2, seed=0)
    assert add_typos(TEXT, 0.2, seed=0) != add_typos(TEXT, 0.2, seed=1)


def test_only_letters_slip():
    slipped = add_typos(TEXT, 1.0, seed=3)
    assert slipped != TEXT
    assert [c for c in slipped if not c.isalpha()] == [c for c in TEXT if not c.isalpha()]


def test_the_slips_are_pinned_so_a_change_in_them_shows():
    assert add_typos("will it rain in paris tomorrow", 0.2, seed=0) == "will ii rain in aprsi toomrrow"


def test_roughly_the_given_share_of_letters_slip():
    text = "the quick brown fox jumps over the lazy dog " * 50
    changed = sum(add_typos(text, 0.1, seed=s) != text for s in range(20))
    assert changed == 20
    lengths = [len(add_typos(text, 0.1, seed=s)) for s in range(20)]
    assert abs(sum(lengths) / 20 - len(text)) < 0.05 * len(text)  # drops and doubles roughly cancel out
