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


def test_every_long_copy_changes_and_drops_and_doubles_roughly_cancel_out():
    text = "the quick brown fox jumps over the lazy dog " * 50
    changed = sum(add_typos(text, 0.1, seed=s) != text for s in range(20))
    assert changed == 20
    lengths = [len(add_typos(text, 0.1, seed=s)) for s in range(20)]
    assert abs(sum(lengths) / 20 - len(text)) < 0.05 * len(text)


def test_each_letter_slips_with_the_given_probability():
    copies = 4000
    for rate in (0.05, 0.2):
        # A lone letter can't swap, so 3 of the 4 slips change it. In "ab", any slip of the a changes
        # the text, and a swap uses up the b; otherwise the b slips as a lone letter would.
        for text, expected in (("a", 0.75 * rate), ("ab", rate + (1 - rate) * 0.75 * rate)):
            changed = sum(add_typos(text, rate, seed=s) != text for s in range(copies)) / copies
            spread = (expected * (1 - expected) / copies) ** 0.5
            assert abs(changed - expected) < 4 * spread, (rate, text, changed, expected)
