import json
import random

import pytest

from src.data import OOS_LABEL, Dataset, Split, check_counts, halves, load, mean_words, normalise, repeats


def write(tmp_path, **splits):
    raw = {"train": [], "val": [], "test": [], "oos_train": [], "oos_val": [], "oos_test": []} | splits
    path = tmp_path / "data.json"
    path.write_text(json.dumps(raw))
    return path


def test_the_sample_loads_into_labelled_splits(sample_path):
    data = load(sample_path)
    assert data.intents == ("balance", "transfer", "weather")
    assert len(data.train) == 24 and OOS_LABEL not in data.train.labels
    assert (len(data.val.in_scope), len(data.val.out_of_scope)) == (9, 3)
    assert (len(data.test.in_scope), len(data.test.out_of_scope)) == (9, 4)
    assert data.test.texts[3] == "please transfer funds to maria"
    assert data.intents[data.test.labels[3]] == "transfer"


def test_out_of_scope_training_requests_are_never_loaded(sample_path):
    data = load(sample_path)
    assert "how do i bake bread" not in data.train.texts + data.val.texts + data.test.texts


def test_an_intent_missing_from_training_is_refused(tmp_path):
    path = write(tmp_path, train=[["hi", "greet"]], test=[["bye", "farewell"]])
    with pytest.raises(ValueError, match="farewell"):
        load(path)


def test_out_of_scope_requests_in_the_in_scope_training_split_are_refused(tmp_path):
    with pytest.raises(ValueError, match="oos"):
        load(write(tmp_path, train=[["hi", "greet"], ["what is love", "oos"]]))


def test_a_labelled_request_in_an_out_of_scope_split_is_refused(tmp_path):
    with pytest.raises(ValueError, match="greet"):
        load(write(tmp_path, train=[["hi", "greet"]], oos_test=[["hello", "greet"]]))


def published_sizes():
    intents = tuple(f"intent_{i:03d}" for i in range(150))

    def split(per_intent, oos):
        labels = [label for label in range(150) for _ in range(per_intent)] + [OOS_LABEL] * oos
        return Split(tuple(f"text {i}" for i in range(len(labels))), tuple(labels))

    return Dataset(intents, split(100, 0), split(20, 100), split(30, 1000))


def test_the_published_sizes_pass_the_check():
    check_counts(published_sizes())


def test_a_copy_with_other_sizes_is_refused(sample_path):
    with pytest.raises(ValueError, match="150"):
        check_counts(load(sample_path))


def test_an_intent_with_the_wrong_number_of_requests_is_refused():
    data = published_sizes()
    labels = list(data.train.labels)
    labels[0] = 1  # intent 0 loses one training request to intent 1, so the total stays 15,000
    moved = Dataset(data.intents, Split(data.train.texts, tuple(labels)), data.val, data.test)
    with pytest.raises(ValueError, match="intent_000"):
        check_counts(moved)


def test_a_missing_out_of_scope_request_is_refused():
    data = published_sizes()
    short = Dataset(data.intents, data.train, data.val, Split(data.test.texts[:-1], data.test.labels[:-1]))
    with pytest.raises(ValueError, match="999 out-of-scope"):
        check_counts(short)


def test_the_halves_share_every_label_evenly_and_never_overlap():
    labels = [0] * 20 + [1] * 20 + [OOS_LABEL] * 7
    first, second = halves(labels, seed=0)
    assert sorted(first + second) == list(range(len(labels)))
    for label, size in ((0, 10), (1, 10), (OOS_LABEL, 3)):
        assert sum(labels[i] == label for i in first) == size
    assert halves(labels, seed=0) == (first, second)
    assert halves(labels, seed=1) != (first, second)


def test_the_halves_are_pinned_and_do_not_rely_on_pythons_random_module(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("halves must not use the random module")

    for name in ("shuffle", "sample", "random", "choice"):
        monkeypatch.setattr(random, name, refuse)
        monkeypatch.setattr(random.Random, name, refuse)
    assert halves([0] * 4 + [1] * 4, seed=0) == ([2, 3, 4, 7], [0, 1, 5, 6])


def test_normalising_ignores_case_punctuation_and_spacing():
    assert normalise("  What's the   weather, today? ") == normalise("whats the weather today")
    assert normalise("send £50 to sam") != normalise("send £60 to sam")


def test_repeated_wording_is_counted_by_split_with_conflicting_labels():
    train = Split(("check my balance", "play jazz", "hello there"), (0, 1, 2))
    val = Split(("Check my balance!", "hello there", "play jazz"), (0, 1, OOS_LABEL))  # the last must not count
    test = Split(("play jazz", "hello there", "Check my balance", "play jazz"), (1, 2, 0, OOS_LABEL))
    found = repeats(Dataset(("balance", "music", "greeting"), train, val, test))
    assert found == {
        "in-scope validation requests like a training request": {"requests": 2, "with another label": 1},
        "in-scope test requests like a training request": {"requests": 3, "with another label": 0},
        "in-scope test requests like a validation request": {"requests": 2, "with another label": 1},
        "out-of-scope test requests like a training request": {"requests": 1, "with another label": 1},
    }


def test_the_average_length_counts_words_over_every_split():
    data = Dataset(("a",), Split(("one two", "three"), (0, 0)), Split(("four five six",), (0,)), Split(("seven",), (OOS_LABEL,)))
    assert mean_words(data) == 7 / 4
