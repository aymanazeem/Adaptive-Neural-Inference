import pytest

from src import config
from src.tokens import PAD_ID, encode, load_tokenizer, pad


def test_requests_are_wrapped_padded_and_masked(tokenizer_path):
    tokenizer = load_tokenizer(tokenizer_path, max_length=64)
    ids, mask = encode(tokenizer, ["Will it rain tomorrow?", "tell me my balance", "hi"])
    cls, sep = tokenizer.token_to_id("[CLS]"), tokenizer.token_to_id("[SEP]")
    lengths = mask.sum(dim=1).tolist()
    assert lengths == [7, 6, 3]  # [CLS] will it rain tomorrow ? [SEP], and so on
    assert ids.shape == (3, 7)
    for row, length in enumerate(lengths):
        assert ids[row, 0] == cls and ids[row, length - 1] == sep
        assert (ids[row, length:] == PAD_ID).all()


def test_unknown_words_become_the_unknown_piece_and_plurals_split(tokenizer_path):
    tokenizer = load_tokenizer(tokenizer_path, max_length=64)
    pieces = tokenizer.encode("zebra dollars").tokens
    assert pieces == ["[CLS]", "[UNK]", "dollars", "[SEP]"]
    assert tokenizer.encode("balances").tokens == ["[CLS]", "balance", "##s", "[SEP]"]


def test_there_must_be_something_to_pad():
    with pytest.raises(ValueError, match="no requests"):
        pad([])


TOKENIZER = config.BERT_FILES["tokenizer.json"].path


@pytest.mark.skipif(not TOKENIZER.exists(), reason="needs BERT's tokeniser, which `make data` downloads")
def test_berts_tokeniser_splits_the_word_the_docs_use_and_pads_with_the_same_id():
    tokenizer = load_tokenizer(TOKENIZER, 64)
    assert tokenizer.encode("itinerary").tokens == ["[CLS]", "it", "##iner", "##ary", "[SEP]"]
    assert tokenizer.token_to_id("[PAD]") == PAD_ID


def test_long_requests_are_cut_but_keep_their_end_marker(tokenizer_path):
    tokenizer = load_tokenizer(tokenizer_path, max_length=5)
    ids, mask = encode(tokenizer, ["what is the weather like in paris today"])
    assert ids.shape == (1, 5) and mask.all()
    assert ids[0, -1] == tokenizer.token_to_id("[SEP]")
