import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from src import config
from src.encoder import EncoderConfig

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


@pytest.fixture
def sample_path():
    """A tiny file in CLINC150's format, written for these tests: 3 intents and a few out-of-scope requests."""
    return config.FIXTURES_DIR / "clinc_sample.json"


@pytest.fixture
def tokenizer_path(tmp_path, sample_path):
    """A word-piece tokeniser like BERT's, whose vocabulary is the sample's words plus '##s'."""
    normalizer = normalizers.BertNormalizer(lowercase=True)
    splitter = pre_tokenizers.BertPreTokenizer()
    raw = json.loads(sample_path.read_text())
    words = sorted({word for rows in raw.values() for text, _ in rows for word, _ in splitter.pre_tokenize_str(normalizer.normalize_str(text))})
    vocab = {piece: i for i, piece in enumerate(SPECIAL + words + ["##s"])}
    tokenizer = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizer
    tokenizer.pre_tokenizer = splitter
    tokenizer.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return path


# Its vocabulary has room for the sample tokeniser's 136 pieces. Its dropout is real, so that a
# model that left dropout on when answering would disagree with the reference.
TINY = EncoderConfig(vocab_size=160, hidden=32, layers=3, heads=4, intermediate=37, max_positions=40, dropout=0.1)


def reference_config(**extra):
    from transformers import BertConfig

    return BertConfig(
        vocab_size=TINY.vocab_size,
        hidden_size=TINY.hidden,
        num_hidden_layers=TINY.layers,
        num_attention_heads=TINY.heads,
        intermediate_size=TINY.intermediate,
        max_position_embeddings=TINY.max_positions,
        hidden_dropout_prob=TINY.dropout,
        attention_probs_dropout_prob=TINY.dropout,
        **extra,
    )


@pytest.fixture
def tiny_bert(tmp_path):
    """A small, randomly initialised BERT from Hugging Face's reference implementation, saved the way
    BERT's checkpoint is: every name prefixed with 'bert.'. All weights are perturbed, so a wrongly
    mapped LayerNorm or a swapped query and key would change the outputs."""
    from transformers import BertModel

    torch.manual_seed(0)
    reference = BertModel(reference_config()).eval()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    path = tmp_path / "model.safetensors"
    save_file({f"bert.{name}": tensor.contiguous() for name, tensor in reference.state_dict().items()}, str(path))
    return reference, path
