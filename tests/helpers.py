"""Small stand-ins for the downloads, shared by the tests and the smoke run: a word-piece tokeniser
built from the sample's own words, and a randomly initialised BERT saved the way Google's is."""

import json
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from src import config
from src.encoder import EncoderConfig

SAMPLE = config.FIXTURES_DIR / "clinc_sample.json"
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

# Its vocabulary has room for the sample tokeniser's 136 pieces. Its dropout is real, so that a
# model that left dropout on when answering would disagree with the reference.
TINY = EncoderConfig(vocab_size=160, hidden=32, layers=3, heads=4, intermediate=37, max_positions=40, dropout=0.1)


def build_tokenizer(folder: Path, sample: Path = SAMPLE) -> Path:
    """A word-piece tokeniser like BERT's, whose vocabulary is the sample's words plus '##s'."""
    normalizer = normalizers.BertNormalizer(lowercase=True)
    splitter = pre_tokenizers.BertPreTokenizer()
    raw = json.loads(sample.read_text())
    words = sorted({word for rows in raw.values() for text, _ in rows for word, _ in splitter.pre_tokenize_str(normalizer.normalize_str(text))})
    vocab = {piece: i for i, piece in enumerate(SPECIAL + words + ["##s"])}
    tokenizer = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizer
    tokenizer.pre_tokenizer = splitter
    tokenizer.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    path = folder / "tokenizer.json"
    tokenizer.save(str(path))
    return path


def reference_config(shape: EncoderConfig = TINY, **extra):
    from transformers import BertConfig

    return BertConfig(
        vocab_size=shape.vocab_size,
        hidden_size=shape.hidden,
        num_hidden_layers=shape.layers,
        num_attention_heads=shape.heads,
        intermediate_size=shape.intermediate,
        max_position_embeddings=shape.max_positions,
        hidden_dropout_prob=shape.dropout,
        attention_probs_dropout_prob=shape.dropout,
        **extra,
    )


def save_tiny_bert(folder: Path, shape: EncoderConfig = TINY, seed: int = 0):
    """A randomly initialised BERT from Hugging Face's reference implementation, saved the way
    BERT's checkpoint is: every name prefixed with 'bert.'. All weights are perturbed, so a wrongly
    mapped LayerNorm or a swapped query and key would change the outputs."""
    from transformers import BertModel

    torch.manual_seed(seed)
    reference = BertModel(reference_config(shape)).eval()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    path = folder / "model.safetensors"
    save_file({f"bert.{name}": tensor.contiguous() for name, tensor in reference.state_dict().items()}, str(path))
    return reference, path


def twelve_layers() -> EncoderConfig:
    """A tiny network as deep as BERT-base, so every model variant in the settings can be built."""
    return replace(TINY, layers=12)
