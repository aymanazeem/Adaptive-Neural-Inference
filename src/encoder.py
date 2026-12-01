"""BERT's encoder written out in PyTorch, so that each layer can be run, or skipped, on its own.

BERT (Devlin and others, 2019) gives every word piece a vector and refines all of them through a
stack of identical layers. In each layer every piece looks at every other piece (self-attention)
and is then transformed on its own (a feed-forward network). Running the layers one at a time is
what lets a model stop early, once it is confident of its answer.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from src import config as settings
from src.tokens import PAD_ID

BERT = settings.BERT_SHAPE


@dataclass(frozen=True)
class EncoderConfig:
    """The shape of the network. The defaults are BERT-base's, from `src/config.py`."""

    vocab_size: int = BERT["vocab_size"]
    hidden: int = BERT["hidden"]
    layers: int = BERT["layers"]
    heads: int = BERT["heads"]
    intermediate: int = BERT["intermediate"]
    max_positions: int = BERT["max_positions"]
    type_vocab: int = BERT["type_vocab"]
    eps: float = BERT["eps"]
    dropout: float = BERT["dropout"]


class Embeddings(nn.Module):
    """The starting vector of each piece: what the piece is, plus where it sits in the request."""

    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.word = nn.Embedding(config.vocab_size, config.hidden, padding_idx=PAD_ID)
        self.position = nn.Embedding(config.max_positions, config.hidden)
        self.token_type = nn.Embedding(config.type_vocab, config.hidden)
        self.norm = nn.LayerNorm(config.hidden, eps=config.eps)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.shape[1] > self.position.num_embeddings:
            raise ValueError(f"a request of {ids.shape[1]} word pieces is longer than the {self.position.num_embeddings} positions BERT knows")
        positions = self.position.weight[: ids.shape[1]]
        # Every request is a single sentence, so every piece has BERT's first segment type.
        return self.dropout(self.norm(self.word(ids) + positions + self.token_type.weight[0]))


class Layer(nn.Module):
    """One encoder layer: multi-head self-attention, then a feed-forward network, each wrapped in a
    residual connection (the input is added back to the output) and layer normalisation."""

    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.hidden, 3 * config.hidden)  # query, key and value projections in one matrix
        self.attention_out = nn.Linear(config.hidden, config.hidden)
        self.attention_norm = nn.LayerNorm(config.hidden, eps=config.eps)
        self.ffn_in = nn.Linear(config.hidden, config.intermediate)
        self.ffn_out = nn.Linear(config.intermediate, config.hidden)
        self.ffn_norm = nn.LayerNorm(config.hidden, eps=config.eps)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """`mask` is True on real pieces and False on padding, shape (batch, pieces); None means no padding."""
        batch, pieces, width = x.shape
        q, k, v = self.qkv(x).view(batch, pieces, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        attend = None if mask is None else mask[:, None, None, :]
        dropout = self.dropout.p if self.training else 0.0
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attend, dropout_p=dropout)
        attended = attended.transpose(1, 2).reshape(batch, pieces, width)
        x = self.attention_norm(x + self.dropout(self.attention_out(attended)))
        return self.ffn_norm(x + self.dropout(self.ffn_out(F.gelu(self.ffn_in(x)))))


class Encoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.config = config
        self.embeddings = Embeddings(config)
        self.layers = nn.ModuleList(Layer(config) for _ in range(config.layers))


def pretrained_state(path: Path, layers: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Read BERT's published weights into this encoder's names, for its first `layers` layers.

    Returns the encoder's state and BERT's pooler (a dense layer with tanh, which the classifiers
    reuse). The checkpoint's pretraining heads are ignored. Older checkpoints call LayerNorm's
    weight and bias gamma and beta, and some prefix every name with "bert.", so both forms are read.
    """
    published = {}
    for name, tensor in load_file(str(path)).items():
        name = name.removeprefix("bert.").replace(".gamma", ".weight").replace(".beta", ".bias")
        published[name] = tensor

    def take(name: str) -> torch.Tensor:
        if name not in published:
            raise KeyError(f"{path} has no weight called {name}")
        return published[name]

    state = {}
    for part, source in (("word", "word_embeddings"), ("position", "position_embeddings"), ("token_type", "token_type_embeddings")):
        state[f"embeddings.{part}.weight"] = take(f"embeddings.{source}.weight")
    for kind in ("weight", "bias"):
        state[f"embeddings.norm.{kind}"] = take(f"embeddings.LayerNorm.{kind}")
        for i in range(layers):
            bert = f"encoder.layer.{i}"
            state[f"layers.{i}.qkv.{kind}"] = torch.cat([take(f"{bert}.attention.self.{p}.{kind}") for p in ("query", "key", "value")])
            state[f"layers.{i}.attention_out.{kind}"] = take(f"{bert}.attention.output.dense.{kind}")
            state[f"layers.{i}.attention_norm.{kind}"] = take(f"{bert}.attention.output.LayerNorm.{kind}")
            state[f"layers.{i}.ffn_in.{kind}"] = take(f"{bert}.intermediate.dense.{kind}")
            state[f"layers.{i}.ffn_out.{kind}"] = take(f"{bert}.output.dense.{kind}")
            state[f"layers.{i}.ffn_norm.{kind}"] = take(f"{bert}.output.LayerNorm.{kind}")
    pooler = {kind: take(f"pooler.dense.{kind}") for kind in ("weight", "bias")}
    return state, pooler
