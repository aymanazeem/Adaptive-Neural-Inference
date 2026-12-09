"""A classifier that can answer after any of several layers, so an easy request can stop early.

Each exit is a small classifier that reads the [CLS] vector after one layer and scores every intent.
The same class builds the three kinds of model compared here: the full model (one exit, after the
last layer), the multi-exit model (an exit after every layer) and the shallow static models (only
the first few layers, with one exit after the last of them).
"""

from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from src import config as settings
from src.encoder import Encoder, EncoderConfig, pretrained_state
from src.tokens import PAD_ID, pad


class Exit(nn.Module):
    """BERT's pooler (a dense layer with tanh, which BERT learned in pretraining by judging whether
    one sentence follows another), then dropout and a linear layer that gives one score, a logit,
    per intent."""

    def __init__(self, hidden: int, classes: int, dropout: float):
        super().__init__()
        self.pool = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, classes)
        nn.init.normal_(self.out.weight, std=settings.BERT_SHAPE["init_std"])  # as BERT starts new layers
        nn.init.zeros_(self.out.bias)

    def forward(self, cls: torch.Tensor) -> torch.Tensor:
        return self.out(self.dropout(torch.tanh(self.pool(cls))))


class MultiExitModel(nn.Module):
    def __init__(self, config: EncoderConfig, classes: int, exits: tuple[int, ...]):
        """`exits` are the layers, counted from 1, that have a classifier; the last must be the final layer."""
        super().__init__()
        if not exits or list(exits) != sorted(set(exits)) or exits[0] < 1 or exits[-1] != config.layers:
            raise ValueError(f"exits {exits} must rise strictly from layer 1 or later and end at layer {config.layers}")
        self.encoder = Encoder(config)
        self.exit_layers = tuple(exits)
        self.exits = nn.ModuleList(Exit(config.hidden, classes, config.dropout) for _ in exits)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Run every layer. Returns each exit's logits, shape (batch, exits, classes), and the [CLS]
        vector each exit read, shape (batch, exits, hidden)."""
        hidden = self.encoder.embeddings(ids)
        logits, cls = [], []
        for depth, layer in enumerate(self.encoder.layers, start=1):
            hidden = layer(hidden, mask)
            if depth in self.exit_layers:
                cls.append(hidden[:, 0])
                logits.append(self.exits[len(logits)](cls[-1]))
        return torch.stack(logits, dim=1), torch.stack(cls, dim=1)

    def run_until(self, ids: torch.Tensor, stop) -> tuple[torch.Tensor, int]:
        """Classify one request, running layers only until `stop` accepts an exit's answer.

        `stop(position, logits, cls)` is asked at each exit, numbered from 0, and returns True to
        answer there; the last exit always answers. Returns the logits given and the number of
        layers run. `ids` holds one unpadded request, so no mask is needed; it is checked where it
        is, best on the CPU, and then moved to the model's device.
        """
        logits, _, depth = self.answer(ids, stop)
        return logits, depth

    @torch.inference_mode()
    def answer(self, ids: torch.Tensor, stop) -> tuple[torch.Tensor, torch.Tensor, int]:
        """As `run_until`, but also returns the [CLS] vector the answering exit read, which
        declining a request by its distance needs. With `stop` None, only the last exit runs."""
        if ids.shape[0] != 1:
            raise ValueError(f"run_until takes one request at a time, not {ids.shape[0]}: a batch would need a padding mask")
        if self.training:
            raise ValueError("run_until is for answering requests: call model.eval() first, so that dropout is off")
        if bool((ids == PAD_ID).any()):
            raise ValueError("this request contains padding, which run_until has no mask for: pass it unpadded")
        hidden = self.encoder.embeddings(ids.to(self.encoder.embeddings.word.weight.device))
        position = 0
        for depth, layer in enumerate(self.encoder.layers, start=1):
            hidden = layer(hidden)
            if depth != self.exit_layers[position]:
                continue
            last = depth == self.exit_layers[-1]
            if last or stop is not None:
                cls = hidden[:, 0]
                logits = self.exits[position](cls)
                if last or stop(position, logits, cls):
                    return logits, cls, depth
            position += 1
        raise AssertionError("the last layer always has an exit")

    @torch.inference_mode()
    def run_batch_until(self, ids: torch.Tensor, mask: torch.Tensor, stop, decline=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Classify a padded batch, dropping each request from the batch once `stop` accepts its
        answer, so the layers above run on fewer requests.

        `stop(position, logits, cls)` is asked at each exit about the requests still running and
        returns one True or False each, or None to stop none of them without reading anything; with
        `stop` None, only the last exit runs. `decline(position, logits, cls)`, if given, says which
        of the requests answered at an exit to decline. Returns every request's logits, [CLS]
        vector, layers run and whether it was declined, in the batch's order on the model's device.

        Reading a value back makes the CPU wait for the device, so each exit reads only how many
        requests finished there; finished and remaining requests are then picked out by position.
        """
        if self.training:
            raise ValueError("run_batch_until is for answering requests: call model.eval() first, so that dropout is off")
        device = self.encoder.embeddings.word.weight.device
        ids, mask = ids.to(device), mask.to(device)
        hidden = self.encoder.embeddings(ids)
        rows = torch.arange(len(ids), device=device)
        out_logits = torch.empty(len(ids), self.exits[0].out.out_features, device=device)
        out_cls = torch.empty(len(ids), hidden.shape[-1], device=device)
        layers = torch.zeros(len(ids), dtype=torch.long, device=device)
        declined = torch.zeros(len(ids), dtype=torch.bool, device=device)
        position = 0
        for depth, layer in enumerate(self.encoder.layers, start=1):
            hidden = layer(hidden, mask)
            if depth != self.exit_layers[position]:
                continue
            last = depth == self.exit_layers[-1]
            if not last and stop is None:
                position += 1
                continue
            cls = hidden[:, 0]
            logits = self.exits[position](cls)
            done = None if last else stop(position, logits, cls)
            if done is None and not last:
                position += 1
                continue
            if last:
                finished, kept, count = None, None, len(rows)
            else:
                count = int(done.sum())  # the one value read back at this exit
                order = torch.argsort((~done).to(torch.int32), stable=True)
                finished, kept = order[:count], order[count:]
            if count:
                if finished is None:
                    targets, answered, vectors = rows, logits, cls
                else:
                    targets, answered, vectors = rows.index_select(0, finished), logits.index_select(0, finished), cls.index_select(0, finished)
                out_logits.index_copy_(0, targets, answered)
                out_cls.index_copy_(0, targets, vectors)
                layers.index_fill_(0, targets, depth)
                if decline is not None:
                    declined[targets] = decline(position, answered, vectors)
            if last or count == len(rows):
                break
            rows, hidden, mask = rows.index_select(0, kept), hidden.index_select(0, kept), mask.index_select(0, kept)
            position += 1
        return out_logits, out_cls, layers, declined


@torch.no_grad()
def batched_forward(model: MultiExitModel, rows, device, batch_size: int = settings.INFERENCE_BATCH) -> tuple[torch.Tensor, torch.Tensor]:
    """Every exit's logits (rows, exits, classes) and [CLS] vectors (rows, exits, hidden) for many
    requests, on the CPU and in the rows' order. Requests run in order of length, so that batches
    carry little padding."""
    model.to(device).eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    logits = torch.empty(len(rows), len(model.exit_layers), model.exits[0].out.out_features)
    cls = torch.empty(len(rows), len(model.exit_layers), model.encoder.config.hidden)
    for start in range(0, len(rows), batch_size):
        chosen = order[start : start + batch_size]
        ids, mask = pad([rows[i] for i in chosen])
        batch_logits, batch_cls = model(ids.to(device), mask.to(device))
        logits[chosen] = batch_logits.float().cpu()
        cls[chosen] = batch_cls.float().cpu()
    return logits, cls


def from_pretrained(path: Path, classes: int, exits: tuple[int, ...], config: EncoderConfig = EncoderConfig()) -> MultiExitModel:
    """Build a model on BERT's published weights, keeping layers up to the last exit. Every exit
    starts from BERT's pooler; only the final linear layers start from scratch."""
    if not exits:
        raise ValueError("a model needs at least one exit")
    model = MultiExitModel(replace(config, layers=exits[-1]), classes, exits)
    state, pooler = pretrained_state(path, exits[-1])
    model.encoder.load_state_dict(state)
    with torch.no_grad():
        for head in model.exits:
            head.pool.weight.copy_(pooler["weight"])
            head.pool.bias.copy_(pooler["bias"])
    return model
