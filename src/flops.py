"""Counting the computation a request needs, in floating-point operations (FLOPs).

A multiply-add counts as two FLOPs, as is usual. Only matrix products are counted, because they
are almost all of a transformer's arithmetic. The count includes attention's products, which grow
with the square of the request's length, so it depends on how many word pieces a request has.
"""

import numpy as np

from src.encoder import EncoderConfig


def layer_flops(pieces, config: EncoderConfig = EncoderConfig()):
    """One encoder layer on requests of `pieces` word pieces (a number or an array)."""
    n, d, f = np.asarray(pieces, dtype=np.int64), config.hidden, config.intermediate
    projections = n * d * 3 * d + n * d * d + n * d * f + n * f * d
    attention = 2 * n * n * d  # scores, then the weighted sum of values
    return 2 * (projections + attention)


def exit_flops(classes: int, config: EncoderConfig = EncoderConfig()) -> int:
    """One exit: the pooler's dense layer, then the layer that scores every intent, on [CLS] only."""
    return 2 * (config.hidden * config.hidden + config.hidden * classes)


def gate_flops(classes: int, config: EncoderConfig = EncoderConfig()) -> int:
    """One Mahalanobis check: whiten the [CLS] vector by a matrix product, then find its squared
    distance to every intent's centre, counted like a matrix product: two FLOPs per dimension
    and centre."""
    return 2 * (config.hidden * config.hidden + classes * config.hidden)


def request_flops(pieces, layers_run, exits_checked, gates_checked, classes: int, config: EncoderConfig = EncoderConfig()):
    """The FLOPs of each request, given its length and how many layers, exits and gates it ran."""
    return (
        np.asarray(layers_run) * layer_flops(pieces, config)
        + np.asarray(exits_checked) * exit_flops(classes, config)
        + np.asarray(gates_checked) * gate_flops(classes, config)
    )


def main() -> None:
    """Print the network's size, and what a layer and an exit cost for a request of average length."""
    from src import config
    from src.data import load
    from src.download import fetch
    from src.encoder import Encoder
    from src.model import MultiExitModel
    from src.tokens import load_tokenizer, pieces

    data = load(fetch(config.CLINC_FULL))
    tokenizer = load_tokenizer(fetch(config.BERT_FILES["tokenizer.json"]), config.MAX_PIECES)
    lengths = [len(row) for row in pieces(tokenizer, data.train.texts + data.val.texts + data.test.texts)]
    average = round(sum(lengths) / len(lengths))
    shape, classes = EncoderConfig(), len(data.intents)

    def weights(module) -> int:
        return sum(p.numel() for p in module.parameters())

    bert = weights(Encoder(shape)) + shape.hidden * shape.hidden + shape.hidden  # with BERT's pooler
    every_layer = tuple(range(1, shape.layers + 1))
    full, multi = weights(MultiExitModel(shape, classes, every_layer[-1:])), weights(MultiExitModel(shape, classes, every_layer))
    layer, exit_cost = int(layer_flops(average, shape)), exit_flops(classes, shape)
    print(f"BERT-base has {bert:,} weights in its embeddings, {shape.layers} layers and pooler.")
    print(f"  The full model has {full:,}; a multi-exit model has {multi:,}, its {shape.layers - 1} extra exits adding {multi - full:,} ({100 * (multi - full) / full:.1f}%).")
    print(f"  For a request of {average} word pieces, the average, a layer takes {layer:,} FLOPs and an exit {exit_cost:,} ({100 * exit_cost / layer:.2f}% of a layer).")


if __name__ == "__main__":
    main()
