import torch
from torch.utils.flop_counter import FlopCounterMode

from src.encoder import Layer
from src.flops import exit_flops, layer_flops
from src.model import Exit
from tests.conftest import TINY


def counted(function, *inputs) -> int:
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        function(*inputs)
    return counter.get_total_flops()


def test_a_layer_costs_what_pytorchs_own_counter_measures():
    layer = Layer(TINY).eval()
    for pieces in (1, 7, 30):
        assert layer_flops(pieces, TINY) == counted(layer, torch.randn(1, pieces, TINY.hidden))


def test_an_exit_costs_what_pytorchs_own_counter_measures():
    head = Exit(TINY.hidden, 150, 0.0).eval()
    assert exit_flops(150, TINY) == counted(head, torch.randn(1, TINY.hidden))
