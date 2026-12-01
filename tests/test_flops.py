import torch
from torch.utils.flop_counter import FlopCounterMode

from src.encoder import Layer
from src.flops import exit_flops, layer_flops, request_flops
from src.model import Exit
from tests.conftest import TINY


def counted(module, *inputs) -> int:
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        module(*inputs)
    return counter.get_total_flops()


def test_a_layer_costs_what_pytorchs_own_counter_measures():
    layer = Layer(TINY).eval()
    for pieces in (1, 7, 30):
        assert layer_flops(pieces, TINY) == counted(layer, torch.randn(1, pieces, TINY.hidden))


def test_an_exit_costs_what_pytorchs_own_counter_measures():
    head = Exit(TINY.hidden, 150, 0.0).eval()
    assert exit_flops(150, TINY) == counted(head, torch.randn(1, TINY.hidden))


def test_a_request_adds_up_its_layers_exits_and_gates():
    total = request_flops([10, 10], [12, 3], [12, 3], [0, 3], 150)
    assert total[0] == 12 * layer_flops(10) + 12 * exit_flops(150)
    assert total[1] < total[0] / 3
