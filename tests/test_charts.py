import copy
import json

import pytest

from src import config
from src.charts import CHARTS, draw_all

COMMITTED = json.loads((config.RESULTS_DIR / "evaluation.json").read_text())["summary"]


def test_every_chart_is_drawn_from_the_committed_results_with_their_numbers_in_its_title(tmp_path):
    titles = draw_all(COMMITTED, tmp_path, report=lambda _: None)
    assert set(titles) == set(CHARTS)
    for name in CHARTS:
        assert (tmp_path / f"{name}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    systems = COMMITTED["two_stage"]["systems"]
    full = COMMITTED["full"]["systems"]["last exit, declining by distance"]["test"]
    fixed, gated = systems["confidence exit, declining by distance"]["test"], systems["gated exit, declining by distance"]["test"]
    share = fixed["gflops_in_scope"]["mean"] / full["gflops_in_scope"]["mean"]
    drop = 100 * (full["in_scope_accuracy"]["mean"] - fixed["in_scope_accuracy"]["mean"])
    assert f"to {share:.0%} of the full model's but costs {drop:.1f} points" in titles["trade_off"]
    assert f"keeps {100 * gated['in_scope_accuracy']['mean']:.1f}%" in titles["trade_off"]


def test_the_latency_chart_is_drawn_from_the_committed_timings(tmp_path):
    timings = json.loads((config.RESULTS_DIR / "benchmark.json").read_text())
    titles = draw_all(COMMITTED, tmp_path, timings, report=lambda _: None)
    assert (tmp_path / "latency.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    times = {label: timings["systems"][label]["cpu"]["summary"]["mean_ms"]["mean"] for label in ("full, last exit, declining by distance", "two_stage, confidence exit, declining by distance")}
    share = times["two_stage, confidence exit, declining by distance"] / times["full, last exit, declining by distance"]
    assert f"takes {share:.0%} of the full model's time on the CPU" in titles["latency"]
    flops = {label: timings["systems"][label]["cpu"]["summary"]["gflops"]["mean"] for label in times}
    assert f"only {flops['two_stage, confidence exit, declining by distance'] / flops['full, last exit, declining by distance']:.0%} of its FLOPs on the same requests" in titles["latency"]


def test_a_title_whose_claim_no_longer_holds_is_refused(tmp_path):
    summary = copy.deepcopy(COMMITTED)
    for row in summary["joint"]["per_exit"]:
        row["accuracy"]["mean"] = 0.1
    with pytest.raises(ValueError, match="exits.png's title no longer holds"):
        draw_all(summary, tmp_path, report=lambda _: None)
    draw_all(summary, tmp_path, check=False, report=lambda _: None)
