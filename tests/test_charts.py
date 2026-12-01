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
    gated = COMMITTED["two_stage"]["systems"]["gated exit, declining by distance"]["test"]["in_scope_accuracy"]["mean"]
    assert f"reach {100 * gated:.1f}% in-scope accuracy" in titles["trade_off"]


def test_a_title_whose_claim_no_longer_holds_is_refused(tmp_path):
    summary = copy.deepcopy(COMMITTED)
    for row in summary["joint"]["per_exit"]:
        row["accuracy"]["mean"] = 0.1
    with pytest.raises(ValueError, match="exits.png's title no longer holds"):
        draw_all(summary, tmp_path, report=lambda _: None)
    draw_all(summary, tmp_path, check=False, report=lambda _: None)
