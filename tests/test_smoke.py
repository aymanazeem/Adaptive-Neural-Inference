from tests.smoke import run_smoke


def test_the_whole_pipeline_runs_at_toy_scale(tmp_path):
    lines = []
    run_smoke(tmp_path, report=lines.append)
    assert lines[-1].startswith("Smoke run passed")
