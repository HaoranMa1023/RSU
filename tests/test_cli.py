"""Tests for the ``run_rsu.py`` command-line entry point (the pipeline is mocked)."""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import rsu_pipeline
import run_rsu as cli


def pipeline_result(**overrides):
    result = dict(success=True, error=None, fallback=False, holes=[],
                  repaired_html="<!DOCTYPE html><p>Repaired</p>",
                  generated_screenshot_bytes=b"generated",
                  repaired_screenshot_bytes=b"repaired")
    result.update(overrides)
    return result


def write_inputs(tmp_path):
    target = tmp_path / "target.png"
    target.write_bytes(b"not decoded by the mocked pipeline")
    html = tmp_path / "generated.html"
    html.write_text("<!DOCTYPE html><p>Generated</p>", encoding="utf-8")
    return target, html


def test_cli_writes_repaired_html_and_screenshot(monkeypatch, tmp_path):
    calls = []

    def fake_run_rsu(**kwargs):
        calls.append(kwargs)
        return pipeline_result()

    monkeypatch.setattr(rsu_pipeline, "run_rsu", fake_run_rsu)
    target, html = write_inputs(tmp_path)
    output = tmp_path / "out" / "repaired.html"
    screenshot = tmp_path / "out" / "repaired.png"
    exit_code = cli.main([
        "--target", str(target), "--html", str(html), "--output", str(output),
        "--screenshot", str(screenshot), "--holes", "2", "--candidates", "4",
        "--representatives", "2", "--quiet",
    ])
    assert exit_code == 0
    assert output.read_text(encoding="utf-8") == "<!DOCTYPE html><p>Repaired</p>"
    assert screenshot.read_bytes() == b"repaired"
    assert calls == [dict(target_screenshot_path=str(target),
                          generated_html="<!DOCTYPE html><p>Generated</p>",
                          B=2, K=4, L_c=2, verbose=False)]


def test_cli_uses_paper_defaults(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(rsu_pipeline, "run_rsu",
                        lambda **kwargs: calls.append(kwargs) or pipeline_result())
    target, html = write_inputs(tmp_path)
    output = tmp_path / "repaired.html"
    assert cli.main(["--target", str(target), "--html", str(html), "--output", str(output)]) == 0
    assert (calls[0]["B"], calls[0]["K"], calls[0]["L_c"], calls[0]["verbose"]) == (3, 8, 3, True)


def test_cli_reports_failure_without_writing_output(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(rsu_pipeline, "run_rsu",
                        lambda **kwargs: pipeline_result(success=False, error="TimeoutError"))
    target, html = write_inputs(tmp_path)
    output = tmp_path / "repaired.html"
    assert cli.main(["--target", str(target), "--html", str(html), "--output", str(output)]) == 1
    assert not output.exists()
    assert "RSU failed: TimeoutError" in capsys.readouterr().err
