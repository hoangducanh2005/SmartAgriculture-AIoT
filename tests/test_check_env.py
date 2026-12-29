"""Unit tests for src/cv/check_env.py (no GPU required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.cv import check_env as ce


def test_rel_to_repo_hides_paths_outside_repo(tmp_path: Path) -> None:
    assert ce._rel_to_repo(tmp_path / "x") == "<outside-repo>"
    assert ce._rel_to_repo(ce.REPO_ROOT / "src" / "cv") == "src/cv"


def test_rel_to_repo_does_not_follow_symlinks(tmp_path: Path, monkeypatch) -> None:
    # SYNTHETIC: a venv-like symlink inside the "repo" pointing outside it.
    repo = tmp_path / "repo"
    (repo / ".venv" / "bin").mkdir(parents=True)
    outside = tmp_path / "outside_python"
    outside.write_text("synthetic")
    (repo / ".venv" / "bin" / "python").symlink_to(outside)
    monkeypatch.setattr(ce, "REPO_ROOT", repo)
    assert ce._rel_to_repo(repo / ".venv" / "bin" / "python") == ".venv/bin/python"


def test_render_markdown_contains_status_and_checks() -> None:
    report = ce.EnvReport(generated_at_utc="2000-01-01T00:00:00Z", status="FAIL")
    report.checks = [ce.CheckResult("synthetic check", False, "synthetic detail")]
    md = ce.render_markdown(report)
    assert "**FAIL**" in md
    assert "| synthetic check | FAIL | synthetic detail |" in md


def test_require_cuda_false_does_not_fail_cuda_check() -> None:
    pytest.importorskip("torch")
    report = ce.EnvReport(generated_at_utc="2000-01-01T00:00:00Z")
    ce.collect_torch_cuda(report, require_cuda=False)
    cuda_checks = [c for c in report.checks if c.name == "torch.cuda.is_available"]
    assert len(cuda_checks) == 1 and cuda_checks[0].ok


def test_python_info_has_no_absolute_home_path() -> None:
    info = ce.collect_python()
    assert not str(info["executable"]).startswith("/")
