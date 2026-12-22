"""Tests for orca.yaml and scripts/setup_worktree.py."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import yaml

from scripts import setup_worktree

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "setup_worktree.py"


def _run_script(
    cwd: Path, env_overrides: dict[str, str | None]
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("ORCA_ROOT_PATH", None)
    env.pop("ORCA_WORKTREE_PATH", None)
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _cleanup_link(path: Path) -> None:
    if not os.path.lexists(path):
        return
    if setup_worktree._is_junction(path) or (os.name == "nt" and path.is_symlink()):
        os.rmdir(path)
    elif path.is_symlink():
        path.unlink()


def test_orca_yaml_declares_shared_dirs_and_single_command_setup():
    config = yaml.safe_load((REPO / "orca.yaml").read_text(encoding="utf-8"))
    assert config["worktree"]["sharedDirectories"] == [".agents", ".hindsight"]
    assert ".beads" not in config["worktree"]["sharedDirectories"]
    assert config["setupAgentStartupPolicy"] == "wait-for-setup"
    setup_cmd = config["scripts"]["setup"]
    assert isinstance(setup_cmd, str)
    assert "\n" not in setup_cmd
    assert "scripts/setup_worktree.py" in setup_cmd


def test_initial_run_and_idempotent_rerun(tmp_path: Path):
    root = tmp_path / "root"
    worktree = tmp_path / "worktree"
    (root / ".agents").mkdir(parents=True)
    (root / ".agents" / "mcp_config.json").write_text("{}", encoding="utf-8")
    (root / ".hindsight").mkdir(parents=True)
    (root / ".hindsight" / "config.toml").write_text("bank = 'demo'\n", encoding="utf-8")
    worktree.mkdir()

    try:
        first = setup_worktree.setup_worktree(root, worktree)
        assert first == {".agents": "linked", ".hindsight": "linked"}
        assert (worktree / ".agents" / "mcp_config.json").is_file()
        assert (worktree / ".hindsight" / "config.toml").is_file()
        if os.name == "nt":
            assert setup_worktree._is_junction(worktree / ".agents")
            assert setup_worktree._is_junction(worktree / ".hindsight")
        else:
            assert (worktree / ".agents").is_symlink()
            assert (worktree / ".hindsight").is_symlink()

        second = setup_worktree.setup_worktree(root, worktree)
        assert second == {".agents": "unchanged", ".hindsight": "unchanged"}
    finally:
        _cleanup_link(worktree / ".agents")
        _cleanup_link(worktree / ".hindsight")


def test_missing_optional_dirs_skip_cleanly(tmp_path: Path):
    root = tmp_path / "root"
    worktree = tmp_path / "worktree"
    (root / ".hindsight").mkdir(parents=True)
    worktree.mkdir()

    try:
        result = setup_worktree.setup_worktree(root, worktree)
        assert result == {".agents": "missing-source", ".hindsight": "linked"}
        assert not os.path.lexists(worktree / ".agents")
        assert (worktree / ".hindsight").is_dir()
    finally:
        _cleanup_link(worktree / ".hindsight")


def test_unset_orca_root_path_is_clean_noop(tmp_path: Path):
    worktree = tmp_path / "worktree"
    worktree.mkdir()

    proc = _run_script(worktree, {"ORCA_ROOT_PATH": None})
    assert proc.returncode == 0
    assert proc.stderr == ""
    assert list(worktree.iterdir()) == []


def test_existing_real_directory_is_never_overwritten(tmp_path: Path):
    root = tmp_path / "root"
    worktree = tmp_path / "worktree"
    (root / ".agents").mkdir(parents=True)
    (worktree / ".agents").mkdir(parents=True)
    sentinel = worktree / ".agents" / "local.txt"
    sentinel.write_text("keep", encoding="utf-8")

    result = setup_worktree.setup_worktree(root, worktree)
    assert result[".agents"] == "skipped-existing"
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_broken_link_is_replaced(tmp_path: Path):
    root = tmp_path / "root"
    stale = tmp_path / "stale"
    worktree = tmp_path / "worktree"
    (root / ".agents").mkdir(parents=True)
    stale.mkdir()
    worktree.mkdir()

    setup_worktree._create_dir_link(stale, worktree / ".agents")
    stale.rmdir()

    try:
        result = setup_worktree.setup_worktree(root, worktree)
        assert result[".agents"] == "linked"
        assert os.path.samefile(worktree / ".agents", root / ".agents")
    finally:
        _cleanup_link(worktree / ".agents")


def test_same_root_and_worktree_is_noop(tmp_path: Path):
    root = tmp_path / "root"
    (root / ".agents").mkdir(parents=True)

    assert setup_worktree.setup_worktree(root, root) == {}


def test_cli_invocation_links_and_reruns_idempotently(tmp_path: Path):
    root = tmp_path / "root"
    worktree = tmp_path / "worktree"
    (root / ".agents").mkdir(parents=True)
    (root / ".hindsight").mkdir(parents=True)
    worktree.mkdir()

    try:
        first = _run_script(worktree, {"ORCA_ROOT_PATH": str(root)})
        assert first.returncode == 0, first.stderr
        assert os.path.samefile(worktree / ".agents", root / ".agents")
        assert os.path.samefile(worktree / ".hindsight", root / ".hindsight")

        second = _run_script(worktree, {"ORCA_ROOT_PATH": str(root)})
        assert second.returncode == 0, second.stderr
        assert os.path.samefile(worktree / ".agents", root / ".agents")
    finally:
        _cleanup_link(worktree / ".agents")
        _cleanup_link(worktree / ".hindsight")


def test_pull_beads_dolt_skips_when_beads_dir_absent(tmp_path: Path, monkeypatch):
    called = False

    def _fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("subprocess.run should not be called")

    monkeypatch.setattr(setup_worktree.subprocess, "run", _fail_if_called)
    assert setup_worktree.pull_beads_dolt(tmp_path) is False
    assert called is False


def test_pull_beads_dolt_runs_with_15s_timeout(tmp_path: Path, monkeypatch):
    (tmp_path / ".beads").mkdir()
    captured: dict[str, object] = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr(setup_worktree.subprocess, "run", _fake_run)
    assert setup_worktree.pull_beads_dolt(tmp_path) is True
    assert captured["cmd"] == ["bd", "dolt", "pull"]
    assert captured["kwargs"]["cwd"] == tmp_path
    assert captured["kwargs"]["timeout"] == 15
    assert captured["kwargs"]["check"] is False


def test_pull_beads_dolt_is_non_fatal_on_errors(tmp_path: Path, monkeypatch):
    (tmp_path / ".beads").mkdir()

    def _raise_missing(*args, **kwargs):
        raise FileNotFoundError("bd not found")

    monkeypatch.setattr(setup_worktree.subprocess, "run", _raise_missing)
    assert setup_worktree.pull_beads_dolt(tmp_path) is False

    def _raise_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, timeout=15)

    monkeypatch.setattr(setup_worktree.subprocess, "run", _raise_timeout)
    assert setup_worktree.pull_beads_dolt(tmp_path) is False

    def _nonzero(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode=1)

    monkeypatch.setattr(setup_worktree.subprocess, "run", _nonzero)
    assert setup_worktree.pull_beads_dolt(tmp_path) is False
