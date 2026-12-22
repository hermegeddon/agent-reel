#!/usr/bin/env python3
"""Link local-only shared directories from the root checkout into an Orca worktree.

Cross-platform fallback alongside ``orca.yaml`` ``worktree.sharedDirectories``:
creates NTFS directory junctions on Windows (no admin or Developer Mode required)
and directory symlinks on POSIX. Safe to re-run and safe when optional directories
or ``ORCA_ROOT_PATH`` are absent.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

SHARED_DIRS: tuple[str, ...] = (".agents", ".hindsight")
BEADS_PULL_TIMEOUT_SECONDS = 15


def _is_junction(path: Path) -> bool:
    if hasattr(os.path, "isjunction"):
        return os.path.isjunction(path)
    if os.name != "nt":
        return False
    try:
        return bool(os.lstat(path).st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT)
    except (AttributeError, OSError):
        return False


def _is_link(path: Path) -> bool:
    return path.is_symlink() or _is_junction(path)


def _remove_broken_link(path: Path) -> None:
    # On Windows, directory junctions and directory symlinks require rmdir rather than unlink.
    if _is_junction(path):
        os.rmdir(path)
        return
    if os.name == "nt":
        try:
            os.rmdir(path)
            return
        except OSError:
            pass
    path.unlink()


def _create_dir_link(source: Path, target: Path) -> None:
    if os.name == "nt":
        import _winapi

        # NTFS junctions work without admin rights or Windows Developer Mode.
        _winapi.CreateJunction(str(source), str(target))
        return
    os.symlink(source, target, target_is_directory=True)


def _link_one(root_dir: Path, worktree_dir: Path, name: str) -> str:
    source = root_dir / name
    if not source.is_dir():
        return "missing-source"

    resolved_source = source.resolve()
    target = worktree_dir / name

    if _is_link(target):
        if target.exists():
            if os.path.samefile(target, resolved_source):
                return "unchanged"
            print(
                f"setup_worktree: skipping {name} (link points elsewhere: {target.resolve()})",
                file=sys.stderr,
            )
            return "skipped-other-link"
        _remove_broken_link(target)
    elif os.path.lexists(target):
        print(
            f"setup_worktree: skipping {name} (real path already exists)",
            file=sys.stderr,
        )
        return "skipped-existing"

    _create_dir_link(resolved_source, target)
    return "linked"


def setup_worktree(
    root_dir: Path | None,
    worktree_dir: Path,
    names: tuple[str, ...] = SHARED_DIRS,
) -> dict[str, str]:
    if root_dir is None or not root_dir.is_dir():
        return {}
    if not worktree_dir.is_dir() or os.path.samefile(root_dir, worktree_dir):
        return {}

    return {name: _link_one(root_dir, worktree_dir, name) for name in names}


def pull_beads_dolt(
    worktree_dir: Path,
    timeout: float = BEADS_PULL_TIMEOUT_SECONDS,
) -> bool:
    """Best-effort, timeout-bounded, non-fatal `bd dolt pull` for a worktree."""
    if not (worktree_dir / ".beads").is_dir():
        return False
    try:
        result = subprocess.run(
            ["bd", "dolt", "pull"],
            cwd=worktree_dir,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def main() -> int:
    raw_worktree = os.environ.get("ORCA_WORKTREE_PATH", "").strip()
    worktree_dir = Path(raw_worktree) if raw_worktree else Path.cwd()
    if not worktree_dir.is_dir():
        print(
            f"setup_worktree: worktree directory does not exist ({worktree_dir}); skipping",
            file=sys.stderr,
        )
        return 0

    raw_root = os.environ.get("ORCA_ROOT_PATH", "").strip()
    if raw_root:
        root_dir = Path(raw_root)
        if root_dir.is_dir():
            setup_worktree(root_dir, worktree_dir)
        else:
            print(
                f"setup_worktree: ORCA_ROOT_PATH is not a directory ({root_dir}); skipping",
                file=sys.stderr,
            )

    pull_beads_dolt(worktree_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
