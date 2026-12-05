"""Unit tests for cv/scripts/make_raw_manifest.py (SYNTHETIC fixtures only)."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

import make_raw_manifest as m


def _write(root: Path, rel: str, data: bytes) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


@pytest.fixture()
def synthetic_tree(tmp_path: Path) -> Path:
    """SYNTHETIC raw tree mimicking a dataset layout; bytes are placeholders, not images."""
    root = tmp_path / "raw"
    _write(root, "LICENSE.txt", b"synthetic license\n")
    _write(root, "train_labels.csv", b"filename,class\n")
    _write(root, "TRAIN/a.jpg", b"synthetic-a")
    _write(root, "TRAIN/b.JPG", b"synthetic-b")
    _write(root, "TRAIN/a.xml", b"<annotation/>")
    _write(root, "TEST/c with space, comma.jpg", b"synthetic-c")
    _write(root, ".git/objects/zz", b"must be excluded")
    return root


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    p = tmp_path / "x.bin"
    data = os.urandom(3 * m.CHUNK_SIZE + 17)  # spans multiple chunks
    p.write_bytes(data)
    assert m.sha256_file(p) == hashlib.sha256(data).hexdigest()


def test_iter_entries_sorted_excludes_git(synthetic_tree: Path) -> None:
    paths = [e.path for e in m.iter_entries(synthetic_tree)]
    assert paths == sorted(paths)
    assert not any(p.startswith(".git/") for p in paths)
    assert "TEST/c with space, comma.jpg" in paths
    assert len(paths) == 6


def test_iter_entries_records_symlink_without_following(synthetic_tree: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside_secret.txt"
    outside.write_bytes(b"outside")
    (synthetic_tree / "link.jpg").symlink_to(outside)
    entries = {e.path: e for e in m.iter_entries(synthetic_tree)}
    link = entries["link.jpg"]
    assert link.kind == "symlink"
    assert link.size_bytes == 0
    assert link.sha256.startswith("symlink:")
    assert link.sha256 != "symlink:" + hashlib.sha256(b"outside").hexdigest()


def test_tree_digest_order_independent_and_content_sensitive(synthetic_tree: Path) -> None:
    entries = list(m.iter_entries(synthetic_tree))
    d1 = m.tree_digest(entries)
    assert m.tree_digest(list(reversed(entries))) == d1
    _write(synthetic_tree, "TRAIN/a.jpg", b"synthetic-a-modified")
    assert m.tree_digest(list(m.iter_entries(synthetic_tree))) != d1


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("TRAIN/a.jpg", ".jpg"),
        ("TRAIN/b.JPG", ".JPG"),
        ("x.tar.gz", ".gz"),
        ("README", "<none>"),
        (".gitignore", "<none>"),
        ("dir.v2/file", "<none>"),
    ],
)
def test_extension(path: str, expected: str) -> None:
    assert m.extension(path) == expected


def test_summarize_counts(synthetic_tree: Path) -> None:
    s = m.summarize(list(m.iter_entries(synthetic_tree)))
    assert s["file_count"] == 6
    assert s["by_top_level"] == {"<root>": 2, "TEST": 1, "TRAIN": 3}
    assert s["by_extension"] == {".JPG": 1, ".csv": 1, ".jpg": 2, ".txt": 1, ".xml": 1}
    assert s["by_extension_lowercase"][".jpg"] == 3
    assert s["by_top_level_and_extension"]["TRAIN"] == {".jpg": 2, ".xml": 1}
    assert s["total_size_bytes"] == sum(
        len(b) for b in [b"synthetic license\n", b"filename,class\n", b"synthetic-a", b"synthetic-b",
                         b"<annotation/>", b"synthetic-c"]
    )


def test_files_csv_round_trip_with_awkward_names(synthetic_tree: Path, tmp_path: Path) -> None:
    entries = list(m.iter_entries(synthetic_tree))
    out = tmp_path / "files.csv"
    m.write_files_csv(entries, out)
    assert m.read_files_csv(out) == entries


def test_diff_entries_detects_missing_added_changed(synthetic_tree: Path) -> None:
    before = list(m.iter_entries(synthetic_tree))
    (synthetic_tree / "TRAIN/a.xml").unlink()
    _write(synthetic_tree, "TRAIN/new.jpg", b"new")
    _write(synthetic_tree, "TRAIN/b.JPG", b"changed")
    diff = m.diff_entries(before, list(m.iter_entries(synthetic_tree)))
    assert diff == {"missing": ["TRAIN/a.xml"], "added": ["TRAIN/new.jpg"], "changed": ["TRAIN/b.JPG"]}


def test_find_license(synthetic_tree: Path) -> None:
    lic = m.find_license(list(m.iter_entries(synthetic_tree)))
    assert [x["path"] for x in lic] == ["LICENSE.txt"]


def test_count_lfs_pointers(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    _write(root, "a.jpg", b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 10\n")
    _write(root, "b.jpg", b"\xff\xd8\xff synthetic jpeg-ish bytes")
    assert m.count_lfs_pointers(root, list(m.iter_entries(root))) == 1


def _git_available() -> bool:
    try:
        return subprocess.run(["git", "--version"], capture_output=True, check=False).returncode == 0
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _git_available(), reason="git not installed")
def test_build_then_verify_cli_on_synthetic_git_repo(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    _write(root, "LICENSE.txt", b"synthetic license\n")
    _write(root, "TRAIN/a.jpg", b"synthetic-a")
    env_git = ["git", "-c", "user.name=synthetic", "-c", "user.email=synthetic@example.invalid", "-C", str(root)]
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run([*env_git, "add", "-A"], check=True)
    subprocess.run([*env_git, "commit", "-q", "-m", "synthetic"], check=True)
    out = tmp_path / "manifests"
    url = "https://example.invalid/synthetic.git"
    subprocess.run([*env_git, "remote", "add", "origin", url], check=True)

    assert m.main(["build", "--raw-dir", str(root), "--name", "syn", "--out-dir", str(out),
                   "--source-url", url]) == 0
    assert m.main(["verify", "--raw-dir", str(root), "--name", "syn", "--out-dir", str(out)]) == 0

    # Modify raw data -> verify must fail (raw is immutable).
    _write(root, "TRAIN/a.jpg", b"tampered")
    assert m.main(["verify", "--raw-dir", str(root), "--name", "syn", "--out-dir", str(out)]) == 1


@pytest.mark.skipif(not _git_available(), reason="git not installed")
def test_build_flags_dirty_worktree_and_wrong_commit(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    _write(root, "a.jpg", b"synthetic")
    g = ["git", "-c", "user.name=synthetic", "-c", "user.email=synthetic@example.invalid", "-C", str(root)]
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run([*g, "add", "-A"], check=True)
    subprocess.run([*g, "commit", "-q", "-m", "synthetic"], check=True)
    _write(root, "untracked.jpg", b"synthetic-untracked")
    rc = m.main(["build", "--raw-dir", str(root), "--name", "syn", "--out-dir", str(tmp_path / "o"),
                 "--source-url", "https://example.invalid/x.git", "--expected-commit", "0" * 40])
    assert rc == 1
