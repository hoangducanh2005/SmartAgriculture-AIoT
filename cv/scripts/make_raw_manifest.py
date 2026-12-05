#!/usr/bin/env python3
"""P1.2 raw dataset provenance manifest.

Builds (or verifies) a provenance manifest for an immutable raw dataset
snapshot that was obtained with ``git clone``:

* source URL, git commit, commit date, working-tree cleanliness;
* license file path + sha256;
* per-file size and sha256 (``<name>.raw-files.csv``);
* file counts by top-level directory and by extension;
* a single ``tree_sha256`` fingerprint over all (path, sha256) pairs.

The manifest only describes bytes on disk. It does NOT parse annotations
(that is the P1.3 audit's job).

Security: the raw directory is untrusted third-party data. Nothing inside it
is executed; symlinks are recorded but never followed. Run with ``python -I``.

Usage:
    python -I cv/scripts/make_raw_manifest.py build \
        --raw-dir datasets/raw/plantdoc --name plantdoc \
        --source-url https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git \
        --expected-commit 4730a233a555b30ee98e0879c63ad25d82407455 \
        --out-dir datasets/manifests

    python -I cv/scripts/make_raw_manifest.py verify \
        --raw-dir datasets/raw/plantdoc --name plantdoc --out-dir datasets/manifests

Exit codes: 0 = OK, 1 = verification/consistency failure, 2 = usage/input error.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

MANIFEST_SCHEMA_VERSION = 1
CHUNK_SIZE = 1024 * 1024
LICENSE_CANDIDATES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "LICENCE", "COPYING")


@dataclass(frozen=True)
class FileEntry:
    """One file in the raw snapshot. ``path`` is POSIX, relative to the raw root."""

    path: str
    size_bytes: int
    sha256: str  # for symlinks: sha256 of the link target string, prefixed "symlink:"
    kind: str = "file"  # "file" | "symlink"


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_entries(root: Path, exclude_dirs: Iterable[str] = (".git",)) -> Iterator[FileEntry]:
    """Yield entries for every file under ``root`` in sorted, deterministic order.

    Directories named in ``exclude_dirs`` are skipped at any depth. Symlinks
    (to files or directories) are recorded as ``kind="symlink"`` and never followed.
    """
    excluded = set(exclude_dirs)
    stack: list[Path] = [root]
    collected: list[FileEntry] = []
    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            for de in it:
                p = Path(de.path)
                rel = p.relative_to(root).as_posix()
                if de.is_symlink():
                    target = os.readlink(p)
                    digest = hashlib.sha256(target.encode("utf-8", "surrogateescape")).hexdigest()
                    collected.append(FileEntry(rel, 0, f"symlink:{digest}", "symlink"))
                elif de.is_dir(follow_symlinks=False):
                    if de.name not in excluded:
                        stack.append(p)
                elif de.is_file(follow_symlinks=False):
                    collected.append(FileEntry(rel, de.stat(follow_symlinks=False).st_size, sha256_file(p)))
    yield from sorted(collected, key=lambda e: e.path)


def tree_digest(entries: Iterable[FileEntry]) -> str:
    """Order-independent fingerprint: sha256 over sorted ``path\\tsha256\\n`` lines."""
    h = hashlib.sha256()
    for e in sorted(entries, key=lambda x: x.path):
        h.update(f"{e.path}\t{e.sha256}\n".encode("utf-8", "surrogateescape"))
    return h.hexdigest()


def top_level(path: str) -> str:
    """Top-level directory of a relative POSIX path, or ``<root>`` for root files."""
    return path.split("/", 1)[0] if "/" in path else "<root>"


def extension(path: str) -> str:
    """File extension as written (case preserved), or ``<none>``."""
    name = path.rsplit("/", 1)[-1]
    if "." not in name or (name.startswith(".") and name.count(".") == 1):  # ".gitignore" has no ext
        return "<none>"
    return "." + name.rsplit(".", 1)[1]


def summarize(entries: list[FileEntry]) -> dict:
    """Counts by top-level dir, by extension (case-preserved and lowercased) and per dir+ext."""
    by_top = Counter(top_level(e.path) for e in entries)
    by_ext = Counter(extension(e.path) for e in entries)
    by_ext_lower = Counter(extension(e.path).lower() for e in entries)
    by_top_ext: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for e in entries:
        by_top_ext[top_level(e.path)][extension(e.path).lower()] += 1
    return {
        "file_count": len(entries),
        "symlink_count": sum(1 for e in entries if e.kind == "symlink"),
        "total_size_bytes": sum(e.size_bytes for e in entries),
        "by_top_level": dict(sorted(by_top.items())),
        "by_extension": dict(sorted(by_ext.items())),
        "by_extension_lowercase": dict(sorted(by_ext_lower.items())),
        "by_top_level_and_extension": {k: dict(sorted(v.items())) for k, v in sorted(by_top_ext.items())},
    }


def diff_entries(expected: list[FileEntry], actual: list[FileEntry]) -> dict[str, list[str]]:
    """Compare two snapshots by path and sha256."""
    exp = {e.path: e.sha256 for e in expected}
    act = {e.path: e.sha256 for e in actual}
    return {
        "missing": sorted(set(exp) - set(act)),
        "added": sorted(set(act) - set(exp)),
        "changed": sorted(p for p in set(exp) & set(act) if exp[p] != act[p]),
    }


def write_files_csv(entries: Iterable[FileEntry], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "size_bytes", "sha256", "kind"])
        for e in entries:
            w.writerow([e.path, e.size_bytes, e.sha256, e.kind])


def read_files_csv(path: Path) -> list[FileEntry]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        r = csv.DictReader(fh)
        return [FileEntry(row["path"], int(row["size_bytes"]), row["sha256"], row["kind"]) for row in r]


# ---------------------------------------------------------------------------
# Git provenance (read-only git plumbing; no repo hooks/code executed)
# ---------------------------------------------------------------------------


def _git(raw_dir: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", "-C", str(raw_dir), *args],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def git_provenance(raw_dir: Path) -> dict:
    status = _git(raw_dir, "status", "--porcelain", "--untracked-files=all")
    return {
        "remote_url": _git(raw_dir, "config", "--get", "remote.origin.url"),
        "commit": _git(raw_dir, "rev-parse", "HEAD"),
        "branch": _git(raw_dir, "rev-parse", "--abbrev-ref", "HEAD"),
        "commit_date": _git(raw_dir, "show", "-s", "--format=%cI", "HEAD"),
        "commit_subject": _git(raw_dir, "show", "-s", "--format=%s", "HEAD"),
        "is_shallow": _git(raw_dir, "rev-parse", "--is-shallow-repository") == "true",
        "worktree_clean": status == "" if status is not None else None,
        "tracked_file_count": len((_git(raw_dir, "ls-files") or "").splitlines()),
        "lfs_pointer_hint": None,  # filled in by build() from file contents
    }


def find_license(entries: list[FileEntry]) -> list[dict]:
    root_files = {e.path: e for e in entries if "/" not in e.path}
    return [
        {"path": name, "sha256": root_files[name].sha256, "size_bytes": root_files[name].size_bytes}
        for name in LICENSE_CANDIDATES
        if name in root_files
    ]


def count_lfs_pointers(raw_dir: Path, entries: list[FileEntry], max_size: int = 1024) -> int:
    """Count small files that look like Git LFS pointers (images not actually downloaded)."""
    n = 0
    for e in entries:
        if e.kind == "file" and e.size_bytes <= max_size:
            head = (raw_dir / e.path).read_bytes()[:64]
            if head.startswith(b"version https://git-lfs.github.com/spec"):
                n += 1
    return n


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _paths(out_dir: Path, name: str) -> tuple[Path, Path]:
    return out_dir / f"{name}.raw-manifest.json", out_dir / f"{name}.raw-files.csv"


def build(args: argparse.Namespace) -> int:
    raw_dir: Path = args.raw_dir
    if not raw_dir.is_dir():
        print(f"ERROR: raw dir not found: {raw_dir}", file=sys.stderr)
        return 2
    entries = list(iter_entries(raw_dir))
    git = git_provenance(raw_dir)
    lfs = count_lfs_pointers(raw_dir, entries)
    git["lfs_pointer_hint"] = lfs

    problems: list[str] = []
    if args.source_url and git["remote_url"] != args.source_url:
        problems.append(f"remote_url {git['remote_url']!r} != expected {args.source_url!r}")
    if args.expected_commit and git["commit"] != args.expected_commit:
        problems.append(f"commit {git['commit']!r} != expected {args.expected_commit!r}")
    if git["worktree_clean"] is not True:
        problems.append("git worktree is not clean: raw snapshot differs from the commit")
    if lfs:
        problems.append(f"{lfs} file(s) look like Git LFS pointers (content not downloaded)")

    manifest = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "name": args.name,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_by": "cv/scripts/make_raw_manifest.py",
        "raw_dir": args.raw_dir_label or raw_dir.as_posix(),
        "source": {
            "url": args.source_url,
            "paper": args.paper,
            "acquisition": "git clone (full history) of the default branch",
        },
        "git": git,
        "license": {
            "spdx_declared": args.license_spdx,
            "files": find_license(entries),
        },
        "tree_sha256": tree_digest(entries),
        "excluded_from_hashing": [".git/"],
        "summary": summarize(entries),
        "files_csv": _paths(args.out_dir, args.name)[1].name,
        "consistency_problems": problems,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path, files_path = _paths(args.out_dir, args.name)
    write_files_csv(entries, files_path)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    s = manifest["summary"]
    print(f"commit={git['commit']} clean={git['worktree_clean']} shallow={git['is_shallow']}")
    print(f"files={s['file_count']} bytes={s['total_size_bytes']} tree_sha256={manifest['tree_sha256']}")
    print(f"by_top_level={s['by_top_level']}")
    print(f"by_extension={s['by_extension']}")
    print(f"license_files={[f['path'] for f in manifest['license']['files']]}")
    for p in problems:
        print(f"PROBLEM: {p}")
    print(f"wrote {manifest_path} and {files_path}")
    return 1 if problems else 0


def verify(args: argparse.Namespace) -> int:
    manifest_path, files_path = _paths(args.out_dir, args.name)
    if not manifest_path.is_file() or not files_path.is_file():
        print(f"ERROR: manifest not found in {args.out_dir}", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = read_files_csv(files_path)
    actual = list(iter_entries(args.raw_dir))
    diff = diff_entries(expected, actual)
    digest_ok = tree_digest(actual) == manifest["tree_sha256"]
    commit = git_provenance(args.raw_dir)["commit"]
    commit_ok = commit == manifest["git"]["commit"]
    for k, v in diff.items():
        print(f"{k}: {len(v)}" + (f" e.g. {v[:5]}" if v else ""))
    print(f"tree_sha256 match: {digest_ok}; commit match: {commit_ok}")
    ok = digest_ok and commit_ok and not any(diff.values())
    print("VERIFY: OK" if ok else "VERIFY: MISMATCH")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("build", "verify"):
        sp = sub.add_parser(name)
        sp.add_argument("--raw-dir", type=Path, required=True)
        sp.add_argument("--name", required=True, help="dataset short name used for output file names")
        sp.add_argument("--out-dir", type=Path, required=True)
    b = sub.choices["build"]
    b.add_argument("--source-url", required=True)
    b.add_argument("--expected-commit", default=None, help="fail if HEAD differs")
    b.add_argument("--license-spdx", default=None, help="license declared by the upstream host (verify LICENSE file)")
    b.add_argument("--paper", default=None)
    b.add_argument("--raw-dir-label", default=None, help="repo-relative label stored instead of the given path")
    args = parser.parse_args(argv)
    return build(args) if args.cmd == "build" else verify(args)


if __name__ == "__main__":
    sys.exit(main())
