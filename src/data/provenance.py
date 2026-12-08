"""Dataset integrity: SHA-256 manifest, verification and read-only lock.

``dataset/`` holds the merged training dataset built by ``data.build_dataset``. This module records a
fingerprint of every file so that each team member can verify their local copy is identical to the
one the team trains on, and marks the files read-only to prevent accidental edits.

CLI::

    python -m data.provenance build   # write dataset/manifest.csv.gz
    python -m data.provenance verify  # compare local files with the manifest
    python -m data.provenance lock    # mark dataset files read-only
    python -m data.provenance unlock  # remove the read-only flag
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import os
import stat
import sys
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_ROOT = Path("dataset")
DEFAULT_MANIFEST = DEFAULT_ROOT / "manifest.csv.gz"
# Documentation, the manifest itself and the EDA notebook folder shipped in dataset.zip
# are not part of the data.
EXCLUDED_NAMES = frozenset({"README.md", "PROVENANCE.md", "manifest.csv.gz"})
EXCLUDED_DIRS = frozenset({"eda"})
MANIFEST_FIELDS = ("path", "bytes", "sha256")
_CHUNK = 1 << 20


@dataclass(frozen=True)
class ManifestEntry:
    path: str  # POSIX path relative to the dataset root
    bytes: int
    sha256: str


@dataclass
class VerifyReport:
    checked: int = 0
    missing: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.modified or self.extra)

    def summary(self) -> str:
        return (
            f"checked={self.checked} missing={len(self.missing)} "
            f"modified={len(self.modified)} extra={len(self.extra)} -> {'OK' if self.ok else 'MISMATCH'}"
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def iter_raw_files(root: Path) -> Iterator[Path]:
    """Yield every data file under ``root`` in a stable (sorted) order."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        for name in sorted(filenames):
            if name in EXCLUDED_NAMES:
                continue
            yield Path(dirpath) / name


def _entry(root: Path, path: Path) -> ManifestEntry:
    return ManifestEntry(path.relative_to(root).as_posix(), path.stat().st_size, sha256_file(path))


def build_manifest(root: Path, workers: int = 8) -> list[ManifestEntry]:
    files = list(iter_raw_files(root))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        entries = list(pool.map(lambda p: _entry(root, p), files))
    return sorted(entries, key=lambda e: e.path)


def write_manifest(entries: Iterable[ManifestEntry], path: Path) -> None:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(MANIFEST_FIELDS)
    for e in entries:
        writer.writerow((e.path, e.bytes, e.sha256))
    # Empty filename + mtime=0 keep the gzip output byte-identical for identical content.
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(buf.getvalue().encode("utf-8"))


def read_manifest(path: Path) -> list[ManifestEntry]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return [ManifestEntry(r["path"], int(r["bytes"]), r["sha256"]) for r in csv.DictReader(f)]


def verify(root: Path, manifest: list[ManifestEntry], workers: int = 8) -> VerifyReport:
    expected = {e.path: e for e in manifest}
    local = {p.relative_to(root).as_posix(): p for p in iter_raw_files(root)}
    report = VerifyReport()
    report.missing = sorted(set(expected) - set(local))
    report.extra = sorted(set(local) - set(expected))
    common = sorted(set(expected) & set(local))

    def changed(rel: str) -> bool:
        p, e = local[rel], expected[rel]
        return p.stat().st_size != e.bytes or sha256_file(p) != e.sha256

    with ThreadPoolExecutor(max_workers=workers) as pool:
        flags = list(pool.map(changed, common))
    report.modified = [rel for rel, bad in zip(common, flags, strict=True) if bad]
    report.checked = len(common)
    return report


def set_readonly(root: Path, readonly: bool = True) -> int:
    """Set or clear the read-only flag on every data file. Returns the number of files touched."""
    n = 0
    for p in iter_raw_files(root):
        mode = p.stat().st_mode
        new = mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH) if readonly else mode | stat.S_IWUSR
        if new != mode:
            os.chmod(p, new)
        n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["build", "verify", "lock", "unlock"])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)
    manifest_path = args.manifest or args.root / DEFAULT_MANIFEST.name

    if args.command == "build":
        entries = build_manifest(args.root)
        write_manifest(entries, manifest_path)
        total = sum(e.bytes for e in entries)
        print(f"wrote {manifest_path}: {len(entries)} files, {total / 1e9:.2f} GB")
    elif args.command == "verify":
        report = verify(args.root, read_manifest(manifest_path))
        print(report.summary())
        for label, items in (
            ("missing", report.missing),
            ("modified", report.modified),
            ("extra", report.extra),
        ):
            for rel in items[:20]:
                print(f"  {label}: {rel}")
        return 0 if report.ok else 1
    else:
        n = set_readonly(args.root, readonly=args.command == "lock")
        print(f"{args.command}ed {n} files under {args.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
