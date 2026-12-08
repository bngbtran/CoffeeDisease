import os
import stat
from pathlib import Path

import pytest

from data import provenance as pv


@pytest.fixture()
def raw(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    (root / "A").mkdir(parents=True)
    (root / "A" / "1.jpg").write_bytes(b"one")
    (root / "A" / "2.jpg").write_bytes(b"two")
    (root / "labels.csv").write_text("id,x\n0,1\n", encoding="utf-8")
    (root / "README.md").write_text("doc", encoding="utf-8")  # excluded
    (root / "eda").mkdir()
    (root / "eda" / "01_eda.ipynb").write_text("{}", encoding="utf-8")  # excluded folder
    return root


def test_manifest_round_trip_excludes_docs(raw: Path) -> None:
    entries = pv.build_manifest(raw)
    assert [e.path for e in entries] == ["A/1.jpg", "A/2.jpg", "labels.csv"]
    out = raw / "manifest.csv.gz"
    pv.write_manifest(entries, out)
    assert pv.read_manifest(out) == entries
    # manifest file itself is not picked up as data
    assert [e.path for e in pv.build_manifest(raw)] == ["A/1.jpg", "A/2.jpg", "labels.csv"]


def test_manifest_is_deterministic(raw: Path, tmp_path: Path) -> None:
    a, b = tmp_path / "a.gz", tmp_path / "b.gz"
    pv.write_manifest(pv.build_manifest(raw), a)
    pv.write_manifest(pv.build_manifest(raw), b)
    assert a.read_bytes() == b.read_bytes()


def test_verify_detects_missing_modified_extra(raw: Path) -> None:
    manifest = pv.build_manifest(raw)
    assert pv.verify(raw, manifest).ok

    (raw / "A" / "1.jpg").write_bytes(b"ONE")  # same size, different content
    (raw / "A" / "2.jpg").unlink()
    (raw / "A" / "3.jpg").write_bytes(b"new")
    report = pv.verify(raw, manifest)
    assert not report.ok
    assert report.modified == ["A/1.jpg"]
    assert report.missing == ["A/2.jpg"]
    assert report.extra == ["A/3.jpg"]


def test_lock_and_unlock(raw: Path) -> None:
    f = raw / "A" / "1.jpg"
    assert pv.set_readonly(raw, True) == 3
    assert not os.stat(f).st_mode & stat.S_IWUSR
    pv.set_readonly(raw, False)
    assert os.stat(f).st_mode & stat.S_IWUSR


def test_cli_verify_exit_code(raw: Path) -> None:
    assert pv.main(["build", "--root", str(raw)]) == 0
    assert pv.main(["verify", "--root", str(raw)]) == 0
    (raw / "labels.csv").write_text("changed", encoding="utf-8")
    assert pv.main(["verify", "--root", str(raw)]) == 1
