"""Field test scoring (no model: a fake predictor)."""

import hashlib
from types import SimpleNamespace

import pandas as pd
import pytest

from vision import field_eval as fe


def test_outcome_rules():
    assert fe.outcome("rust", {"rust"}, "rust") == "correct"
    assert fe.outcome("rust", {"rust", "cercospora"}, "cercospora") == "correct"
    assert fe.outcome("rust", {"rust"}, "unknown") == "abstain"
    assert fe.outcome("rust", {"rust"}, "phoma") == "wrong"
    assert fe.outcome("unknown", {"unknown"}, "unknown") == "correct"
    assert fe.outcome("unknown", {"unknown"}, "phoma") == "wrong"
    assert fe.outcome("unsure", {"unsure"}, "phoma") is None


def test_accepted_parses_optional_list():
    assert fe.accepted("rust", "rust;cercospora") == {"rust", "cercospora"}
    assert fe.accepted("healthy", float("nan")) == {"healthy"}  # empty cell read by pandas


class FakePredictor:
    def __init__(self, answers):
        self.answers = answers

    def predict(self, data, include_heatmap=True, detect_leaves=False):
        label = self.answers[data]
        return SimpleNamespace(
            label=label, confidence=0.9, is_ood=label == "unknown", leaves=[],
            top_k=[SimpleNamespace(label="phoma", score=0.9)],
        )  # fmt: skip


def _folder(tmp_path, images):
    (tmp_path / "images").mkdir()
    rows = []
    for name, data, expected, accept in images:
        (tmp_path / "images" / name).write_bytes(data)
        rows.append({"file": name, "md5": hashlib.md5(data).hexdigest(), "expected": expected,
                     "accept": accept, "confirmed": "no", "note": ""})  # fmt: skip
    labels = tmp_path / "labels.csv"
    pd.DataFrame(rows).to_csv(labels, index=False)
    return pd.read_csv(labels)


def test_evaluate_counts_outcomes(tmp_path):
    labels = _folder(
        tmp_path,
        [(f"{k}.png", k.encode(), exp, acc) for k, exp, acc in
         [("a", "healthy", ""), ("b", "rust", "rust;cercospora"), ("c", "rust", ""), ("d", "unsure", "")]],
    )  # fmt: skip
    fake = FakePredictor({b"a": "phoma", b"b": "cercospora", b"c": "unknown", b"d": "phoma"})
    r = fe.evaluate(fake, tmp_path, labels)
    assert (r["n"], r["n_scored"], r["correct"], r["abstain"], r["wrong"]) == (4, 3, 1, 1, 1)
    assert [i["outcome"] for i in r["images"]] == ["wrong", "correct", "abstain", None]


def test_evaluate_refuses_a_changed_image(tmp_path):
    labels = _folder(tmp_path, [("a.png", b"a", "healthy", "")])
    (tmp_path / "images" / "a.png").write_bytes(b"other")
    with pytest.raises(ValueError, match="md5"):
        fe.evaluate(FakePredictor({b"other": "healthy"}), tmp_path, labels)


def test_main_reports_missing_images(tmp_path, capsys):
    _folder(tmp_path, [("a.png", b"a", "healthy", "")])
    (tmp_path / "images" / "a.png").unlink()
    assert fe.main(["--dir", str(tmp_path), "--out", str(tmp_path / "out.json")]) == 1
    assert "missing" in capsys.readouterr().out
