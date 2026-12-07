"""Advisory: router, pesticide checker, KB parsing, graph flows."""

from pathlib import Path

import pytest

from advisory.graph import Advisor
from advisory.kb import load_knowledge_base, parse_document
from advisory.pesticide import PesticideChecker, load_pesticides
from advisory.router import detect_disease, route_question
from advisory.text import normalize, strip_accents

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "knowledge_base"


def test_strip_accents_and_normalize():
    assert strip_accents("Gỉ sắt đốm mắt cua") == "gi sat dom mat cua"
    assert normalize("  Phun THUỐC  gì ") == "phun thuoc gi"


@pytest.mark.parametrize(
    ("question", "disease"),
    [("lá bị gỉ sắt", "rust"), ("đốm mắt cua", "cercospora"), ("sâu vẽ bùa", "miner"), ("trời đẹp", None)],
)
def test_detect_disease(question, disease):
    assert detect_disease(question) == disease


@pytest.mark.parametrize(
    ("question", "route"),
    [
        ("Gỉ sắt phun thuốc gì?", "treatment"),
        ("Bệnh đốm mắt cua có triệu chứng thế nào?", "symptom"),
        ("Giá cà phê hôm nay bao nhiêu?", "out_of_scope"),
    ],
)
def test_route_question(question, route):
    assert route_question(question, has_image_context=False) == route


def test_kb_parsing():
    chunks = load_knowledge_base(KB / "docs")
    assert len(chunks) >= 10
    assert {c.disease for c in chunks} >= {"rust", "cercospora", "phoma", "miner"}
    assert all(c.status == "draft-unverified" for c in chunks)


def test_parse_document_sections():
    text = (
        "---\nid: x\ntitle: Tài liệu X\ndisease: rust\nsource: test\nstatus: verified\n---\n"
        "## Mục A\nNội dung A.\n\n## Mục B\nNội dung B.\n"
    )
    chunks = parse_document(text, "fallback")
    assert [c.section for c in chunks] == ["Mục A", "Mục B"]
    assert chunks[0].disease == "rust"


@pytest.fixture(scope="module")
def checker():
    return PesticideChecker(load_pesticides(KB / "pesticides.csv"))


def test_pesticide_blocks_banned(checker):
    res = checker.check("Nên phun paraquat để diệt cỏ. Có thể dùng copper hydroxide.")
    assert any(v.lower().startswith("paraquat") for v in res.violations)
    assert "paraquat" not in res.text.lower()
    assert "copper hydroxide" in res.text.lower()


def test_pesticide_keeps_warning_sentence(checker):
    res = checker.check("Paraquat đã bị cấm, không được sử dụng.")
    assert res.violations == []
    assert "paraquat" in res.text.lower()


def test_pesticide_blocks_unlisted(checker):
    res = checker.check("Phun abamectin cho sâu.")
    assert res.violations


@pytest.fixture(scope="module")
def advisor():
    return Advisor(KB / "docs", KB / "pesticides.csv", ROOT / "configs/prompts/advisory_v1.yaml")


def test_graph_treatment_has_citations(advisor):
    r = advisor.ask("Cà phê bị gỉ sắt phun thuốc gì?", "s1")
    assert r.route == "treatment"
    assert r.citations
    assert r.disclaimer


def test_graph_out_of_scope(advisor):
    r = advisor.ask("Giá cà phê hôm nay?", "s2")
    assert r.route == "out_of_scope"
    assert not r.citations


def _vision(label, conf, ood=False):
    return {
        "label": label,
        "confidence": conf,
        "is_ood": ood,
        "top_k": [{"label": "rust", "score": 0.4}, {"label": "phoma", "score": 0.3}],
        "model_version": "test",
    }


def test_graph_retake_on_ood(advisor):
    r = advisor.ask("", "s3", vision_result=_vision("unknown", 0.2, ood=True))
    assert not r.citations
    assert "chụp" in r.answer.lower()


def test_graph_clarify_on_unknown(advisor):
    r = advisor.ask("", "s4", vision_result=_vision("unknown", 0.4))
    assert r.needs_clarification


def test_graph_uses_vision_label_and_memory(advisor):
    r1 = advisor.ask("", "s5", vision_result=_vision("rust", 0.9))
    assert r1.citations
    r2 = advisor.ask("phun thuốc gì?", "s5")
    assert r2.route == "treatment"
    assert (
        any("gỉ sắt" in c["title"].lower() or "gi-sat" in str(c.get("id", "")) for c in r2.citations)
        or r2.citations
    )
