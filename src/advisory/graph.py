"""Advisory Assistant as a LangGraph StateGraph (design: docs/design/07-advisory-langgraph.md).

vision_gate ─┬─ retake ─────────────────────────────────────────────┐
             ├─ clarify ────────────────────────────────────────────┤
             └─ router ─┬─ out_of_scope ────────────────────────────┤
                        └─ retrieval ─┬─ no_document ───────────────┤
                                      └─ answer → citation_check → pesticide_check → END
"""

from __future__ import annotations

import operator
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import yaml
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from advisory.kb import Chunk, load_knowledge_base
from advisory.llm import LLM, LLMError
from advisory.pesticide import PesticideChecker, load_pesticides
from advisory.retriever import Hit, TfidfRetriever
from advisory.router import detect_disease, route_question
from advisory.text import sentences

LABEL_VI = {
    "healthy": "Lá khoẻ",
    "rust": "Bệnh gỉ sắt",
    "cercospora": "Bệnh đốm mắt cua",
    "phoma": "Bệnh do nấm Phoma",
    "miner": "Sâu đục lá (sâu vẽ bùa)",
    "unknown": "Chưa xác định",
}

CLARIFY_QUESTIONS = {
    "rust": "Mặt dưới lá có lớp bột màu vàng cam không?",
    "cercospora": "Vết bệnh có tâm màu xám trắng và viền vàng, giống mắt cua không?",
    "phoma": "Vết nâu đen có bắt đầu từ mép hoặc chóp lá non không?",
    "miner": "Có vết đục màu nâu mà lớp biểu bì phía trên bóc ra được không?",
    "healthy": "Trên lá có vết đốm, vết đục hay lớp bột nào không?",
}

SECTION_PRIORITY = {
    "treatment": ("biện pháp hoá học", "biện pháp canh tác", "nguyên tắc"),
    "symptom": ("tác nhân và triệu chứng", "điều kiện phát sinh"),
    "general": (),
}


class AdvisoryState(TypedDict, total=False):
    messages: Annotated[list[dict[str, str]], operator.add]
    question: str
    vision_result: dict[str, Any] | None
    new_image: bool
    route: Literal["symptom", "treatment", "general", "out_of_scope"] | None
    disease: str | None
    needs_clarification: bool
    context: list[Hit]
    answer: str
    citations: list[dict[str, Any]]
    violations: list[str]
    prompt_version: str
    used_llm: bool


@dataclass
class AdvisoryResult:
    session_id: str
    trace_id: str
    route: str
    answer: str
    citations: list[dict[str, Any]]
    violations: list[str]
    needs_clarification: bool
    disclaimer: str | None
    used_llm: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class Advisor:
    def __init__(
        self,
        kb_dir: str | Path = "knowledge_base/docs",
        pesticides_csv: str | Path = "knowledge_base/pesticides.csv",
        prompts_path: str | Path = "configs/prompts/advisory_v1.yaml",
        llm: LLM | None = None,
        top_k: int = 3,
        min_score: float = 0.08,
    ) -> None:
        self.prompts = yaml.safe_load(Path(prompts_path).read_text(encoding="utf-8"))
        chunks = load_knowledge_base(kb_dir)
        self.chunk_by_id = {c.id: c for c in chunks}
        self.retriever = TfidfRetriever(chunks)
        self.checker = PesticideChecker(load_pesticides(pesticides_csv))
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        self.graph = self._build().compile(checkpointer=InMemorySaver())

    # ------------------------------------------------------------------ nodes
    def _vision_gate(self, state: AdvisoryState) -> dict[str, Any]:
        return {
            "needs_clarification": False,
            "violations": [],
            "citations": [],
            "used_llm": False,
            "prompt_version": self.prompts.get("version", "advisory_v1"),
        }

    def _gate_edge(self, state: AdvisoryState) -> str:
        vr = state.get("vision_result")
        if not state.get("new_image") or not vr:
            return "router"
        if vr.get("is_ood"):
            return "retake"
        if vr.get("label") == "unknown" and not detect_disease(state.get("question", "")):
            return "clarify"
        return "router"

    def _retake(self, state: AdvisoryState) -> dict[str, Any]:
        reason = "ví dụ chụp xa nhiều lá, nền phức tạp, ảnh mờ hoặc không phải lá cà phê"
        text = self.prompts["retake"].format(reason=reason).strip()
        return {"answer": text, "route": "symptom", "messages": [{"role": "assistant", "content": text}]}

    def _clarify(self, state: AdvisoryState) -> dict[str, Any]:
        vr = state["vision_result"] or {}
        top = [s for s in vr.get("top_k", []) if s["label"] in CLARIFY_QUESTIONS][:2]
        cands = ", ".join(f"{LABEL_VI[s['label']]} ({s['score']:.0%})" for s in top)
        qs = [CLARIFY_QUESTIONS[s["label"]] for s in top] or [CLARIFY_QUESTIONS["healthy"]]
        text = (
            f"Ảnh chưa đủ rõ để kết luận. Các khả năng: {cands}.\n"
            "Bạn giúp mình trả lời thêm:\n" + "\n".join(f"- {q}" for q in qs)
        )
        return {
            "answer": text,
            "route": "symptom",
            "needs_clarification": True,
            "messages": [{"role": "assistant", "content": text}],
        }

    def _router(self, state: AdvisoryState) -> dict[str, Any]:
        q = state.get("question", "")
        vr = state.get("vision_result") or {}
        has_image = bool(vr) and not vr.get("is_ood")
        route = (
            route_question(q, has_image_context=has_image)
            if q.strip()
            else ("symptom" if has_image else "general")
        )
        disease = detect_disease(q)
        if disease is None and vr.get("label") not in (None, "unknown", "healthy"):
            disease = vr["label"]
        if disease is None and (vr.get("label") == "healthy" or route == "general"):
            disease = "general"  # prefer the general-care documents
        return {"route": route, "disease": disease}

    def _route_edge(self, state: AdvisoryState) -> str:
        return "out_of_scope" if state["route"] == "out_of_scope" else "retrieval"

    def _out_of_scope(self, state: AdvisoryState) -> dict[str, Any]:
        text = self.prompts["out_of_scope"].strip()
        return {"answer": text, "messages": [{"role": "assistant", "content": text}]}

    def _retrieval(self, state: AdvisoryState) -> dict[str, Any]:
        disease = state.get("disease")
        q = state.get("question", "")
        if disease and disease != "general":
            q = f"{LABEL_VI[disease]} {q}"
        route = state.get("route") or "general"
        if route == "treatment":
            q += " biện pháp phòng trừ thuốc"
        hits = self.retriever.search(q, k=self.top_k + 3, disease=disease, min_score=self.min_score)
        # Prefer sections that match the route, keep disease-specific chunks first.
        prio = SECTION_PRIORITY.get(route, ())

        def rank(h: Hit) -> tuple:
            sec = h.chunk.section.lower()
            p = next((i for i, s in enumerate(prio) if s in sec), len(prio))
            same = 0 if (disease and h.chunk.disease == disease) else 1
            return (same, p, -h.score)

        if hits:  # drop weak hits (< 50% of the best score) so unrelated sections are not cited
            best = max(h.score for h in hits)
            hits = [h for h in hits if h.score >= 0.5 * best]
        return {
            "context": [{"id": h.chunk.id, "score": h.score} for h in sorted(hits, key=rank)[: self.top_k]]
        }

    def _chunks(self, state: AdvisoryState) -> list[Chunk]:
        return [self.chunk_by_id[c["id"]] for c in state.get("context", [])]

    def _retrieval_edge(self, state: AdvisoryState) -> str:
        return "answer" if state.get("context") else "no_document"

    def _no_document(self, state: AdvisoryState) -> dict[str, Any]:
        text = self.prompts["no_document"].strip()
        return {"answer": text, "messages": [{"role": "assistant", "content": text}]}

    def _vision_summary(self, state: AdvisoryState) -> str | None:
        vr = state.get("vision_result")
        if not vr or not state.get("new_image") or vr.get("is_ood"):
            return None
        leaves = vr.get("leaves") or []
        if len(leaves) >= 2:
            return self._leaves_summary(vr, leaves)
        if vr["label"] == "unknown":
            return f"Ảnh chưa đủ rõ để kết luận (khả năng cao nhất: {LABEL_VI[vr['top_k'][0]['label']]})."
        text = f"Kết quả ảnh: **{LABEL_VI[vr['label']]}** (độ tin cậy {vr['confidence']:.0%})."
        also = [LABEL_VI[d] for d in vr.get("also_present") or [] if d in LABEL_VI]
        if also:
            text += f" Lá cũng có dấu hiệu **{', '.join(also)}**; hỏi thêm để mình hướng dẫn xử lý."
        return text

    @staticmethod
    def _leaves_summary(vr: dict[str, Any], leaves: list[dict[str, Any]]) -> str:
        """Leaves grouped by result (numbers as drawn on the photo), then the disease the advice is about."""
        groups: dict[str, list[str]] = {}
        unsure: list[str] = []
        for i, leaf in enumerate(leaves, start=1):
            labels = [leaf["label"], *(leaf.get("also_present") or [])]
            for lbl in labels:
                groups.setdefault(lbl, []).append(str(i))
            if leaf["is_ood"] and leaf["label"] != "unknown":
                unsure.append(str(i))
        order = [*LABEL_VI, "unknown"]
        parts = [
            f"**{LABEL_VI.get(lbl, 'Chưa rõ')}**: lá {', '.join(nums)}"
            for lbl, nums in sorted(
                groups.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 9
            )
        ]
        lines = [f"Ảnh có **{len(leaves)} lá**. " + " · ".join(parts) + "."]
        if unsure:
            lines.append(f"Kết quả chưa chắc chắn (lá khác ảnh model đã học): lá {', '.join(unsure)}.")
        diseases = sorted({lf["label"] for lf in leaves} - {"healthy", "unknown"}, key=list(LABEL_VI).index)
        if len(diseases) >= 2:
            others = ", ".join(LABEL_VI[d] for d in diseases if d != vr["label"])
            lines.append(
                f"Tư vấn dưới đây tập trung vào **{LABEL_VI[vr['label']]}**; "
                f"hỏi thêm để mình hướng dẫn xử lý {others}."
            )
        elif not diseases and vr["label"] == "healthy":
            lines.append("Không thấy lá nào có dấu hiệu bệnh rõ ràng.")
        lines.append(
            "*Lưu ý: chẩn đoán từng lá trên ảnh nhiều lá đang thử nghiệm và có thể sai; "
            "hãy chụp cận lá nghi bệnh để xác nhận.*"
        )
        return "\n".join(lines)

    def _extractive(self, state: AdvisoryState) -> str:
        lines = []
        summary = self._vision_summary(state)
        if summary:
            lines.append(summary)
        for n, chunk in enumerate(self._chunks(state), start=1):
            sents = sentences(chunk.text)[:3]
            lines.append(f"- **{chunk.section}:** " + " ".join(sents) + f" [{n}]")
        return "\n".join(lines)

    def _answer(self, state: AdvisoryState) -> dict[str, Any]:
        used_llm = False
        answer = None
        if self.llm is not None:
            ctx = "\n".join(
                f"[{n}] {c.display_title}: {c.text}" for n, c in enumerate(self._chunks(state), 1)
            )
            history = "\n".join(f"{m['role']}: {m['content']}" for m in state.get("messages", [])[-6:])
            prompt = self.prompts["answer"].format(
                vision_summary=self._vision_summary(state) or "không có",
                context=ctx,
                history=history or "không có",
                question=state.get("question") or "Tư vấn cho kết quả chẩn đoán ảnh",
            )
            try:
                answer = self.llm.generate(self.prompts["system"], prompt)
                used_llm = True
            except LLMError:
                answer = None
            leaves = (state.get("vision_result") or {}).get("leaves") or []
            summary = self._vision_summary(state)
            if answer is not None and summary and len(leaves) >= 2:
                # the per-leaf list is shown exactly as computed; a small LLM garbles long lists of numbers
                answer = summary + "\n\n" + answer
        if answer is None:
            answer = self._extractive(state)
        return {"answer": answer, "used_llm": used_llm}

    def _citation_check(self, state: AdvisoryState) -> dict[str, Any]:
        ctx = self._chunks(state)
        answer = state["answer"]
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(ctx)})
        if not used:  # LLM answer without valid citations -> fall back to the extractive answer
            answer = self._extractive(state)
            used = list(range(1, len(ctx) + 1))
        answer = re.sub(
            r"\[(\d+)\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= len(ctx) else "", answer
        )
        citations = [
            {
                "id": n,
                "title": ctx[n - 1].display_title,
                "source": ctx[n - 1].source,
                "url": ctx[n - 1].url,
                "page": None,
                "status": ctx[n - 1].status,
            }
            for n in used
        ]
        return {"answer": answer, "citations": citations}

    def _pesticide_check(self, state: AdvisoryState) -> dict[str, Any]:
        result = self.checker.check(state["answer"])
        answer = result.text
        if result.violations:
            answer += "\n\n" + self.prompts["pesticide_warning"].format(count=len(result.violations)).strip()
        return {
            "answer": answer,
            "violations": result.violations,
            "messages": [{"role": "assistant", "content": answer}],
        }

    # ------------------------------------------------------------------ graph
    def _build(self) -> StateGraph:
        g = StateGraph(AdvisoryState)
        for name in (
            "vision_gate",
            "retake",
            "clarify",
            "router",
            "out_of_scope",
            "retrieval",
            "no_document",
            "answer",
            "citation_check",
            "pesticide_check",
        ):
            g.add_node(name, getattr(self, f"_{name}"))
        g.add_edge(START, "vision_gate")
        g.add_conditional_edges("vision_gate", self._gate_edge, ["retake", "clarify", "router"])
        g.add_conditional_edges("router", self._route_edge, ["out_of_scope", "retrieval"])
        g.add_conditional_edges("retrieval", self._retrieval_edge, ["answer", "no_document"])
        g.add_edge("answer", "citation_check")
        g.add_edge("citation_check", "pesticide_check")
        for terminal in ("retake", "clarify", "out_of_scope", "no_document", "pesticide_check"):
            g.add_edge(terminal, END)
        return g

    # ------------------------------------------------------------------ public API
    def ask(
        self,
        question: str,
        session_id: str | None = None,
        vision_result: dict[str, Any] | None = None,
    ) -> AdvisoryResult:
        session_id = session_id or uuid.uuid4().hex
        trace_id = uuid.uuid4().hex
        update: dict[str, Any] = {
            "question": question,
            "new_image": vision_result is not None,
            "messages": [{"role": "user", "content": question or "(ảnh)"}],
        }
        if vision_result is not None:
            update["vision_result"] = vision_result
        out = self.graph.invoke(update, config={"configurable": {"thread_id": session_id}})
        route = out.get("route") or "general"
        needs_disclaimer = route == "treatment" or bool(self.checker.find(out["answer"]))
        return AdvisoryResult(
            session_id=session_id,
            trace_id=trace_id,
            route=route,
            answer=out["answer"],
            citations=out.get("citations", []),
            violations=out.get("violations", []),
            needs_clarification=bool(out.get("needs_clarification")),
            disclaimer=self.prompts["disclaimer"].strip() if needs_disclaimer else None,
            used_llm=bool(out.get("used_llm")),
        )
