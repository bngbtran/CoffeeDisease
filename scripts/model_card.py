"""Render docs/model-card.md from models/vision/model_meta.json (+ reports/vision/benchmark.json if present).

Usage: python scripts/model_card.py
"""

from __future__ import annotations

import json
from pathlib import Path

META = Path("models/vision/model_meta.json")
BENCH = Path("reports/vision/benchmark.json")
OUT = Path("docs/model-card.md")
SOURCE_NAME = {
    "jmuben": "JMuBEN (Kenya, ảnh hiện trường)",
    "jmuben2": "JMuBEN2 (Kenya, lá khoẻ)",
    "cld": "coffee-leaf-diseases (Brazil, nền trắng)",
    "bracol": "BRACOL (Brazil, nguyên lá nền trắng + crop vết bệnh)",
}


def pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.1f}%"


def main() -> int:
    meta = json.loads(META.read_text(encoding="utf-8"))
    bench = json.loads(BENCH.read_text(encoding="utf-8")) if BENCH.exists() else None
    labels = meta["labels"]
    test, val = meta["test"], meta["val"]

    lines = [
        "# Model card – CoffeeDoc Vision",
        "",
        "> Sinh tự động bởi `scripts/model_card.py` từ `models/vision/model_meta.json`"
        " và `reports/vision/benchmark.json`. Không sửa tay.",
        "",
        "## Tổng quan",
        "",
        "| | |",
        "|---|---|",
        f"| Phiên bản | `{meta['model_version']}` |",
        f"| Kiến trúc | {meta['arch']} (pretrained ImageNet, fine-tune toàn bộ), đầu vào {meta['image_size']}×"
        f"{meta['image_size']} |",
        f"| Lớp | {', '.join(labels)} (+ `unknown` khi không chắc chắn) |",
        f"| Epoch tốt nhất | {meta['best_epoch']} (early stopping theo val macro-F1) |",
        f"| Temperature | {meta['temperature']:.2f} |",
        f"| Ngưỡng | confidence < {meta['confidence_threshold']} hoặc energy > "
        f"{meta['ood_energy_threshold']:.3f} (p95 val) → `unknown` |",
        f"| MLflow run | `{meta['mlflow_run_id']}` (`mlflow.db`) |",
        "",
        "**Mục đích:** gợi ý bệnh trên ảnh một lá cà phê cho nông dân và cán bộ khuyến nông, kèm tư vấn từ"
        " knowledge base. **Không dùng** để thay thế chẩn đoán của chuyên gia, cho cây trồng khác,"
        " hay cho bệnh ngoài 5 lớp trên.",
        "",
        "## Dữ liệu",
        "",
        "Dataset gộp trong `dataset/` (xem [dataset/README.md](../dataset/README.md),"
        " [eda-summary](data/eda-summary.md)). Split được chia theo nhóm ảnh gần trùng nên không bị rò rỉ"
        " giữa train/val/test. Test set của coffee-leaf-diseases là test set gốc của nguồn.",
        "",
        "## Kết quả (test set, sau temperature scaling)",
        "",
        "| Split | n | Accuracy | Macro-F1 | ECE |",
        "|---|---|---|---|---|",
        f"| val | {sum(v['support'] for v in val['per_class'].values())} | {pct(val['accuracy'])} | "
        f"{val['macro_f1']:.3f} | {val['ece']:.3f} |",
        f"| test | {sum(v['support'] for v in test['per_class'].values())} | {pct(test['accuracy'])} | "
        f"{test['macro_f1']:.3f} | {test['ece']:.3f} (trước calibration "
        f"{test.get('ece_uncalibrated', float('nan')):.3f}) |",
        "",
        "### Theo lớp (test)",
        "",
        "| Lớp | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for lab in labels:
        r = test["per_class"][lab]
        lines.append(f"| {lab} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['support']} |")
    lines += ["", "### Ma trận nhầm lẫn (test; hàng = nhãn thật, cột = dự đoán)", ""]
    lines.append("| | " + " | ".join(labels) + " |")
    lines.append("|---" * (len(labels) + 1) + "|")
    for lab, row in zip(labels, test["confusion_matrix"], strict=True):
        lines.append(f"| **{lab}** | " + " | ".join(str(v) for v in row) + " |")
    lines += [
        "",
        "### Theo nguồn ảnh (slice analysis, test)",
        "",
        "| Nguồn | n | Accuracy | Macro-F1 |",
        "|---|---|---|---|",
    ]
    for src, r in test["by_source"].items():
        lines.append(
            f"| {SOURCE_NAME.get(src, src)} | {r['n']} | {pct(r['accuracy'])} | {r['macro_f1']:.3f} |"
        )
    lines += [
        "",
        "Macro-F1 theo nguồn chỉ tính trên các lớp có mặt trong nguồn đó. Ví dụ JMuBEN2 chỉ có lá khoẻ.",
    ]

    if bench:
        s = bench["serving_test"]
        lat = bench["latency"]
        lines += [
            "",
            "## Hành vi khi serve (ONNX Runtime CPU)",
            "",
            "| | |",
            "|---|---|",
            f"| Độ trễ predict, batch 1, không heatmap | p50 {lat['no_heatmap']['p50_ms']:.1f} ms · p95 "
            f"{lat['no_heatmap']['p95_ms']:.1f} ms |",
            f"| Độ trễ predict, có heatmap | p50 {lat['with_heatmap']['p50_ms']:.1f} ms · p95 "
            f"{lat['with_heatmap']['p95_ms']:.1f} ms |",
            f"| Tỉ lệ trả lời (không phải `unknown`) trên test | {pct(s['coverage'])} |",
            f"| Accuracy trên ảnh được trả lời | {pct(s['selective_accuracy'])} |",
            f"| Tỉ lệ ảnh test bị gắn OOD | {pct(s['ood_rate'])} |",
            f"| Ảnh tổng hợp không phải lá (nhiễu, màu phẳng, sọc...) bị từ chối | "
            f"{pct(bench['synthetic_ood_abstain_rate'])} |",
            "",
            "Tỉ lệ trả lời theo nguồn: "
            + ", ".join(f"{SOURCE_NAME.get(k, k)} {pct(v)}" for k, v in s["by_source_coverage"].items())
            + ".",
            "",
            "Chi tiết từng ảnh tổng hợp:",
            "",
            "| Ảnh | Nhãn | Confidence | OOD |",
            "|---|---|---|---|",
        ]
        for name, r in bench["synthetic_ood"].items():
            lines.append(f"| {name} | {r['label']} | {r['confidence']:.2f} | {r['is_ood']} |")

    lines += [
        "",
        "## Giới hạn và rủi ro",
        "",
        "- Ảnh train chủ yếu đến từ Kenya (JMuBEN) và Brazil (nền trắng). Chưa có ảnh vườn cà phê Việt Nam"
        " (Robusta, Tây Nguyên), nên độ chính xác ngoài thực địa có thể thấp hơn số liệu ở trên.",
        "- **Ảnh vườn chụp xa, nền nhiều lá vẫn ngoài phân bố dữ liệu.** Model v1 (chưa có BRACOL) học lối tắt"
        " *nguyên lá có đốm tròn nhỏ ⇒ Phoma* vì ảnh đốm mắt cua khi đó chỉ có ảnh JMuBEN siêu cận: recall đốm mắt cua"
        " trên lá nguyên BRACOL = 0%. Bản này thêm BRACOL nên recall đó lên 95% (21 ảnh test). Nhưng một ảnh vườn"
        " đốm mắt cua (mặt trên lá, nhiều lá, nền đất) vẫn bị đoán sai và bị lớp OOD từ chối, vì cả 4 nguồn đều không có"
        " ảnh kiểu này. Cần bổ sung ảnh thực địa (ưu tiên vườn Việt Nam) rồi train lại.",
        "- **Ảnh nhiều lá** được tách bằng leaf detector zero-shot (OWLv2) rồi phân loại từng lá. Bộ phân loại"
        " chưa từng học lá cắt từ ảnh vườn: trên ảnh thử nghiệm 5 lá, 4 lá bị đánh dấu OOD và 1 lá trông khoẻ bị"
        " đoán Phoma 99%. Kết quả từng lá vì vậy chỉ để tham khảo cho tới khi có dữ liệu thực địa gán nhãn theo lá.",
        "- Một lá có thể mắc nhiều bệnh, nhưng model chỉ trả một nhãn chính (`labels_all` trong metadata"
        " chưa được dùng).",
        "- Phát hiện OOD bằng energy score chỉ là heuristic. Ảnh lá cây khác có thể vẫn bị gắn một bệnh"
        " với độ tin cậy cao.",
        "- Heatmap là CAM (lớp cuối) nên chỉ cho biết vùng ảnh ảnh hưởng tới dự đoán. Nó không phải"
        " bằng chứng bệnh lý.",
        "- Tư vấn đi kèm dựa trên knowledge base **chưa được kiểm chứng**, xem [mvp.md §4](mvp.md#4-giới-hạn-cần-biết).",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
