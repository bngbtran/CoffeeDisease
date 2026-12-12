"""Render docs/model-card.md from models/vision/model_meta.json (+ reports/vision/benchmark.json if present).

Usage: python scripts/model_card.py
"""

from __future__ import annotations

import json
from pathlib import Path

META = Path("models/vision/model_meta.json")
BENCH = Path("reports/vision/benchmark.json")
FIELD = Path("reports/vision/field_test.json")
OUT = Path("docs/model-card.md")
SOURCE_NAME = {
    "jmuben": "JMuBEN (Kenya, ảnh hiện trường)",
    "jmuben2": "JMuBEN2 (Kenya, lá khoẻ + sâu vẽ bùa)",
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
        " giữa train/val/test. Nhóm gần trùng được gom lại bằng ORB + RANSAC (08/12/2026) để bắt các bản sao bị dịch,"
        " zoom hoặc đổi màu. Kiểm tra độc lập: 0/3.426 ảnh val/test trùng cảnh với ảnh train. Test set của"
        " coffee-leaf-diseases là test set gốc của nguồn.",
        "",
        "## Kết quả (sau temperature scaling)",
        "",
        "| Split | n | Accuracy | Macro-F1 | Loss (CE) | ECE |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in (("train (eval transform)", meta.get("train")), ("val", val), ("test", test)):
        if r is None:  # models trained before the train-eval report existed
            continue
        n = sum(v["support"] for v in r["per_class"].values())
        loss = f"{r['loss']:.3f}" if "loss" in r else "–"
        ece = f"{r['ece']:.3f}"
        if "ece_uncalibrated" in r:
            ece += f" (trước calibration {r['ece_uncalibrated']:.3f})"
        lines.append(f"| {name} | {n} | {pct(r['accuracy'])} | {r['macro_f1']:.3f} | {loss} | {ece} |")
    lines += [
        "",
        "Loss là cross-entropy thường (không label smoothing, không trọng số lớp), tính trên ảnh không augment.",
    ]
    if "train" in meta:
        gap = 100 * (meta["train"]["accuracy"] - test["accuracy"])
        lines.append(
            f"Accuracy trên train cao hơn test {gap:.1f} điểm %. Model khớp train tốt hơn ảnh mới (bình thường"
            " khi fine-tune), nhưng không học thuộc: train chưa đạt 100%, và model được chọn theo val macro-F1"
            " (early stopping)."
        )
    lines += [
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
        "Macro-F1 theo nguồn chỉ tính trên các lớp có mặt trong nguồn đó. Ví dụ JMuBEN chỉ có 3 bệnh, JMuBEN2 chỉ có lá khoẻ và sâu vẽ bùa.",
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

    field = json.loads(FIELD.read_text(encoding="utf-8")) if FIELD.exists() else None
    if field and field["model_version"] == meta["model_version"]:
        lines += [
            "",
            "## Ảnh thực địa ([datasets/field_test](../datasets/field_test/README.md))",
            "",
            f"{field['n']} ảnh chụp ngoài vườn, không thuộc nguồn nào trong train. **Nhãn chưa được chuyên gia xác"
            f" nhận** ({field['labels_confirmed']}/{field['n']} đã xác nhận) và bộ ảnh rất nhỏ, nên chỉ dùng để thấy"
            " lỗi lớn. Leaf segmenter: "
            + (
                "có (từng lá được cắt khỏi nền rồi mới phân loại)"
                if field["detector"]
                else "không (cả ảnh được coi là một lá)"
            )
            + ".",
            "",
            f"Chấm {field['n_scored']} ảnh có nhãn rõ: **đúng {field['correct']}**, từ chối (`unknown`)"
            f" {field['abstain']}, **sai {field['wrong']}** (tự tin đưa ra một bệnh sai).",
            "",
            "| Ảnh | Nhãn (tạm) | Model | Confidence | Kết quả |",
            "|---|---|---|---|---|",
        ]
        verdict = {"correct": "đúng", "abstain": "từ chối", "wrong": "**sai**", None: "không chấm"}
        for i in field["images"]:
            lines.append(
                f"| {i['file']} | {i['expected']} | {i['predicted']} | {i['confidence']:.2f} |"
                f" {verdict[i['outcome']]} |"
            )

    lines += [
        "",
        "## Giới hạn và rủi ro",
        "",
        "- Ảnh train chủ yếu đến từ Kenya (JMuBEN) và Brazil (nền trắng). Chưa có ảnh vườn cà phê Việt Nam"
        " (Robusta, Tây Nguyên), nên độ chính xác ngoài thực địa có thể thấp hơn số liệu ở trên.",
        "- **Ảnh chụp ngoài vườn vẫn là điểm yếu lớn nhất.** Trong dữ liệu train, ảnh kiểu vườn duy nhất là ảnh"
        " Phoma của JMuBEN, còn lá khoẻ đều nằm trên giấy trắng. Vì vậy model trước đây coi *nền vườn ⇒ Phoma*:"
        " trên 11 ảnh thực địa nó đoán sai 6/8 ảnh, phần lớn là Phoma với confidence > 0,9. Bản này train thêm với"
        " bước thay nền (`train.background_swap`, [src/vision/background.py](../src/vision/background.py)): lá"
        " trên giấy được đưa vào cảnh vườn tổng hợp (sai 3/8, đúng 3/8). Bản hiện tại train thêm với lá cắt khỏi nền"
        " (`train.leaf_mask`, nền phẳng giống lúc leaf segmenter cắt lá khi serve). Qua segmenter: đúng 5/8, sai 1/8;"
        " không có segmenter (cả ảnh): đúng 3/8, sai 2/8. Đổi lại, accuracy trên ảnh cận cảnh JMuBEN giảm từ 0,98"
        " xuống 0,92 so với bản trước (f303eeaf). Vẫn còn sai:"
        " lá khoẻ chụp mặt trên, bóng nước và đốm mắt cua trên cây con bị đoán Phoma. Dữ liệu train gần như không"
        " có mặt trên lá chụp ngoài trời, ngoài ảnh JMuBEN. Cần ảnh thực địa có nhãn (ưu tiên vườn Việt Nam).",
        "- **Precision của đốm mắt cua (cercospora) thấp.** Model hay gán nhầm sang lớp này, có thể vì đây là lớp"
        " ít ảnh nhất nên được tăng trọng số khi train. Ảnh bị gán nhầm chủ yếu là lá BRACOL có nhãn chính gỉ sắt"
        " hoặc sâu vẽ bùa. Lá BRACOL thường mắc nhiều bệnh nhưng chỉ có một nhãn chính. Kết quả đốm mắt cua cần"
        " được người xem lại ảnh xác nhận. Recall đốm mắt cua trên lá nguyên BRACOL: 16/18 ảnh test.",
        "- **Số liệu JMuBEN2 chỉ đo trên vài cảnh.** 1.701 ảnh JMuBEN2 thực ra chỉ là 44 cảnh, đã được augment"
        " sẵn. Test có 5 cảnh, val có 8 cảnh. Hầu hết lỗi trên nguồn này đến từ một cảnh, nên accuracy theo nguồn"
        " JMuBEN2 dao động mạnh và không đại diện cho ảnh mới.",
        "- **Ảnh nhiều lá**: lá được tìm bằng leaf segmenter YOLO11n-seg (train trên ảnh vườn BRACOT, CC BY 4.0;"
        " weights tạo bằng Ultralytics, AGPL-3.0), các lá nó bỏ sót được SAM 2.1 tiny (Apache-2.0) tách thêm"
        " (`src/vision/sam_leaves.py`, ~10–20 s/ảnh trên CPU). Mỗi lá được cắt khỏi nền rồi phân loại riêng và"
        " luôn nhận nhãn khả năng cao nhất; khoảng 2/3 số lá tìm được khác ảnh train (OOD) hoặc dưới ngưỡng tin"
        " cậy, các lá này được đánh dấu *chưa chắc*. Kết quả từng lá chỉ để tham khảo cho tới khi có dữ liệu thực"
        " địa gán nhãn theo lá.",
        "- Một lá có thể mắc nhiều bệnh, nhưng model này (head softmax) chỉ trả một nhãn chính. Đã thử head"
        " multi-label (`--multilabel`, học theo `labels_all`): tìm đủ cả hai bệnh trên 50% lá có hai bệnh, nhưng"
        " quá tự tin khi chạy không có segmenter (sai 4/8 ảnh thực địa) nên chưa dùng.",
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
