"""
Full quantitative evaluation of the multi-agent detection pipeline on DAWN val labels.

Usage:
  py run_evaluation.py
  py run_evaluation.py --max-images 50
  py run_evaluation.py --compare-baseline evaluation_results/metrics_baseline_wbf.json
  py run_evaluation.py --dataset-dir path/to/custom_test_set

Outputs (evaluation_results/):
  report_metrics.txt, report_metrics_nms.txt, metrics_nms.json, metrics_wbf.json,
  per_image_metrics.csv, dashboard.html, confusion_matrix.png, precision_recall_curves.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

import detection_config as cfg
from detection_core import Detection, load_verifier, load_weather_classifier, load_yolo_models, run_detection_pipeline
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import DetectionMetricsResult, evaluate_detections
from evaluation.report import (
    write_html_dashboard,
    write_metrics_json,
    write_per_image_csv,
    write_text_report,
)


def _dets_to_pred_list(detections: list[Detection]) -> list[tuple[tuple[float, float, float, float], float, str]]:
    return [(d.xyxy(), d.score, d.class_name) for d in detections]


def _gt_to_list(boxes) -> list[tuple[tuple[float, float, float, float], str]]:
    return [(b.xyxy(), b.class_name) for b in boxes]


def _load_baseline(path: Path) -> DetectionMetricsResult | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    c_names = data.get("class_names", cfg.EVAL_CLASS_NAMES)
    return DetectionMetricsResult(
        class_names=c_names,
        tp=data["tp"],
        fp=data["fp"],
        fn=data["fn"],
        precision=data["precision"],
        recall=data["recall"],
        f1=data["f1"],
        mean_iou=data.get("mean_iou", 0.0),
        map50=data["map50"],
        map50_95=data["map50_95"],
        per_class=data.get("per_class", {}),
        confusion=np.array(data["confusion"], dtype=np.int64) if "confusion" in data and data["confusion"] else np.zeros((len(c_names) + 1, len(c_names) + 1), dtype=np.int64),
        pr_curves={},
        inference_ms_mean=data.get("inference_ms_mean", 0.0),
        fps=data.get("fps", 0.0),
        images_evaluated=data.get("images_evaluated", 0),
        images_with_gt=data.get("images_with_gt", 0),
        condition_breakdown=data.get("condition_breakdown", {}),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate multi-agent detection with ground-truth metrics")
    parser.add_argument("--output-dir", default="evaluation_results", help="Directory for reports and charts")
    parser.add_argument("--dataset-dir", default=cfg.DAWN_DIR, help="Dataset directory to evaluate (default: datasets/dawn)")
    parser.add_argument("--max-images", type=int, default=0, help="Limit images (0 = all val images)")
    parser.add_argument("--no-verifier", action="store_true", help="Disable COCO verifier label refinement")
    parser.add_argument(
        "--compare-baseline",
        type=str,
        default="",
        help="JSON metrics file from a previous run (for before/after comparison)",
    )
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Save current WBF metrics as metrics_baseline_wbf.json for future comparisons",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    yolo_models = load_yolo_models()
    if not yolo_models:
        print("[ERROR] No YOLO weights found under models/. Train or copy weights first.")
        return 1

    try:
        weather_model, device = load_weather_classifier()
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        return 1

    verifier = None if args.no_verifier else load_verifier()
    if verifier:
        print("[INFO] Verifier model loaded for subclass refinement")
    else:
        print("[INFO] Verifier not active — running pure specialist multi-agent ensemble")

    images = collect_val_images(dawn_dir=args.dataset_dir)
    if args.max_images > 0:
        images = images[: args.max_images]
    if not images:
        print(f"[ERROR] No val images found under {args.dataset_dir}/*/images/val")
        return 1

    print(f"[INFO] Evaluating {len(images)} images on device {device}")

    pairs_nms = []
    pairs_wbf = []
    pairs_resp = []
    pairs_models: dict[str, list] = {name: [] for name in yolo_models}
    infer_times: list[float] = []
    csv_rows: list[dict] = []

    for idx, (cond, img_path) in enumerate(images):
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        lbl = label_path_for_image(img_path)
        gt = load_ground_truth(lbl, w, h)

        out = run_detection_pipeline(
            image,
            yolo_models,
            weather_model,
            device,
            verifier=verifier,
            refine_classes=verifier is not None,
        )
        total_time = out.inference_ms + out.aggregation_nms_ms + out.aggregation_wbf_ms
        infer_times.append(total_time)

        gt_list = _gt_to_list(gt)
        preds_nms = _dets_to_pred_list(out.nms)
        preds_wbf = _dets_to_pred_list(out.wbf)
        pairs_nms.append((preds_nms, gt_list, cond))
        pairs_wbf.append((preds_wbf, gt_list, cond))

        resp_model_name = cond.lower()
        resp_preds = _dets_to_pred_list(out.per_model.get(resp_model_name, []))
        pairs_resp.append((resp_preds, gt_list, cond))

        for name in yolo_models:
            m_preds = _dets_to_pred_list(out.per_model.get(name, []))
            pairs_models[name].append((m_preds, gt_list, cond))

        row = {
            "image": img_path.name,
            "condition": cond,
            "pred_weather": out.weather,
            "gt_objects": len(gt_list),
        }
        for name in yolo_models:
            row[f"{name}_detections"] = len(out.per_model.get(name, []))
        row["nms_detections"] = len(preds_nms)
        row["wbf_detections"] = len(preds_wbf)
        row["inference_ms"] = round(total_time, 2)
        csv_rows.append(row)

        if (idx + 1) % 25 == 0 or idx == len(images) - 1:
            print(f"  [{idx + 1}/{len(images)}] {img_path.name} (Weather: {out.weather})")

    # Evaluate Respective Weather Specialist (Single-Agent Baseline)
    print("[INFO] Computing evaluation metrics for Respective Weather Specialist (Single-Agent Baseline)...")
    resp_result = evaluate_detections(pairs_resp, inference_ms_per_image=infer_times)
    write_text_report(resp_result, "respective_specialist_baseline", out_dir / "report_metrics_respective_baseline.txt")
    write_metrics_json(resp_result, "respective_specialist_baseline", out_dir / "metrics_respective_baseline.json")

    # Evaluate all 4 specialist models individually across all images
    model_results: dict[str, DetectionMetricsResult] = {}
    for name in yolo_models:
        print(f"[INFO] Computing evaluation metrics for {name.upper()} specialist model...")
        m_res = evaluate_detections(pairs_models[name], inference_ms_per_image=infer_times)
        model_results[name] = m_res
        write_text_report(m_res, f"{name}_specialist", out_dir / f"report_metrics_{name}.txt")
        write_metrics_json(m_res, f"{name}_specialist", out_dir / f"metrics_{name}.json")

    print("[INFO] Computing evaluation metrics for NMS ensemble...")
    nms_result = evaluate_detections(pairs_nms, inference_ms_per_image=infer_times)
    print("[INFO] Computing evaluation metrics for WBF ensemble...")
    wbf_result = evaluate_detections(pairs_wbf, inference_ms_per_image=infer_times)

    baseline = _load_baseline(Path(args.compare_baseline)) if args.compare_baseline else resp_result

    write_text_report(wbf_result, "wbf", out_dir / "report_metrics.txt", baseline=baseline)
    write_text_report(nms_result, "nms", out_dir / "report_metrics_nms.txt")
    write_metrics_json(nms_result, "nms", out_dir / "metrics_nms.json")
    write_metrics_json(wbf_result, "wbf", out_dir / "metrics_wbf.json")
    write_per_image_csv(csv_rows, out_dir / "per_image_metrics.csv")
    html_path = write_html_dashboard(
        nms_result,
        wbf_result,
        out_dir,
        baseline_wbf=baseline,
        model_results=model_results,
    )

    if args.save_baseline:
        write_metrics_json(resp_result, "respective_specialist_baseline", out_dir / "metrics_baseline_wbf.json")
        print("[INFO] Respective Specialist Baseline saved -> metrics_baseline_wbf.json")

    print()
    print("=" * 88)
    print("  EVALUATION COMPLETE — QUANTITATIVE COMPARISON ACROSS BASELINE & ENSEMBLES")
    print("=" * 88)
    print(f"  {'Architecture / Method':<28} {'mAP@0.5':>8} {'mAP50-95':>9} {'Prec':>7} {'Recall':>7} {'F1':>7} {'TP':>6} {'FP':>6} {'FN':>6}")
    print("  " + "-" * 86)
    print(
        f"  {'★ Respective Baseline (Single)':<28} "
        f"{resp_result.map50:8.4f} {resp_result.map50_95:9.4f} {resp_result.precision:7.4f} {resp_result.recall:7.4f} {resp_result.f1:7.4f} "
        f"{resp_result.tp:6,d} {resp_result.fp:6,d} {resp_result.fn:6,d}"
    )
    for name, m_res in model_results.items():
        print(
            f"  {name.capitalize() + ' Specialist (Solo)':<28} "
            f"{m_res.map50:8.4f} {m_res.map50_95:9.4f} {m_res.precision:7.4f} {m_res.recall:7.4f} {m_res.f1:7.4f} "
            f"{m_res.tp:6,d} {m_res.fp:6,d} {m_res.fn:6,d}"
        )
    print("  " + "-" * 86)
    print(
        f"  {'NMS Ensemble':<28} "
        f"{nms_result.map50:8.4f} {nms_result.map50_95:9.4f} {nms_result.precision:7.4f} {nms_result.recall:7.4f} {nms_result.f1:7.4f} "
        f"{nms_result.tp:6,d} {nms_result.fp:6,d} {nms_result.fn:6,d}"
    )
    print(
        f"  {'★ Multi-Agent WBF (Proposed)':<28} "
        f"{wbf_result.map50:8.4f} {wbf_result.map50_95:9.4f} {wbf_result.precision:7.4f} {wbf_result.recall:7.4f} {wbf_result.f1:7.4f} "
        f"{wbf_result.tp:6,d} {wbf_result.fp:6,d} {wbf_result.fn:6,d}"
    )
    print("=" * 88)
    print(f"  Speed / Latency : {wbf_result.inference_ms_mean:.1f} ms | {wbf_result.fps:.1f} FPS")
    print(f"  Dashboard       : {html_path}")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
