# Multi-Agent Object Detection — Weather-Adaptive Bounding Box Aggregation

This repository contains the detection aggregation pipeline from a multi-agent object detection system for autonomous driving in adverse weather. 
## Overview
cd Multi-Agent-object-detection-in-adverse-weather-conditions-main


Rather than relying on a single object detection model to handle all weather conditions, this system employs a multi-agent architecture with four specialized YOLOv8 models trained for distinct adverse weather domains: **fog**, **rain**, **snow**, and **sand**. 

A ResNet18 weather classifier assesses the environment and adaptively weights specialist predictions. A dual aggregation pipeline (**Weighted Box Fusion (WBF)** and **Non-Maximum Suppression (NMS)**) merges overlapping detections while suppressing false positives from road markings, shadows, and reflections.

## System Architecture

1. **Weather Classification** — ResNet-18 predicts the dominant weather condition (`fog`, `rain`, `snow`, `sand`) and outputs softmax probabilities with 96.6% accuracy on DAWN.
2. **Parallel Specialist Inference** — All 4 YOLOv8 weather-specialist models execute concurrently via a thread pool, each producing candidate bounding boxes.
3. **Adaptive Confidence Weighting** — The identified weather specialist receives a confidence boost, while other models remain active to avoid missing genuine objects.
4. **Geometric & Consensus Gating** — Aspect ratio bounds (0.15–5.50) filter longitudinal lane markings and pavement cracks. Consensus gating preserves genuine multi-model and specialist detections while discarding isolated background noise.
5. **Dual Aggregation** — Both Non-Maximum Suppression (NMS) and Weighted Box Fusion (WBF) are computed side-by-side for direct comparison.

## Running Inference

Run interactive or default image detection:

```bash
pip install -r requirements.txt
py bounding_box_aggregation.py
```

This generates:
- Individual specialist detections (`fog_model_detections.jpg`, `rain_model_detections.jpg`, etc.)
- Combined NMS aggregation (`nms_result.jpg`)
- Combined WBF aggregation (`wbf_result.jpg`)

## Comprehensive Evaluation Suite

Run rigorous quantitative evaluation on ground-truth annotations:

```bash
# Evaluate on the DAWN validation split
py run_evaluation.py

# Evaluate on a custom test dataset directory
py run_evaluation.py --dataset-dir path/to/dataset

# Compare against saved baseline
py run_evaluation.py --compare-baseline evaluation_results/metrics_baseline_wbf.json
```

Evaluation outputs saved to `evaluation_results/`:
- `dashboard.html` — Interactive visual dashboard with KPI metrics, per-class charts, and diagnostic breakdown.
- `report_metrics.txt` — Detailed ASCII benchmark report with precision, recall, F1, and mAP.
- `metrics_wbf.json` & `metrics_nms.json` — Machine-readable evaluation results.
- `confusion_matrix.png` — Multi-class confusion matrix with background class handling.
- `precision_recall_curves.png` — Per-class Precision-Recall curves.
- `per_image_metrics.csv` — Granular per-image performance logs.
