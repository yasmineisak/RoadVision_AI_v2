# RoadVision AI v2 — Verified Experimental Results

> Auto-generated directly from `results/metrics.json` by `scripts/generate_report.py`. Zero manual edits.

**Evaluation device(s):** Tesla T4
**Winner (a-priori Protocol Score):** `exp02_yolo11m_multicountry` (**0.3600**)

## 1. Main Benchmark (Locked Multi-Country Test Set)

| Experiment | Family | imgsz | mAP@50 | mAP@50:95 | D40 op-Recall | Healthy FP/img | Zero-shot mAP@50 | OOD Kaggle D40 AP@50 | Latency b=1 (ms) | Protocol Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp02_yolo11m_multicountry` | YOLO | 640 | 0.5263 | 0.2651 | 0.4743 | 0.104 | 0.1752 | 0.3746 | 25.21 (p95 26.01) | **0.3600** |
| `exp03_rtdetr_l_multicountry` | RTDETR | 640 | 0.4608 | 0.2137 | 0.4074 | 0.109 | 0.1488 | 0.2971 | 42.97 (p95 47.97) | **0.2952** |
| `exp01_yolo11m_us_baseline` | YOLO | 640 | 0.3034 | 0.1547 | 0.0418 | 0.137 | 0.1082 | 0.0014 | 25.14 (p95 25.59) | **0.1631** |

## 2. Per-Class AP@50 & Operational F1 (`exp02_yolo11m_multicountry`)

| Class | Val-Calibrated Threshold | Test AP@50 | Test AP@50:95 | Op Precision | Op Recall | Op F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **D00** | 0.275 | 0.5952 | 0.3483 | 0.6147 | 0.5544 | 0.5830 |
| **D10** | 0.225 | 0.4485 | 0.2114 | 0.4801 | 0.5139 | 0.4964 |
| **D20** | 0.200 | 0.5619 | 0.2848 | 0.6054 | 0.5338 | 0.5674 |
| **D40** | 0.200 | 0.4995 | 0.2157 | 0.5729 | 0.4743 | 0.5190 |

## 3. Dataset Integrity & Deduplication Summary

- **Training countries:** United_States, India, Japan
- **Zero-shot unseen country:** `Czech`
- **Dedup clusters:** `9658` unique groups (exact SHA-256 links: `1`, near dHash links: `841`)

| Split | Images | Negative (Healthy) | D00 | D10 | D20 | D40 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mc_train` | 7371 | 948 | 4903 | 2504 | 3148 | 3923 |
| `mc_val` | 1567 | 209 | 1116 | 542 | 676 | 805 |
| `mc_test` | 1562 | 211 | 1194 | 541 | 710 | 837 |
| `us_train` | 2460 | 0 | 3317 | 1696 | 388 | 90 |
| `us_val` | 521 | 0 | 756 | 363 | 104 | 23 |
| `us_test` | 519 | 0 | 813 | 349 | 118 | 22 |

## 4. Real Error Analysis Summary (Locked Test Set)

Extracted **15** verified GT-vs-Pred cases (`results/error_analysis/errors.csv`):

- `false_negative`: 5 case(s)
- `false_positive`: 5 case(s)
- `class_confusion`: 5 case(s)

## 5. Generated Figures

![pareto_map_vs_latency](results/figures/pareto_map_vs_latency.png)
![per_country_and_zeroshot](results/figures/per_country_and_zeroshot.png)
![healthy_road_fp](results/figures/healthy_road_fp.png)
![confusion_matrix_exp02_yolo11m_multicountry](results/figures/confusion_matrix_exp02_yolo11m_multicountry.png)
![learning_curves](results/figures/learning_curves.png)
![dataset_class_distribution](results/figures/dataset_class_distribution.png)
