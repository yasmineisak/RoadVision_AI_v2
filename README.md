# RoadVision AI v2

Clean, reproducible, multi-country road damage detection (`D00`, `D10`, `D20`, `D40`), zero-shot cross-country generalization benchmarking, and **ByteTrack** dashcam video inspection.

Built to replace `v1` with **zero pseudo-label corruption**, **zero silent multi-model fusion**, **zero fake metrics**, and a **single source of truth (`results/metrics.json`)**.

## Verified Results (Tesla T4, Locked Multi-Country Test Set)

> Full auto-generated tables and figures: [RESULTS.md](RESULTS.md)

| Experiment | mAP@50 | mAP@50:95 | D40 op-Recall | Healthy FP/img | Zero-shot Czech | OOD Kaggle D40 | Latency b=1 | Protocol Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp02_yolo11m_multicountry`** *(winner)* | **0.5263** | **0.2651** | **0.4743** | **0.104** | **0.1752** | **0.3746** | 25.21 ms | **0.3600** |
| `exp03_rtdetr_l_multicountry` | 0.4608 | 0.2137 | 0.4074 | 0.109 | 0.1488 | 0.2971 | 42.97 ms | 0.2952 |
| `exp01_yolo11m_us_baseline` | 0.3034 | 0.1547 | 0.0418 | 0.137 | 0.1082 | 0.0014 | 25.14 ms | 0.1631 |

## Key Upgrades Over v1

- **Multi-country RDD2022** (`United_States`, `India`, `Japan`) with **healthy negative road images** preserved (measuring true false-alarm rate `FP/image`).
- **Strict zero-shot generalization**: `Czech` is 100% held out from train and validation.
- **Leakage-free splitting**: real XML image dimensions, SHA-256 + 64-bit `dHash` Union-Find grouping so near-duplicates never cross `train/val/test`.
- **Isolated OOD stress test**: Kaggle Pothole Detection (`andrewmvd/pothole-detection`) is evaluated strictly separately—never mixed into training or validation.
- **Fair single-GPU evaluation**: `scripts/evaluate.py` runs all models on the exact same GPU, calibrates per-class F1 thresholds on the **full `val` split**, reports **operational confusion matrices** (never `conf=0.001`!), and computes `batch=1` median/p95 latency + VRAM.
- **Honest error analysis**: `scripts/error_analysis.py` programmatically extracts real worst FN, FP, and class confusions as GT-vs-Pred cards.
- **Dashcam Video Mode**: `ByteTrack` deduplication logs each road defect **once** with best-frame crop thumbnails, lane zone, and optional (explicitly flagged if simulated) GPS map overlay.

## Project Structure

```text
RoadVision_AI_v2/
├── configs/
│   ├── data.yaml                          # Data contract & splits
│   └── experiments.yaml                   # Controlled 4-run experiment matrix
├── src/roadvision/
│   ├── taxonomy.py                        # Single source of truth for D00/D10/D20/D40
│   ├── contracts.py                       # Frozen dataclasses & exceptions
│   ├── io_utils.py                        # Unicode-safe I/O, union-mask area, visualization
│   ├── data_prep.py                       # VOC parser, SHA-256/dHash dedup, group-stratified split
│   ├── metrics.py                         # IoU, threshold calibration, real confusion matrix, FP stats
│   ├── detector.py                        # Single-model detector (strict class validation)
│   └── video.py                           # ByteTrack video inspection & track deduplication
├── scripts/
│   ├── prepare_rdd2022.py                 # Multi-country RDD2022 builder + manifests + YAMLs
│   ├── prepare_ood_potholes.py            # Isolated OOD Kaggle pothole stress test builder
│   ├── evaluate.py                        # Canonical single-GPU evaluator -> results/metrics.json
│   ├── error_analysis.py                  # Automated real GT-vs-Pred error gallery
│   ├── export_onnx.py                     # ONNX export + CPU latency comparison
│   └── predict.py                         # CLI for image, folder, or video inspection
├── notebooks/
│   └── RoadVision_v2_Colab_Pro.ipynb      # End-to-end Colab Pro training + evaluation runner
├── app/
│   ├── server.py                          # Minimal FastAPI backend
│   └── static/                            # Clean HTML/CSS/JS Photo + Video UI
└── tests/                                 # Real pytest unit tests
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,export]"
pytest
```

### Run on Colab Pro
1. Push this repo to GitHub (or zip it to `MyDrive/RoadVision_AI_v2/RoadVision_AI_v2.zip`).
2. Open `notebooks/RoadVision_v2_Colab_Pro.ipynb` in Colab Pro (L4 or A100).
3. Run all cells — outputs one `RoadVision_v2_Deliverables.zip` containing trained `weights/`, `results/metrics.json`, `results/dataset_manifest.json`, and `results/error_analysis/`.
4. Unzip into your local `RoadVision_AI_v2/` folder.

### Launch Local Web App & CLI

```bash
python app/server.py
# Open http://127.0.0.1:8000

# Single image or folder
python scripts/predict.py -i path/to/road.jpg -w weights/exp02_yolo11m_multicountry.pt --save-json

# Dashcam video with ByteTrack deduplication
python scripts/predict.py -i path/to/dashcam.mp4 -w weights/exp02_yolo11m_multicountry.pt --stride 2 --min-frames 2

# Auto-generate RESULTS.md + publication figures from results/metrics.json
python scripts/generate_report.py
```

### Continuous Integration
GitHub Actions (`.github/workflows/ci.yml`) runs `pytest` on every push to `main`.

