"""
RoadVision AI v2 — Automated Defense Report & Figures Generator
===============================================================
Reads strictly from generated artifacts (ZERO hardcoded metrics!):
  - results/metrics.json
  - results/dataset_manifest.json (optional)
  - results/training_logs/*/results.csv (optional)
  - results/error_analysis/errors.csv (optional)

Outputs:
  - results/figures/pareto_map_vs_latency.png
  - results/figures/per_country_and_zeroshot.png
  - results/figures/healthy_road_fp.png
  - results/figures/confusion_matrix_<exp_id>.png
  - results/figures/learning_curves.png (if training logs exist)
  - results/figures/dataset_class_distribution.png (if manifest exists)
  - RESULTS.md
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


def plot_pareto(experiments: Dict[str, dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"yolo": "#2563eb", "rtdetr": "#dc2626"}
    for eid, e in experiments.items():
        lat = float(e["efficiency"]["median_ms"])
        map95 = float(e["test_multicountry"]["map50_95"])
        fam = e["model_family"]
        ax.scatter(lat, map95, s=180, color=colors.get(fam, "#4b5563"), edgecolors="white", linewidth=1.5, zorder=3)
        ax.annotate(eid, (lat, map95), textcoords="offset points", xytext=(8, 6), fontsize=8.5)
    ax.axvline(50.0, color="#6b7280", linestyle="--", linewidth=1.0, label="Latency budget (50 ms)")
    ax.set_xlabel("Batch=1 Median Latency (ms)")
    ax.set_ylabel("Locked Multi-Country Test mAP@50:95")
    ax.set_title("Accuracy vs. Latency Tradeoff (Same GPU)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_per_country(experiments: Dict[str, dict], out_path: Path) -> None:
    rows = []
    for eid, e in experiments.items():
        for co, m in e.get("per_country_test", {}).items():
            rows.append({"Experiment": eid, "Split": co.title(), "mAP@50": float(m["map50"])})
        for co, m in e.get("zero_shot_unseen", {}).items():
            rows.append({"Experiment": eid, "Split": f"{co.title()} (zero-shot)", "mAP@50": float(m["map50"])})
    if not rows:
        return
    df = pd.DataFrame(rows)
    splits = list(dict.fromkeys(df["Split"].tolist()))
    exps = list(dict.fromkeys(df["Experiment"].tolist()))
    x = np.arange(len(splits))
    w = 0.8 / max(1, len(exps))

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, eid in enumerate(exps):
        vals = [
            float(df[(df["Experiment"] == eid) & (df["Split"] == sp)]["mAP@50"].iloc[0])
            if not df[(df["Experiment"] == eid) & (df["Split"] == sp)].empty
            else 0.0
            for sp in splits
        ]
        bars = ax.bar(x + (i - (len(exps) - 1) / 2.0) * w, vals, width=w, label=eid)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0.0, min(1.05, float(df["mAP@50"].max()) + 0.14))
    ax.set_ylabel("mAP@50")
    ax.set_title("Per-Country & Zero-Shot Generalization (Locked Test)")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_healthy_fp(experiments: Dict[str, dict], out_path: Path) -> None:
    exps = []
    fp_per_img = []
    for eid, e in experiments.items():
        val = e.get("healthy_road_fp", {}).get("fp_per_image")
        if val is not None:
            exps.append(eid)
            fp_per_img.append(float(val))
    if not exps:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(exps, fp_per_img, color="#f59e0b", edgecolor="#92400e", linewidth=0.8)
    for b, v in zip(bars, fp_per_img):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("False Positives / Clean Image (lower is better)")
    ax.set_title("Healthy Road Specificity (Val-Calibrated Thresholds)")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_confusion_matrix(exp_id: str, cm_obj: Dict[str, Any], out_path: Path) -> None:
    labels = cm_obj["labels"]
    mat = np.array(cm_obj["matrix"], dtype=float)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(f"Operational Confusion Matrix — {exp_id}\n(val-calibrated F1 thresholds, NOT conf=0.001)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = int(mat[i, j])
            txt_color = "white" if norm[i, j] > 0.55 else "#111827"
            ax.text(j, i, str(val), ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row proportion")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_learning_curves(logs_dir: Path, out_path: Path) -> bool:
    if not logs_dir.is_dir():
        return False
    csv_files = sorted(logs_dir.glob("*/results.csv"))
    if not csv_files:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    plotted = False
    for csv_p in csv_files:
        df = pd.read_csv(csv_p)
        df.columns = [c.strip() for c in df.columns]
        if "metrics/mAP50(B)" not in df.columns or "metrics/mAP50-95(B)" not in df.columns:
            continue
        ep = df["epoch"] if "epoch" in df.columns else range(1, len(df) + 1)
        label = csv_p.parent.name
        axes[0].plot(ep, df["metrics/mAP50(B)"], label=label, linewidth=1.8)
        axes[1].plot(ep, df["metrics/mAP50-95(B)"], label=label, linewidth=1.8)
        plotted = True
    if not plotted:
        plt.close(fig)
        return False
    axes[0].set_title("Validation mAP@50")
    axes[1].set_title("Validation mAP@50:95")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return True


def plot_dataset_distribution(manifest: Dict[str, Any], out_path: Path) -> bool:
    splits = manifest.get("splits", {})
    mc_keys = [k for k in ("mc_train", "mc_val", "mc_test") if k in splits]
    if not mc_keys:
        return False
    classes = ("D00", "D10", "D20", "D40")
    x = np.arange(len(classes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, key in enumerate(mc_keys):
        vals = [int(splits[key]["boxes"].get(c, 0)) for c in classes]
        ax.bar(x + (i - 1) * w, vals, width=w, label=key.replace("mc_", "").upper())
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Bounding box count")
    ax.set_title("Multi-Country RDD2022 Class Distribution by Split")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return True


def build_results_markdown(
    metrics_store: Dict[str, Any],
    manifest: Dict[str, Any] | None,
    errors_df: pd.DataFrame | None,
    generated_figs: List[str],
) -> str:
    exps = metrics_store["experiments"]
    ranked = sorted(exps.values(), key=lambda e: e["protocol_score"], reverse=True)
    winner = ranked[0]
    gpu_labels = sorted({e["efficiency"]["device_label"] for e in ranked})

    lines = [
        "# RoadVision AI v2 — Verified Experimental Results",
        "",
        "> Auto-generated directly from `results/metrics.json` by `scripts/generate_report.py`. Zero manual edits.",
        "",
        f"**Evaluation device(s):** {', '.join(gpu_labels)}",
        f"**Winner (a-priori Protocol Score):** `{winner['exp_id']}` (**{winner['protocol_score']:.4f}**)",
        "",
        "## 1. Main Benchmark (Locked Multi-Country Test Set)",
        "",
        "| Experiment | Family | imgsz | mAP@50 | mAP@50:95 | D40 op-Recall | Healthy FP/img | Zero-shot mAP@50 | OOD Kaggle D40 AP@50 | Latency b=1 (ms) | Protocol Score |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in ranked:
        mc = e["test_multicountry"]
        eff = e["efficiency"]
        neg = e["healthy_road_fp"]
        zs = e.get("zero_shot_unseen", {})
        zs_val = next(iter(zs.values()))["map50"] if zs else None
        ood_val = (e.get("ood_kaggle_d40") or {}).get("ap50")
        fp_str = "N/A" if neg["fp_per_image"] is None else f"{neg['fp_per_image']:.3f}"
        zs_str = "N/A" if zs_val is None else f"{zs_val:.4f}"
        ood_str = "N/A" if ood_val is None else f"{ood_val:.4f}"
        lines.append(
            f"| `{e['exp_id']}` | {e['model_family'].upper()} | {e['imgsz']} "
            f"| {mc['map50']:.4f} | {mc['map50_95']:.4f} "
            f"| {e['operational_test_metrics']['D40']['recall']:.4f} "
            f"| {fp_str} | {zs_str} | {ood_str} "
            f"| {eff['median_ms']:.2f} (p95 {eff['p95_ms']:.2f}) "
            f"| **{e['protocol_score']:.4f}** |"
        )

    lines.extend([
        "",
        "## 2. Per-Class AP@50 & Operational F1 (`" + winner["exp_id"] + "`)",
        "",
        "| Class | Val-Calibrated Threshold | Test AP@50 | Test AP@50:95 | Op Precision | Op Recall | Op F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for code in ("D00", "D10", "D20", "D40"):
        pc = winner["test_multicountry"]["per_class"].get(code, {})
        op = winner["operational_test_metrics"].get(code, {})
        thr = winner["calibrated_thresholds"].get(code, 0.25)
        lines.append(
            f"| **{code}** | {thr:.3f} | {pc.get('ap50', 0.0):.4f} | {pc.get('ap50_95', 0.0):.4f} "
            f"| {op.get('precision', 0.0):.4f} | {op.get('recall', 0.0):.4f} | {op.get('f1', 0.0):.4f} |"
        )

    if manifest:
        dedup = manifest.get("dedup", {})
        lines.extend([
            "",
            "## 3. Dataset Integrity & Deduplication Summary",
            "",
            f"- **Training countries:** {', '.join(manifest.get('train_countries', []))}",
            f"- **Zero-shot unseen country:** `{manifest.get('zero_shot_country')}`",
            f"- **Dedup clusters:** `{dedup.get('num_groups')}` unique groups "
            f"(exact SHA-256 links: `{dedup.get('exact_dupe_links')}`, near dHash links: `{dedup.get('near_dupe_links')}`)",
            "",
            "| Split | Images | Negative (Healthy) | D00 | D10 | D20 | D40 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for sp_key, sp_val in manifest.get("splits", {}).items():
            b = sp_val["boxes"]
            lines.append(
                f"| `{sp_key}` | {sp_val['images']} | {sp_val['negative_images']} "
                f"| {b['D00']} | {b['D10']} | {b['D20']} | {b['D40']} |"
            )

    if errors_df is not None and not errors_df.empty:
        lines.extend([
            "",
            "## 4. Real Error Analysis Summary (Locked Test Set)",
            "",
            f"Extracted **{len(errors_df)}** verified GT-vs-Pred cases (`results/error_analysis/errors.csv`):",
            "",
        ])
        for etype, cnt in errors_df["error_type"].value_counts().items():
            lines.append(f"- `{etype}`: {cnt} case(s)")

    if generated_figs:
        lines.extend(["", "## 5. Generated Figures", ""])
        for rel in generated_figs:
            lines.append(f"![{Path(rel).stem}]({rel})")

    lines.append("")
    return "\n".join(lines)


def generate_report(
    metrics_json: Path,
    manifest_json: Path | None = None,
    logs_dir: Path | None = None,
    errors_csv: Path | None = None,
    figures_dir: Path | None = None,
    out_md: Path | None = None,
) -> Path:
    store = json.loads(metrics_json.read_text(encoding="utf-8"))
    exps = store["experiments"]
    if not exps:
        raise ValueError(f"No experiments found inside {metrics_json}")

    figs_dir = figures_dir or (metrics_json.parent / "figures")
    md_path = out_md or (metrics_json.parent.parent / "RESULTS.md")
    generated: List[str] = []

    p1 = figs_dir / "pareto_map_vs_latency.png"
    plot_pareto(exps, p1)
    generated.append(f"results/figures/{p1.name}")

    p2 = figs_dir / "per_country_and_zeroshot.png"
    plot_per_country(exps, p2)
    if p2.exists():
        generated.append(f"results/figures/{p2.name}")

    p3 = figs_dir / "healthy_road_fp.png"
    plot_healthy_fp(exps, p3)
    if p3.exists():
        generated.append(f"results/figures/{p3.name}")

    winner_id = max(exps.keys(), key=lambda k: exps[k]["protocol_score"])
    p4 = figs_dir / f"confusion_matrix_{winner_id}.png"
    plot_confusion_matrix(winner_id, exps[winner_id]["operational_confusion_matrix"], p4)
    generated.append(f"results/figures/{p4.name}")

    if logs_dir is not None:
        p5 = figs_dir / "learning_curves.png"
        if plot_learning_curves(logs_dir, p5):
            generated.append(f"results/figures/{p5.name}")

    manifest = json.loads(manifest_json.read_text(encoding="utf-8")) if manifest_json and manifest_json.exists() else None
    if manifest is not None:
        p6 = figs_dir / "dataset_class_distribution.png"
        if plot_dataset_distribution(manifest, p6):
            generated.append(f"results/figures/{p6.name}")

    errors_df = pd.read_csv(errors_csv) if errors_csv and errors_csv.exists() else None
    md_text = build_results_markdown(store, manifest, errors_df, generated)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RESULTS.md and figures from metrics.json.")
    parser.add_argument("--metrics-json", type=Path, default=ROOT / "results" / "metrics.json")
    parser.add_argument("--manifest-json", type=Path, default=ROOT / "results" / "dataset_manifest.json")
    parser.add_argument("--logs-dir", type=Path, default=ROOT / "results" / "training_logs")
    parser.add_argument("--errors-csv", type=Path, default=ROOT / "results" / "error_analysis" / "errors.csv")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "results" / "figures")
    parser.add_argument("--out-md", type=Path, default=ROOT / "RESULTS.md")
    args = parser.parse_args()

    out = generate_report(
        metrics_json=args.metrics_json,
        manifest_json=args.manifest_json,
        logs_dir=args.logs_dir,
        errors_csv=args.errors_csv,
        figures_dir=args.figures_dir,
        out_md=args.out_md,
    )
    print(f"[+] Report written to: {out}")
    print(f"[+] Figures written to: {args.figures_dir}")


if __name__ == "__main__":
    main()
