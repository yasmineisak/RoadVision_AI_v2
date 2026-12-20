"""
RoadVision AI v2 — Multi-Country RDD2022 Preparation (Leakage-Safe)
===================================================================
Supports:
  - Extracting selected countries directly from the official Figshare archive
    (RDD2022_released_through_CRDDC2022.zip) without fragile byte offsets.
  - Reading already-extracted country folders under --raw-dir.
  - Preserving healthy negative road images (empty .txt labels).
  - Exact SHA-256 + perceptual dHash Union-Find deduplication across splits.
  - Keeping zero_shot_country (default: Czech) 100% held out from train & val.
  - Writing reproducible manifests + all Ultralytics YAML configs.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Optional, Sequence, Tuple
import zipfile

import pandas as pd
from tqdm import tqdm
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from roadvision.data_prep import (
    SampleRecord,
    cap_country_records,
    compute_dhash,
    compute_sha256,
    group_stratified_split,
    parse_voc_xml,
    write_yolo_label,
)
from roadvision.taxonomy import CLASSES


def extract_selected_countries(zip_path: Path, raw_dir: Path, countries: Sequence[str]) -> None:
    """Safely extract only requested country subsets from the official RDD2022 zip."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    wanted = {c.lower() for c in countries}
    print(f"[*] Inspecting archive: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        # Handle nested inner zips (e.g., RDD2022/United_States.zip)
        inner_zips = [
            n for n in names if n.lower().endswith(".zip") and Path(n).stem.lower() in wanted
        ]
        if inner_zips:
            for inner in inner_zips:
                stem = Path(inner).stem
                target = raw_dir / stem
                if target.exists() and any(target.rglob("*.jpg")):
                    print(f"    [skip] {stem} already extracted at {target}")
                    continue
                tmp_zip = raw_dir / f"{stem}.zip"
                print(f"    [extract] {inner} -> {tmp_zip}")
                with zf.open(inner) as src, open(tmp_zip, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                with zipfile.ZipFile(tmp_zip, "r") as izf:
                    izf.extractall(raw_dir)
                tmp_zip.unlink(missing_ok=True)
            return

        # Otherwise extract matching country directories directly
        members = [
            n
            for n in names
            if any(f"/{c}/" in f"/{n.lower()}/" for c in wanted) and not n.endswith("/")
        ]
        print(f"    [extract] {len(members)} files for {sorted(countries)}")
        for m in tqdm(members, desc="Extracting RDD2022"):
            zf.extract(m, raw_dir)


def find_country_train_dirs(raw_dir: Path, country: str) -> Tuple[Path, Path]:
    """Locate train/images and train/annotations/xmls regardless of one-level nesting."""
    candidates = [
        raw_dir / country / "train",
        raw_dir / "RDD2022" / country / "train",
        raw_dir / country / country / "train",
    ]
    for base in candidates:
        img_dir = base / "images"
        xml_dir = base / "annotations" / "xmls"
        if img_dir.is_dir() and xml_dir.is_dir():
            return img_dir, xml_dir
    raise FileNotFoundError(
        f"Could not find train/images and train/annotations/xmls for '{country}' under {raw_dir}"
    )


def scan_country(raw_dir: Path, country: str) -> Tuple[List[SampleRecord], Counter]:
    img_dir, xml_dir = find_country_train_dirs(raw_dir, country)
    img_files = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    records: List[SampleRecord] = []
    ignored_counts: Counter = Counter()

    for img_p in tqdm(img_files, desc=f"Scanning {country}"):
        xml_p = xml_dir / f"{img_p.stem}.xml"
        if not xml_p.exists():
            continue
        w, h, boxes, ignored = parse_voc_xml(xml_p, img_p)
        for lbl in ignored:
            ignored_counts[lbl] += 1
        records.append(
            SampleRecord(
                sample_id=f"{country}__{img_p.stem}",
                country=country,
                image_path=img_p,
                width=w,
                height=h,
                boxes=tuple(boxes),
                ignored_labels=tuple(ignored),
                sha256=compute_sha256(img_p),
                dhash=compute_dhash(img_p),
            )
        )
    return records, ignored_counts


def link_or_copy(src: Path, dst: Path, mode: str = "link") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "link":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    elif mode == "symlink":
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_dataset_yaml(path: Path, root_dir: Path, train_rel: str, val_rel: str, test_rel: str) -> None:
    payload = {
        "path": str(root_dir.resolve()),
        "train": train_rel,
        "val": val_rel,
        "test": test_rel,
        "names": {cid: CLASSES[cid].code for cid in sorted(CLASSES)},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def export_split_subset(
    rows: Sequence[Tuple[SampleRecord, str]],
    out_img_dir: Path,
    out_lbl_dir: Path,
    transfer_mode: str,
) -> Dict[str, int]:
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    box_counts = Counter()
    neg = 0
    for rec, _ in rows:
        ext = rec.image_path.suffix.lower()
        link_or_copy(rec.image_path, out_img_dir / f"{rec.sample_id}{ext}", mode=transfer_mode)
        write_yolo_label(out_lbl_dir / f"{rec.sample_id}.txt", rec.boxes)
        if rec.is_negative:
            neg += 1
        for b in rec.boxes:
            box_counts[CLASSES[b[0]].code] += 1
    return {
        "images": len(rows),
        "negative_images": neg,
        "boxes": {CLASSES[cid].code: int(box_counts[CLASSES[cid].code]) for cid in sorted(CLASSES)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare clean multi-country RDD2022 YOLO datasets.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw" / "rdd2022")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--extract-from-zip", type=Path, default=None)
    parser.add_argument("--max-per-country", type=int, default=None)
    parser.add_argument("--transfer-mode", choices=["link", "symlink", "copy"], default="link")
    parser.add_argument("--skip-zero-shot", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    train_countries: List[str] = list(cfg["dataset"]["train_countries"])
    zero_shot_country: Optional[str] = None if args.skip_zero_shot else cfg["dataset"].get("zero_shot_country")
    max_per_country = (
        int(args.max_per_country)
        if args.max_per_country is not None
        else int(cfg["dataset"].get("max_images_per_country", 0))
    )
    max_neg_ratio = cfg["dataset"].get("max_negative_ratio", 0.25)
    keep_neg = bool(cfg["dataset"].get("keep_negative_images", True))
    if not keep_neg:
        max_neg_ratio = 0.0

    all_countries = list(train_countries) + ([zero_shot_country] if zero_shot_country else [])
    if args.extract_from_zip is not None:
        extract_selected_countries(args.extract_from_zip, args.raw_dir, all_countries)

    selected_records: List[SampleRecord] = []
    ignored_summary: Dict[str, Dict[str, int]] = {}
    for country in train_countries:
        recs, ignored = scan_country(args.raw_dir, country)
        ignored_summary[country] = dict(ignored)
        capped = cap_country_records(
            recs,
            max_images=max_per_country,
            max_negative_ratio=max_neg_ratio,
            seed=seed,
        )
        print(
            f"[+] {country:<14}: raw={len(recs):5d} -> kept={len(capped):5d} "
            f"(neg={sum(r.is_negative for r in capped):4d}, "
            f"D40_imgs={sum(any(b[0] == 3 for b in r.boxes) for r in capped):4d}, "
            f"ignored_labels={sum(ignored.values())})"
        )
        selected_records.extend(capped)

    ratios = (float(cfg["splits"]["train"]), float(cfg["splits"]["val"]), float(cfg["splits"]["test"]))
    dedup_cfg = cfg.get("dedup", {})
    splits, dedup_stats = group_stratified_split(
        selected_records,
        ratios=ratios,
        seed=seed,
        use_sha256=bool(dedup_cfg.get("exact_sha256", True)),
        use_dhash=bool(dedup_cfg.get("perceptual_dhash", True)),
        dhash_threshold=int(dedup_cfg.get("dhash_hamming_threshold", 4)),
    )
    print(f"[+] Deduplication clusters: {dedup_stats}")

    out_dir = args.out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)

    mc_root = out_dir / "multicountry"
    us_root = out_dir / "us_only"
    per_country_root = out_dir / "per_country_test"

    stats: Dict[str, object] = {
        "seed": seed,
        "train_countries": train_countries,
        "zero_shot_country": zero_shot_country,
        "max_per_country": max_per_country,
        "dedup": dedup_stats,
        "ignored_labels": ignored_summary,
        "splits": {},
        "per_country_test": {},
    }

    # Export multi-country train/val/test
    for sp in ("train", "val", "test"):
        sp_rows = [(r, s) for r, s in zip(selected_records, splits) if s == sp]
        stats["splits"][f"mc_{sp}"] = export_split_subset(
            sp_rows, mc_root / "images" / sp, mc_root / "labels" / sp, args.transfer_mode
        )

    # Export US-only baseline sharing the EXACT same test_us subset!
    for sp in ("train", "val", "test"):
        sp_rows = [
            (r, s)
            for r, s in zip(selected_records, splits)
            if s == sp and r.country == "United_States"
        ]
        stats["splits"][f"us_{sp}"] = export_split_subset(
            sp_rows, us_root / "images" / sp, us_root / "labels" / sp, args.transfer_mode
        )

    # Export per-country locked test slices
    for country in train_countries:
        sp_rows = [
            (r, s) for r, s in zip(selected_records, splits) if s == "test" and r.country == country
        ]
        c_dir = per_country_root / country.lower()
        stats["per_country_test"][country] = export_split_subset(
            sp_rows, c_dir / "images" / "test", c_dir / "labels" / "test", args.transfer_mode
        )

    # Write YAML configs
    cfg_out_dir = out_dir / "yamls"
    write_dataset_yaml(cfg_out_dir / "data_multicountry.yaml", mc_root, "images/train", "images/val", "images/test")
    write_dataset_yaml(cfg_out_dir / "data_us_only.yaml", us_root, "images/train", "images/val", "images/test")
    for country in train_countries:
        c_dir = per_country_root / country.lower()
        write_dataset_yaml(
            cfg_out_dir / f"eval_test_{country.lower()}.yaml",
            c_dir,
            "images/test",
            "images/test",
            "images/test",
        )

    manifest_rows = [
        {
            "sample_id": r.sample_id,
            "country": r.country,
            "split": s,
            "width": r.width,
            "height": r.height,
            "is_negative": int(r.is_negative),
            "num_boxes": len(r.boxes),
            "count_D00": r.class_counts.get(0, 0),
            "count_D10": r.class_counts.get(1, 0),
            "count_D20": r.class_counts.get(2, 0),
            "count_D40": r.class_counts.get(3, 0),
            "sha256": r.sha256,
            "dhash": f"{r.dhash:016x}",
        }
        for r, s in zip(selected_records, splits)
    ]

    # Zero-shot unseen country (strictly excluded from train & val)
    if zero_shot_country:
        zs_recs, zs_ignored = scan_country(args.raw_dir, zero_shot_country)
        zs_capped = cap_country_records(
            zs_recs,
            max_images=0,
            max_negative_ratio=max_neg_ratio,
            seed=seed,
        )
        ignored_summary[zero_shot_country] = dict(zs_ignored)
        zs_root = out_dir / "zero_shot" / zero_shot_country.lower()
        stats["zero_shot"] = export_split_subset(
            [(r, "zero_shot") for r in zs_capped],
            zs_root / "images" / "test",
            zs_root / "labels" / "test",
            args.transfer_mode,
        )
        write_dataset_yaml(
            cfg_out_dir / f"eval_zeroshot_{zero_shot_country.lower()}.yaml",
            zs_root,
            "images/test",
            "images/test",
            "images/test",
        )
        for r in zs_capped:
            manifest_rows.append(
                {
                    "sample_id": r.sample_id,
                    "country": r.country,
                    "split": "zero_shot",
                    "width": r.width,
                    "height": r.height,
                    "is_negative": int(r.is_negative),
                    "num_boxes": len(r.boxes),
                    "count_D00": r.class_counts.get(0, 0),
                    "count_D10": r.class_counts.get(1, 0),
                    "count_D20": r.class_counts.get(2, 0),
                    "count_D40": r.class_counts.get(3, 0),
                    "sha256": r.sha256,
                    "dhash": f"{r.dhash:016x}",
                }
            )
        print(f"[+] Zero-shot {zero_shot_country}: {len(zs_capped)} images (100% unseen during training!)")

    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest_rows).to_csv(splits_dir / "manifest.csv", index=False)
    (splits_dir / "dataset_manifest.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print("\n[+] Preparation complete!")
    print(f"    Manifest CSV  : {splits_dir / 'manifest.csv'}")
    print(f"    Manifest JSON : {splits_dir / 'dataset_manifest.json'}")
    print(f"    YAMLs dir     : {cfg_out_dir}")


if __name__ == "__main__":
    main()
