"""Clean, leakage-safe data preparation primitives for RDD2022 (multi-country) & OOD Potholes."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from .taxonomy import CLASS_ID_BY_CODE


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    country: str
    image_path: Path
    width: int
    height: int
    boxes: Tuple[Tuple[int, float, float, float, float], ...]  # (cls_id, xc, yc, w, h) normalized
    ignored_labels: Tuple[str, ...]
    sha256: str
    dhash: int

    @property
    def is_negative(self) -> bool:
        return len(self.boxes) == 0

    @property
    def class_counts(self) -> Counter:
        return Counter(b[0] for b in self.boxes)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(path: Path, hash_size: int = 8) -> int:
    """64-bit difference perceptual hash for near-duplicate detection across sequential frames."""
    with Image.open(path) as img:
        gray = np.asarray(img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR))
    diff = gray[:, 1:] > gray[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def parse_voc_xml(
    xml_path: Path,
    image_path: Path,
    label_map: Dict[str, int] | None = None,
) -> Tuple[int, int, List[Tuple[int, float, float, float, float]], List[str]]:
    """
    Parse PASCAL VOC XML using REAL image dimensions (never hardcoded 640x640!).
    Clamps boxes to image bounds, drops degenerate (w<=0 or h<=0) boxes, and tracks ignored labels.
    """
    mapping = label_map if label_map is not None else CLASS_ID_BY_CODE
    with Image.open(image_path) as im:
        img_w, img_h = im.size

    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes: List[Tuple[int, float, float, float, float]] = []
    ignored: List[str] = []

    for obj in root.findall("object"):
        name_el = obj.find("name")
        bnd = obj.find("bndbox")
        if name_el is None or name_el.text is None or bnd is None:
            continue
        raw_label = name_el.text.strip()
        if raw_label not in mapping:
            ignored.append(raw_label)
            continue

        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))

        cx1 = max(0.0, min(xmin, float(img_w)))
        cy1 = max(0.0, min(ymin, float(img_h)))
        cx2 = max(0.0, min(xmax, float(img_w)))
        cy2 = max(0.0, min(ymax, float(img_h)))

        bw = cx2 - cx1
        bh = cy2 - cy1
        if bw <= 0.0 or bh <= 0.0 or img_w <= 0 or img_h <= 0:
            ignored.append(f"degenerate:{raw_label}")
            continue

        xc = (cx1 + cx2) / (2.0 * img_w)
        yc = (cy1 + cy2) / (2.0 * img_h)
        nw = bw / float(img_w)
        nh = bh / float(img_h)
        boxes.append((mapping[raw_label], xc, yc, nw, nh))

    return img_w, img_h, boxes, ignored


def group_duplicates(
    records: Sequence[SampleRecord],
    use_sha256: bool = True,
    use_dhash: bool = True,
    dhash_threshold: int = 4,
) -> Tuple[Dict[int, int], int, int]:
    """
    Cluster exact (SHA-256) and near-duplicate (dHash Hamming <= threshold) images using Union-Find.
    Returns (index_to_group_id, exact_dupe_links, near_dupe_links).
    Uses multi-index bucketing (4x16-bit bands) so even 20k images finish in < 1s.
    """
    n = len(records)
    uf = _UnionFind(n)
    exact_links = 0
    near_links = 0

    if use_sha256:
        seen_sha: Dict[str, int] = {}
        for i, rec in enumerate(records):
            if rec.sha256 in seen_sha:
                uf.union(i, seen_sha[rec.sha256])
                exact_links += 1
            else:
                seen_sha[rec.sha256] = i

    if use_dhash and dhash_threshold >= 0:
        # Pigeonhole principle: if threshold <= 4 and we split 64-bit hash into 5 chunks,
        # at least one chunk matches exactly. Works accurately up to threshold <= 4.
        n_bands = max(1, dhash_threshold + 1)
        band_bits = 64 // n_bands
        mask = (1 << band_bits) - 1
        buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)

        for i, rec in enumerate(records):
            candidates: Set[int] = set()
            for b in range(n_bands):
                key = (b, (rec.dhash >> (b * band_bits)) & mask)
                for j in buckets.get(key, ()):
                    candidates.add(j)
                buckets[key].append(i)
            for j in candidates:
                if uf.find(i) == uf.find(j):
                    continue
                if hamming_distance(rec.dhash, records[j].dhash) <= dhash_threshold:
                    uf.union(i, j)
                    near_links += 1

    # Normalize roots to compact group IDs
    root_map: Dict[int, int] = {}
    groups: Dict[int, int] = {}
    next_id = 0
    for i in range(n):
        r = uf.find(i)
        if r not in root_map:
            root_map[r] = next_id
            next_id += 1
        groups[i] = root_map[r]

    return groups, exact_links, near_links


def group_stratified_split(
    records: Sequence[SampleRecord],
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    use_sha256: bool = True,
    use_dhash: bool = True,
    dhash_threshold: int = 4,
) -> Tuple[List[str], Dict[str, int]]:
    """
    Assign every record to 'train', 'val', or 'test':
      - Exact & near-duplicates ALWAYS land in the SAME split (zero cross-split leakage).
      - Empty/negative images are PRESERVED and stratified evenly per country.
      - Rare classes (e.g., D40) are placed first using iterative shortfall balancing.
    """
    if not np.isclose(sum(ratios), 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    rng = np.random.default_rng(seed)
    n = len(records)
    if n == 0:
        return [], {"exact_dupe_links": 0, "near_dupe_links": 0, "num_groups": 0}

    idx_to_group, exact_links, near_links = group_duplicates(
        records,
        use_sha256=use_sha256,
        use_dhash=use_dhash,
        dhash_threshold=dhash_threshold,
    )

    group_members: Dict[int, List[int]] = defaultdict(list)
    for idx, gid in idx_to_group.items():
        group_members[gid].append(idx)

    # Aggregate class/country counts per group
    splits = ("train", "val", "test")
    target_total = {s: r * n for s, r in zip(splits, ratios)}
    total_by_class: Counter = Counter()
    total_by_country: Counter = Counter()
    total_neg_by_country: Counter = Counter()

    group_meta = {}
    for gid, members in group_members.items():
        c_cnt = Counter()
        co_cnt = Counter()
        neg_cnt = Counter()
        for idx in members:
            rec = records[idx]
            co_cnt[rec.country] += 1
            if rec.is_negative:
                neg_cnt[rec.country] += 1
                total_neg_by_country[rec.country] += 1
            else:
                for cls_id in set(b[0] for b in rec.boxes):
                    c_cnt[cls_id] += 1
                    total_by_class[cls_id] += 1
            total_by_country[rec.country] += 1
        group_meta[gid] = (members, c_cnt, co_cnt, neg_cnt)

    target_cls = {s: {c: max(1.0, r * cnt) for c, cnt in total_by_class.items()} for s, r in zip(splits, ratios)}
    target_co = {s: {co: max(1.0, r * cnt) for co, cnt in total_by_country.items()} for s, r in zip(splits, ratios)}
    target_neg = {s: {co: max(1.0, r * cnt) for co, cnt in total_neg_by_country.items()} for s, r in zip(splits, ratios)}

    # Sort groups: rarest class present first, shuffled within tier
    gids = list(group_members.keys())
    rng.shuffle(gids)
    class_order = sorted(total_by_class.keys(), key=lambda c: total_by_class[c])
    class_rank = {c: rank for rank, c in enumerate(class_order)}

    def group_priority(gid: int) -> Tuple[int, int]:
        members, c_cnt, _, _ = group_meta[gid]
        if c_cnt:
            return (min(class_rank[c] for c in c_cnt), -len(members))
        return (len(class_order) + 1, -len(members))

    gids.sort(key=group_priority)

    cur_total = {s: 0 for s in splits}
    cur_cls = {s: Counter() for s in splits}
    cur_co = {s: Counter() for s in splits}
    cur_neg = {s: Counter() for s in splits}
    assigned_group: Dict[int, str] = {}

    for gid in gids:
        members, c_cnt, co_cnt, neg_cnt = group_meta[gid]
        best_split = "train"
        best_score = float("-inf")
        for s in splits:
            scores = []
            for c in c_cnt:
                scores.append((target_cls[s][c] - cur_cls[s][c]) / target_cls[s][c])
            for co in co_cnt:
                scores.append(0.6 * (target_co[s][co] - cur_co[s][co]) / target_co[s][co])
            for co in neg_cnt:
                scores.append(0.4 * (target_neg[s][co] - cur_neg[s][co]) / target_neg[s][co])
            overall = 0.25 * (target_total[s] - cur_total[s]) / max(1.0, target_total[s])
            score = (float(np.mean(scores)) if scores else 0.0) + overall
            if score > best_score:
                best_score = score
                best_split = s

        assigned_group[gid] = best_split
        cur_total[best_split] += len(members)
        for c, v in c_cnt.items():
            cur_cls[best_split][c] += v
        for co, v in co_cnt.items():
            cur_co[best_split][co] += v
        for co, v in neg_cnt.items():
            cur_neg[best_split][co] += v

    assignments = [assigned_group[idx_to_group[i]] for i in range(n)]
    dedup_stats = {
        "exact_dupe_links": exact_links,
        "near_dupe_links": near_links,
        "num_groups": len(group_members),
    }
    return assignments, dedup_stats


def write_yolo_label(path: Path, boxes: Sequence[Tuple[int, float, float, float, float]]) -> None:
    """Write normalized YOLO .txt label file (writes empty file for healthy negative images)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cls_id, xc, yc, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def cap_country_records(
    records: Sequence[SampleRecord],
    max_images: int,
    max_negative_ratio: Optional[float],
    seed: int = 42,
) -> List[SampleRecord]:
    """
    Balance a country's sample count while preserving rare D40 potholes first,
    then keeping healthy negatives up to max_negative_ratio.
    """
    rng = np.random.default_rng(seed)
    positives = [r for r in records if not r.is_negative]
    negatives = [r for r in records if r.is_negative]

    if max_negative_ratio is not None and positives:
        max_neg = int(round(len(positives) * max_negative_ratio / max(1e-6, 1.0 - max_negative_ratio)))
        if len(negatives) > max_neg:
            idx = rng.choice(len(negatives), size=max_neg, replace=False)
            negatives = [negatives[i] for i in sorted(idx)]

    combined = positives + negatives
    if max_images <= 0 or len(combined) <= max_images:
        return combined

    # Always keep every image with D40 (rare critical class), then sample remaining proportionally
    d40_imgs = [r for r in positives if any(b[0] == 3 for b in r.boxes)]
    other_pos = [r for r in positives if all(b[0] != 3 for b in r.boxes)]
    rng.shuffle(other_pos)
    rng.shuffle(negatives)

    budget = max(0, max_images - len(d40_imgs))
    neg_share = min(len(negatives), int(round(budget * (len(negatives) / max(1, len(other_pos) + len(negatives))))))
    pos_share = min(len(other_pos), budget - neg_share)

    selected = d40_imgs + other_pos[:pos_share] + negatives[:neg_share]
    if len(selected) < max_images:
        leftovers = other_pos[pos_share:] + negatives[neg_share:]
        selected.extend(leftovers[: max_images - len(selected)])
    return selected
