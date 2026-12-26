#!/usr/bin/env python3
"""Convert the UAVDT DET benchmark to YOLO format.

UAVDT layout (auto-detected; variants supported):
    <root>/UAV-benchmark-M/M0101/img000001.jpg          # images, one dir per sequence
    <root>/UAV-benchmark-MOTD_v1.0/GT/M0101_gt_whole.txt # DET ground truth, one file per sequence
    <root>/M_attr/train/M0101_attr.txt                   # defines the TRAIN sequence list
    <root>/M_attr/test/M0203_attr.txt                    # defines the TEST sequence list

GT line format (comma separated):
    frame_index, target_id, bbox_left, bbox_top, bbox_width, bbox_height,
    out_of_view, occlusion, object_category
Categories: 1=car, 2=truck, 3=bus  ->  YOLO 0,1,2

Notes / documented choices:
  * The official split is taken from M_attr/{train,test}, not a hardcoded list.
  * *_gt_ignore.txt regions are NOT used: YOLO format has no ignore concept.
    This is applied identically to every model, so comparisons stay fair.
  * Images are symlinked (no disk bloat) and renamed <SEQ>_<img>.jpg to avoid
    collisions when flattening sequences into one split directory.
  * --stride N keeps every Nth frame. UAVDT is 30fps video, so adjacent frames are
    near duplicates; --stride 5 cuts training cost ~5x. Disclose the value used.

Usage:
    python uavdt2yolo.py --root /path/to/UAVDT --out /path/to/uavdt_yolo --stride 5
"""
import argparse
from collections import defaultdict
import shutil
from pathlib import Path

from PIL import Image

CLASSES = ["car", "truck", "bus"]  # UAVDT category N -> YOLO index N-1, for N in 1..3


def find_dir(root: Path, *names, contains=None):
    """Locate a directory by candidate names, else search for one holding `contains`."""
    for n in names:
        p = root / n
        if p.is_dir():
            return p
    for p in root.rglob("*"):
        if p.is_dir() and p.name in names:
            return p
    if contains:
        for p in root.rglob(contains):
            return p.parent
    return None


def sequences_for_split(attr_root: Path, split: str):
    """Read the official sequence list from M_attr/<split>/*_attr.txt."""
    d = attr_root / split
    if not d.is_dir():
        return []
    return sorted({f.name.split("_")[0] for f in d.glob("*_attr.txt")})


def parse_gt(gt_path: Path):
    """Return {frame_index: [(cat, x, y, w, h), ...]} from a *_gt_whole.txt file."""
    frames = defaultdict(list)
    if not gt_path.exists():
        return frames
    for raw in gt_path.read_text().splitlines():
        raw = raw.strip().rstrip(",")
        if not raw:
            continue
        parts = raw.replace("\t", ",").replace(" ", ",").split(",")
        parts = [p for p in parts if p != ""]
        if len(parts) < 9:
            continue
        try:
            fi = int(float(parts[0]))
            x, y, w, h = (float(v) for v in parts[2:6])
            cat = int(float(parts[8]))
        except ValueError:
            continue
        if cat < 1 or cat > 3:  # keep car/truck/bus only
            continue
        if w <= 0 or h <= 0:
            continue
        frames[fi].append((cat, x, y, w, h))
    return frames


def convert_split(img_root: Path, gt_root: Path, seqs, out_root: Path, split_out: str, stride: int):
    out_img = out_root / "images" / split_out
    out_lbl = out_root / "labels" / split_out
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    n_img = n_box = n_empty = 0
    for seq in seqs:
        seq_dir = img_root / seq
        if not seq_dir.is_dir():
            print(f"    (skip) images missing for {seq}")
            continue
        frames = parse_gt(gt_root / f"{seq}_gt_whole.txt")
        imgs = sorted(p for p in seq_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for idx, img_path in enumerate(imgs):
            if idx % stride != 0:  # frame subsampling
                continue
            # img000123.jpg -> frame index 123
            digits = "".join(c for c in img_path.stem if c.isdigit())
            if not digits:
                continue
            fi = int(digits)
            with Image.open(img_path) as im:
                W, H = im.size
            lines = []
            for cat, x, y, w, h in frames.get(fi, []):
                x1 = min(max(x, 0.0), W)
                y1 = min(max(y, 0.0), H)
                x2 = min(max(x + w, 0.0), W)
                y2 = min(max(y + h, 0.0), H)
                cw, ch = x2 - x1, y2 - y1
                if cw <= 0 or ch <= 0:
                    continue
                lines.append(
                    f"{cat - 1} {(x1 + cw / 2) / W:.6f} {(y1 + ch / 2) / H:.6f} "
                    f"{cw / W:.6f} {ch / H:.6f}"
                )
            stem = f"{seq}_{img_path.stem}"
            (out_lbl / f"{stem}.txt").write_text("\n".join(lines))
            dst = out_img / f"{stem}{img_path.suffix}"
            if not dst.exists():
                shutil.copy2(img_path, dst)
            n_img += 1
            n_box += len(lines)
            if not lines:
                n_empty += 1
    print(f"  {split_out:5s}: {len(seqs)} seqs, {n_img} images, {n_box} boxes, {n_empty} empty")
    return n_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="UAVDT root directory")
    ap.add_argument("--out", required=True, help="output dir for YOLO-format dataset")
    ap.add_argument("--stride", type=int, default=5, help="keep every Nth frame (1 = all)")
    args = ap.parse_args()

    root = Path(args.root)
    out_root = Path(args.out)

    img_root = find_dir(root, "UAV-benchmark-M", "UAVDT_Benchmark_M", "UAV-benchmark-MOTD_v1.0")
    gt_root = find_dir(root, "GT", contains="*_gt_whole.txt")
    attr_root = find_dir(root, "M_attr")

    print(f"images root : {img_root}")
    print(f"GT root     : {gt_root}")
    print(f"M_attr root : {attr_root}")
    if not (img_root and gt_root and attr_root):
        raise SystemExit("Could not locate UAVDT dirs. Pass a root containing "
                         "UAV-benchmark-M/, GT/ and M_attr/.")

    for split_in, split_out in (("train", "train"), ("test", "val")):
        seqs = sequences_for_split(attr_root, split_in)
        if not seqs:
            print(f"  (skip) no sequences listed for {split_in}")
            continue
        print(f"Converting {split_in} -> {split_out} (stride={args.stride})")
        convert_split(img_root, gt_root, seqs, out_root, split_out, args.stride)

    (out_root / "uavdt.yaml").write_text(
        f"path: {out_root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(CLASSES)}\n"
        f"names: {CLASSES}\n"
    )
    print(f"Wrote {out_root / 'uavdt.yaml'}")


if __name__ == "__main__":
    main()
