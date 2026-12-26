#!/usr/bin/env python3
"""Size-stratified detection analysis (paper Fig. 5 / Table VII).

Tests the paper's central mechanistic claim directly rather than by class proxy:
if stride-4 prediction density is what buys small-object accuracy, then AP should
spread widely across configurations on SMALL objects and converge on LARGE ones.

Produces:
  1. object-area histogram of the evaluation set (motivates the binning)
  2. COCO-standard AP_S / AP_M / AP_L, for comparability with the literature
  3. finer VisDrone-appropriate bins (<16^2, 16^2-32^2, 32^2-64^2, >64^2), because
     most VisDrone objects fall inside COCO's single "small" bin
  4. an AP-vs-object-area curve per configuration (the money figure)

AP is computed with pycocotools (standard COCO protocol, IoU .50:.95) after
converting the YOLO-format ground truth to COCO JSON.

Usage:
    export MKL_THREADING_LAYER=GNU
    python size_analysis.py \
        --val-dir /path/VisDrone2019-DET-val \
        --models "YOLOv11-s=/path/runs/yolo11s_scratch_s0/weights/best.pt" \
                 "Injection only=/path/runs/ours_yolo_s0/weights/best.pt" \
                 "LP2-YOLO-lite=/path/runs/ours_v2_yolo_s0/weights/best.pt" \
                 "MASF-YOLO-s=/path/runs/masf_yolo_s0/weights/best.pt" \
                 "LP2-YOLO=/path/runs/masf_nodasi_s0/weights/best.pt" \
        --out figs/fig_size
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

try:
    from masf_modules import register_masf_modules
    register_masf_modules()
except Exception as exc:  # pragma: no cover
    print(f"[warn] custom modules not registered ({exc}); stock checkpoints still work.")

from ultralytics import YOLO

CLASSES = ["pedestrian", "people", "bicycle", "car", "van",
           "truck", "tricycle", "awning-tricycle", "bus", "motor"]

# COCO convention: small <32^2, medium 32^2-96^2, large >96^2
COCO_BINS = [[0, 1e9], [0, 32**2], [32**2, 96**2], [96**2, 1e9]]
COCO_LBL = ["all", "S", "M", "L"]

# VisDrone-appropriate: most objects sit inside COCO's single "small" bin
FINE_BINS = [[0, 1e9], [0, 16**2], [16**2, 32**2], [32**2, 64**2], [64**2, 1e9]]
FINE_LBL = ["all", "<16²", "16²-32²", "32²-64²", ">64²"]


def build_gt(val_dir: Path, cache: Path):
    """Convert YOLO-format ground truth to COCO JSON. Returns (path, id_map, areas)."""
    img_dir, lbl_dir = val_dir / "images", val_dir / "labels"
    images, annos, areas = [], [], []
    ann_id = 1
    files = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit(f"no images under {img_dir}")

    id_map = {}
    for i, ip in enumerate(files, start=1):
        with Image.open(ip) as im:
            W, H = im.size
        id_map[ip.name] = i
        images.append({"id": i, "file_name": ip.name, "width": W, "height": H})

        lp = lbl_dir / (ip.stem + ".txt")
        if not lp.exists():
            continue
        for line in lp.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
            bw, bh = w * W, h * H
            x, y = cx * W - bw / 2, cy * H - bh / 2
            if bw <= 0 or bh <= 0:
                continue
            annos.append({"id": ann_id, "image_id": i, "category_id": c,
                          "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
            areas.append(bw * bh)
            ann_id += 1

    gt = {"images": images,
          "annotations": annos,
          "categories": [{"id": i, "name": n} for i, n in enumerate(CLASSES)]}
    cache.write_text(json.dumps(gt))
    print(f"  ground truth: {len(images)} images, {len(annos)} objects -> {cache.name}")
    return cache, id_map, np.array(areas)


def predict_all(model, val_dir: Path, id_map, imgsz, conf, batch=16):
    """Run a model over the evaluation set, returning COCO-format detections."""
    img_dir = val_dir / "images"
    files = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    dets = []
    for s in range(0, len(files), batch):
        chunk = [str(p) for p in files[s:s + batch]]
        for path, r in zip(chunk, model.predict(source=chunk, imgsz=imgsz,
                                                conf=conf, verbose=False)):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            iid = id_map[Path(path).name]
            xyxy = r.boxes.xyxy.cpu().numpy()
            cf = r.boxes.conf.cpu().numpy()
            cl = r.boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), sc, k in zip(xyxy, cf, cl):
                dets.append({"image_id": iid, "category_id": int(k),
                             "bbox": [float(x1), float(y1),
                                      float(x2 - x1), float(y2 - y1)],
                             "score": float(sc)})
    return dets


def eval_bins(coco_gt, dets, bins, labels):
    """AP (IoU .50:.95) per area bin. Returns {label: AP}."""
    if not dets:
        return {l: float("nan") for l in labels}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
        E = COCOeval(coco_gt, coco_dt, "bbox")
        E.params.areaRng = bins
        E.params.areaRngLbl = labels
        E.params.maxDets = [1, 10, 300]
        E.evaluate(); E.accumulate()
    # precision dims: [T, R, K, A, M] -> mean over IoU thr, recall, classes
    out = {}
    for a, lab in enumerate(labels):
        p = E.eval["precision"][:, :, :, a, -1]
        p = p[p > -1]
        out[lab] = float(np.mean(p)) if p.size else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", required=True,
                    help="VisDrone2019-DET-val (containing images/ and labels/)")
    ap.add_argument("--models", nargs="+", required=True, help='"Label=path.pt"')
    ap.add_argument("--out", default="figs/fig_size")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001,
                    help="low threshold: AP needs the full precision-recall curve")
    args = ap.parse_args()

    val_dir = Path(args.val_dir)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)

    specs = []
    for m in args.models:
        if "=" not in m:
            raise SystemExit(f'--models entry must be "Label=path", got: {m}')
        lab, p = m.split("=", 1)
        if not os.path.exists(p):
            raise SystemExit(f"checkpoint not found: {p}")
        specs.append((lab, p))

    print("building ground truth...")
    gt_path, id_map, areas = build_gt(val_dir, out.parent / "_gt_coco.json")
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))

    # --- area distribution, motivating the binning -------------------------
    frac_coco_small = float((areas < 32**2).mean())
    print(f"  {100*frac_coco_small:.1f}% of objects fall in COCO's single 'small' bin "
          f"(<32²); median area {np.median(areas):.0f} px²")

    coco_res, fine_res = {}, {}
    for lab, path in specs:
        print(f"evaluating {lab} ...")
        model = YOLO(path)
        dets = predict_all(model, val_dir, id_map, args.imgsz, args.conf)
        coco_res[lab] = eval_bins(coco_gt, dets, COCO_BINS, COCO_LBL)
        fine_res[lab] = eval_bins(coco_gt, dets, FINE_BINS, FINE_LBL)
        print(f"    {len(dets)} detections | "
              + "  ".join(f"AP_{k}={v:.3f}" for k, v in coco_res[lab].items()))

    # --- tables -------------------------------------------------------------
    lines = ["", "=== COCO-standard bins (AP @ IoU .50:.95) ===",
             f"{'model':22s}" + "".join(f"{l:>9s}" for l in COCO_LBL)]
    for lab, _ in specs:
        lines.append(f"{lab:22s}" + "".join(f"{coco_res[lab][l]:9.3f}" for l in COCO_LBL))
    lines += ["", "=== VisDrone-appropriate bins (AP @ IoU .50:.95) ===",
              f"{'model':22s}" + "".join(f"{l:>10s}" for l in FINE_LBL)]
    for lab, _ in specs:
        lines.append(f"{lab:22s}" + "".join(f"{fine_res[lab][l]:10.3f}" for l in FINE_LBL))
    report = "\n".join(lines)
    print(report)
    (out.parent / "size_analysis.txt").write_text(
        report + f"\n\n{100*frac_coco_small:.1f}% of objects are COCO-small (<32²); "
                 f"median area {np.median(areas):.0f} px²\n")

    # --- figure -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    ax.hist(np.sqrt(areas), bins=60, range=(0, 120), color="#7ea8c4",
            edgecolor="black", linewidth=0.3)
    for v, t in [(16, "16"), (32, "32"), (64, "64")]:
        ax.axvline(v, color="#d1495b", ls="--", lw=0.9)
        ax.text(v + 1.5, ax.get_ylim()[1] * 0.88, t, fontsize=6.5, color="#8a2c3b")
    ax.set_xlabel("object size $\\sqrt{\\mathrm{area}}$ (px)")
    ax.set_ylabel("count")
    ax.set_title("(a) VisDrone object-size distribution", fontsize=9)

    ax = axes[1]
    xs = np.arange(len(FINE_LBL) - 1)
    marks = ["o", "s", "^", "D", "*"]
    cols = ["#555555", "#b06bff", "#4b7f9e", "#d1495b", "#2a9d3f"]
    for i, (lab, _) in enumerate(specs):
        ys = [fine_res[lab][l] for l in FINE_LBL[1:]]
        ax.plot(xs, ys, marker=marks[i % len(marks)], color=cols[i % len(cols)],
                lw=1.2, ms=4.5, label=lab)
    ax.set_xticks(xs); ax.set_xticklabels(FINE_LBL[1:], fontsize=7)
    ax.set_xlabel("object area bin (px$^2$)")
    ax.set_ylabel("AP @ IoU .50:.95")
    ax.set_title("(b) accuracy vs object size", fontsize=9)
    ax.grid(alpha=0.25); ax.legend(fontsize=6, loc="upper left")

    plt.tight_layout()
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {out}.pdf, {out}.png and size_analysis.txt")


if __name__ == "__main__":
    main()
