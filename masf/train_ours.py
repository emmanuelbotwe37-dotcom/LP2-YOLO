"""Train the proposed method (yolo11s-ours) on VisDrone2019 under the matched recipe.

IDENTICAL recipe to the baseline and MASF (fair comparison):
    SGD, lr0=0.01, momentum=0.937, cosine LR, 100 epochs, batch=12, imgsz=640, from scratch.

Usage (one per seed):
    MKL_THREADING_LAYER=GNU python train_ours.py --seed 0
    MKL_THREADING_LAYER=GNU python train_ours.py --seed 1
    MKL_THREADING_LAYER=GNU python train_ours.py --seed 2
"""
import argparse
from masf_modules import register_masf_modules

register_masf_modules()  # registers MFAM/IEMA/DASI/P2Inject before build

from ultralytics import YOLO

ROOT = "/media/liukun/Shield/VisDrone/datasets/VisDrone_Dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", default="yolo11s-ours.yaml")
    ap.add_argument("--data", default=f"{ROOT}/visdrone.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    model = YOLO(args.cfg)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer="SGD",
        lr0=0.01,
        momentum=0.937,
        cos_lr=True,
        seed=args.seed,
        project=f"{ROOT}/runs",
        name=f"ours_yolo_s{args.seed}",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()