"""Train the reconstructed MASF-YOLO-s on VisDrone2019 under the matched recipe.

The Ultralytics CLI cannot see custom modules, so training must go through this
launcher, which registers MFAM/IEMA/DASI before building the model.

Recipe is IDENTICAL to the YOLOv11-s baseline (fair comparison):
    SGD, lr0=0.01, momentum=0.937, cosine LR, 100 epochs, batch=12, imgsz=640.

Usage (run once per seed):
    MKL_THREADING_LAYER=GNU python train_masf.py --seed 0
    MKL_THREADING_LAYER=GNU python train_masf.py --seed 1
    MKL_THREADING_LAYER=GNU python train_masf.py --seed 2
"""
import argparse
from masf_modules import register_masf_modules

register_masf_modules()  # MUST be before YOLO() so the YAML resolves custom modules

from ultralytics import YOLO

ROOT = "/media/liukun/Shield/VisDrone/datasets/VisDrone_Dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", default="yolo11s-masf.yaml")
    ap.add_argument("--data", default=f"{ROOT}/visdrone.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    model = YOLO(args.cfg)  # build from scratch (no pretrained weights for custom arch)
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
        name=f"masf_yolo_s{args.seed}",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
