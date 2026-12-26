"""Train the proposed method v2 (lightweight P2 head) on VisDrone2019, matched recipe.
Usage: MKL_THREADING_LAYER=GNU python train_ours_v2.py --seed 0
"""
import argparse
from masf_modules import register_masf_modules
register_masf_modules()
from ultralytics import YOLO

ROOT = "/media/liukun/Shield/VisDrone/datasets/VisDrone_Dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", default="yolo11s-ours-v2.yaml")
    ap.add_argument("--data", default=f"{ROOT}/visdrone.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    YOLO(a.cfg).train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        optimizer="SGD", lr0=0.01, momentum=0.937, cos_lr=True, seed=a.seed,
        project=f"{ROOT}/runs", name=f"ours_v2_yolo_s{a.seed}", exist_ok=True,
    )


if __name__ == "__main__":
    main()