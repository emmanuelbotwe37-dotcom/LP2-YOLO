"""Train any of the four configs on UAVDT under one matched protocol.

nc is taken from the data yaml (=3: car/truck/bus); the model YAMLs need no edit --
Ultralytics overrides their nc automatically (verified).

Usage:
    MKL_THREADING_LAYER=GNU python train_uavdt.py --cfg yolo11s.yaml            --seed 0
    MKL_THREADING_LAYER=GNU python train_uavdt.py --cfg yolo11s-masf.yaml       --seed 0
    MKL_THREADING_LAYER=GNU python train_uavdt.py --cfg yolo11s-masf-nodasi.yaml --seed 0
    MKL_THREADING_LAYER=GNU python train_uavdt.py --cfg yolo11s-ours-v2.yaml    --seed 0
"""
import argparse
from pathlib import Path
from masf_modules import register_masf_modules
register_masf_modules()
from ultralytics import YOLO

DATA_DEFAULT = "/media/liukun/Shield/VisDrone/datasets/uavdt_yolo/uavdt.yaml"
RUNS = "/media/liukun/Shield/VisDrone/datasets/uavdt_yolo/runs"

TAG = {"yolo11s.yaml": "uavdt_base", "yolo11s-masf.yaml": "uavdt_masf",
       "yolo11s-masf-nodasi.yaml": "uavdt_lp2", "yolo11s-ours-v2.yaml": "uavdt_lp2lite"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=DATA_DEFAULT)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    tag = TAG.get(Path(a.cfg).name, Path(a.cfg).stem)
    YOLO(a.cfg).train(                      # from scratch, matching the VisDrone protocol
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
        optimizer="SGD", lr0=0.01, momentum=0.937, cos_lr=True, seed=a.seed,
        project=RUNS, name=f"{tag}_s{a.seed}", exist_ok=True,
    )


if __name__ == "__main__":
    main()
