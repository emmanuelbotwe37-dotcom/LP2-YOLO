#!/usr/bin/env python3
"""Train a model with the exact settings of one of the paper's runs.

Every training argument is read from that run's args.yaml (in runs/); only the dataset,
the seed, the output name and, optionally, the model YAML are set here.

Examples:
    # LP2-YOLO, seed 0, on VisDrone2019-DET
    python train.py --like runs/visdrone/masf_nodasi_s0/args.yaml --data data/visdrone.yaml --seed 0

    # stride-8 control, seed 1
    python train.py --like runs/visdrone/lp2_s8_s1/args.yaml --data data/visdrone.yaml --seed 1
"""
import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "masf"))

ap = argparse.ArgumentParser()
ap.add_argument("--like", required=True, help="args.yaml of the run to copy")
ap.add_argument("--data", required=True, help="dataset YAML in Ultralytics format")
ap.add_argument("--seed", type=int, default=None, help="default: the seed in args.yaml")
ap.add_argument("--model", default=None, help="model YAML; default: the one in args.yaml, looked up in masf/")
ap.add_argument("--name", default=None, help="output run name (saved under runs/train/)")
ap.add_argument("--device", default=None)
a = ap.parse_args()

args = yaml.safe_load(Path(a.like).read_text())
model = a.model or str(args["model"])
p = Path(model).expanduser()
if not p.exists() and (REPO / "masf" / p.name).exists():
    p = REPO / "masf" / p.name
model = str(p) if p.exists() else model          # a bare name such as yolo11s.yaml is an Ultralytics built-in

# keep every training setting; drop only what belongs to the original machine or run
drop = {"model", "data", "project", "name", "save_dir", "device", "mode", "task", "resume", "exist_ok"}
kw = {k: v for k, v in args.items() if k not in drop}
kw["seed"] = a.seed if a.seed is not None else args.get("seed", 0)
kw["data"] = a.data
kw["project"] = str(REPO / "runs" / "train")
kw["name"] = a.name or f"{Path(a.like).parent.name}_repro"
if a.device is not None:
    kw["device"] = a.device

from masf_modules import register_masf_modules  # noqa: E402

register_masf_modules()
from ultralytics import YOLO  # noqa: E402

print(f"model: {model}\nsettings from: {a.like}\nseed: {kw['seed']}")
YOLO(model).train(**kw)
