#!/usr/bin/env python3
"""Fill this repository with the configs, training arguments and logs from the training machine.

Run it once on the RTX 3060 machine, from inside the repository folder:

    source ~/martin/VisDrone/.venv311/bin/activate
    python collect.py                 # configs, training arguments, logs, data lists
    python collect.py --weights       # also copy best.pt files to ../LP2-YOLO-weights (not into the repo)

It only reads from the training folders; it never changes or deletes anything there.
Home-folder paths inside copied text files are replaced by "~".
Default locations can be changed with VD_HOME, VD_ROOT, UAVDT_ROOT, MASF_DIR and REVKIT_DIR.
"""
import argparse
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

HOME = Path.home()
VD = Path(os.environ.get("VD_HOME", HOME / "martin/VisDrone")).expanduser()
ROOT = Path(os.environ.get("VD_ROOT", VD / "datasets/VisDrone_Dataset")).expanduser()
UROOT = Path(os.environ.get("UAVDT_ROOT", VD / "datasets/uavdt_yolo")).expanduser()
MASF = Path(os.environ.get("MASF_DIR", VD / "masf")).expanduser()
KIT = Path(os.environ.get("REVKIT_DIR", VD / "revkit")).expanduser()
REPO = Path(__file__).resolve().parent

VD_RUNS = ["yolo11s_scratch", "masf_yolo", "masf_nodasi", "ours_v2_yolo", "ours_yolo", "lp2_s8"]
UV_RUNS = ["uavdt_base", "uavdt_masf", "uavdt_lp2", "uavdt_lp2lite"]
MAX_TEXT = 5 * 1024 * 1024  # skip text files larger than 5 MB

ap = argparse.ArgumentParser()
ap.add_argument("--weights", action="store_true", help="also copy best.pt files to ../LP2-YOLO-weights")
a = ap.parse_args()

copied, missing, notes = [], [], []


def clean(text: str) -> str:
    text = text.replace(str(HOME), "~")
    return re.sub(r"/(?:home|Users)/[^/\s\"']+", "~", text)   # paths from the other training machine


def copy_text(src: Path, dst: Path, required=True):
    if not src.exists():
        if required:
            missing.append(str(src))
        return False
    if src.stat().st_size > MAX_TEXT:
        notes.append(f"skipped (over 5 MB): {src}")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(clean(src.read_text(errors="replace")))
    copied.append(str(dst.relative_to(REPO)))
    return True


def copy_bin(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


for p in (ROOT, MASF):
    if not p.exists():
        sys.exit(f"Folder not found: {p}\nSet VD_HOME / VD_ROOT / MASF_DIR to the right place and run again.")

# 1. Training arguments and training curves of every run
model_yamls = {}
weights = []
for root, tags, sub in ((ROOT, VD_RUNS, "visdrone"), (UROOT, UV_RUNS, "uavdt")):
    for tag in tags:
        for s in (0, 1, 2):
            run = root / "runs" / f"{tag}_s{s}"
            dst = REPO / "runs" / sub / run.name
            if not copy_text(run / "args.yaml", dst / "args.yaml"):
                continue
            copy_text(run / "results.csv", dst / "results.csv", required=False)
            args = yaml.safe_load((run / "args.yaml").read_text())
            m = str(args.get("model", ""))
            model_yamls.setdefault(m, []).append(run.name)
            best = run / "weights" / "best.pt"
            if best.exists():
                weights.append((best, f"{run.name}.pt" if sub == "uavdt" else f"visdrone_{run.name}.pt"))

# 2. Model YAMLs used by those runs (plus the stride-8 control), and the custom modules
for m, runs in sorted(model_yamls.items()):
    p = Path(m).expanduser()
    if m.endswith((".yaml", ".yml")) and "/" not in m and not (MASF / m).exists():
        notes.append(f"{m}: built-in Ultralytics model (used by {', '.join(runs)})")
        continue
    if not p.exists():
        p = MASF / Path(m).name          # runs trained on the other machine store its paths
    if p.exists() and p.suffix in (".yaml", ".yml"):
        copy_text(p, REPO / "masf" / p.name)
        notes.append(f"{p.name}: used by {', '.join(runs)}")
    else:
        missing.append(f"model YAML {m} (used by {', '.join(runs)})")
for name in ("masf_modules.py", "size_analysis.py", "profile_strides.py", "yolo11s-lp2-s8.yaml"):
    if (MASF / name).exists():
        copy_text(MASF / name, REPO / "masf" / name)
    elif name in ("masf_modules.py", "size_analysis.py"):
        missing.append(str(MASF / name))
others = sorted(x.name for x in MASF.glob("*.py") if x.name not in
                ("masf_modules.py", "size_analysis.py", "profile_strides.py"))
if others:
    notes.append("other .py files in the masf folder (not copied; add them yourself if the paper used them): "
                 + ", ".join(others))

# 3. Dataset files (no images; only the YAMLs and the UAVDT evaluation list)
copy_text(ROOT / "visdrone.yaml", REPO / "data" / "visdrone.yaml")
for name in ("uavdt.yaml", "uavdt_3063.yaml", "val_no_M0701.txt"):
    src = UROOT / name
    if src.exists():
        txt = clean(src.read_text(errors="replace")).replace(clean(str(UROOT)) + "/", "")
        (REPO / "data" / name).write_text(txt)
        copied.append(f"data/{name}")
    else:
        missing.append(str(src))

# 4. Revision measurements and logs, and the exact scripts that produced them
if KIT.exists():
    for src in sorted(KIT.iterdir()):
        if src.suffix in (".py", ".sh"):
            copy_text(src, REPO / "revkit" / src.name)
        elif src.suffix in (".txt", ".json", ".log") and not src.name.startswith("step"):
            copy_text(src, REPO / "results" / src.name)
    for src in sorted((KIT / "size3").glob("*.json")) if (KIT / "size3").exists() else []:
        copy_text(src, REPO / "results" / "size3" / src.name)
else:
    notes.append(f"revision kit folder not found ({KIT}); the copies already in revkit/ are kept")

# 5. Optional: trained weights, outside the repository, for a GitHub release
if a.weights:
    out = REPO.parent / "LP2-YOLO-weights"
    for src, name in weights:
        copy_bin(src, out / name)
    total = sum(f.stat().st_size for f in out.glob("*.pt")) / 1e6
    notes.append(f"{len(weights)} weight files copied to {out} ({total:.0f} MB). Upload them as release assets.")

# Report
print(f"\nCopied {len(copied)} files into {REPO}")
for n in notes:
    print("  note:", n)
if missing:
    print("\nNot found (check these):")
    for m in missing:
        print("  -", m)
size = sum(f.stat().st_size for f in REPO.rglob("*") if f.is_file() and ".git" not in f.parts) / 1e6
print(f"\nRepository size now: {size:.1f} MB")
big = [f for f in REPO.rglob("*") if f.is_file() and f.stat().st_size > 50e6 and ".git" not in f.parts]
for f in big:
    print("  WARNING, file over 50 MB (GitHub rejects files over 100 MB):", f)
print("\nNext: open README.md, then upload the folder to GitHub (see START_HERE.md).")
