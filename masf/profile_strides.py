#!/usr/bin/env python3
"""Per-layer FLOP attribution by output stride for MASF-YOLO-s (paper Fig. 1b).

Part A reproduces the paper's original attribution: per-layer FLOPs summed
for layers whose output is a single feature map at stride 4/8/16/32, as a
share of the per-layer total. It also lists every layer that attribution
left out, which is where the "missing" share of Fig. 1(b) comes from.

Part B is the complete attribution: the Detect head is split across its four
levels by the stride of each level's input, stride-2 layers get their own
bucket, and the shares sum to 100%.

Usage (RTX 3060 machine):
    source ~/martin/VisDrone/.venv311/bin/activate
    python profile_strides.py --masf-dir ~/martin/VisDrone/masf --cfg yolo11s-masf.yaml
"""
import argparse
import copy
import sys
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--masf-dir", required=True, help="folder that contains masf_modules.py")
ap.add_argument("--cfg", default="yolo11s-masf.yaml",
                help="model YAML or a trained .pt; a bare name is looked up in --masf-dir")
ap.add_argument("--nc", type=int, default=None,
                help="override the YAML's class count (VisDrone = 10); ignored for .pt")
ap.add_argument("--imgsz", type=int, default=640)
args = ap.parse_args()

masf_dir = Path(args.masf_dir).expanduser().resolve()
if not (masf_dir / "masf_modules.py").exists():
    sys.exit(f"masf_modules.py not found in {masf_dir}")
sys.path.insert(0, str(masf_dir))

import torch  # noqa: E402
import thop  # noqa: E402
from masf_modules import register_masf_modules  # noqa: E402

register_masf_modules()  # must run before any model is built
from ultralytics import YOLO  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils.torch_utils import get_flops  # noqa: E402

cfg = Path(args.cfg).expanduser()
if not cfg.exists():
    cfg = masf_dir / args.cfg
if not cfg.exists():
    sys.exit(f"model file not found: {args.cfg}")

if cfg.suffix == ".pt":
    model = YOLO(str(cfg)).model
else:
    model = DetectionModel(str(cfg), nc=args.nc, verbose=False)
model = model.float().fuse().eval()
IMG = args.imgsz


def clone(inp):
    """Fresh copy of a layer input (Detect edits its input list in place)."""
    return [t.clone() for t in inp] if isinstance(inp, list) else inp.clone()


def gflops(module, inp):
    try:
        return thop.profile(copy.deepcopy(module), inputs=(clone(inp),), verbose=False)[0] * 2 / 1e9
    except Exception as e:  # report instead of silently counting zero
        print(f"  [warn] could not profile {type(module).__name__}: {e}")
        return 0.0


rows, det_levels = [], []
x = torch.zeros(1, 3, IMG, IMG)
y = []
with torch.no_grad():
    for layer in model.model:
        f = layer.f
        inp = x if f == -1 else (y[f] if isinstance(f, int) else [x if j == -1 else y[j] for j in f])
        fl = gflops(layer, inp)
        out = layer(clone(inp))
        res = tuple(out.shape[-2:]) if torch.is_tensor(out) else None
        stride = IMG // res[0] if res else None
        typ = layer.type.split(".")[-1]
        rows.append({"i": layer.i, "type": typ, "gflops": fl, "stride": stride})
        # Detect-style head: list input, per-level cv2/cv3 branches
        if res is None and isinstance(inp, list) and hasattr(layer, "cv2") and hasattr(layer, "cv3"):
            for k, xi in enumerate(inp):
                g = gflops(layer.cv2[k], xi) + gflops(layer.cv3[k], xi)
                det_levels.append({"level": k, "stride": IMG // xi.shape[-2], "gflops": g, "head": fl})
        x = out
        y.append(out if layer.i in model.save else None)

total = sum(r["gflops"] for r in rows)
try:
    ref = get_flops(model, imgsz=IMG)
except Exception:
    ref = float("nan")
nc = getattr(model, "nc", "?")
print(f"\nmodel: {cfg.name}   nc={nc}   imgsz={IMG}")
print(f"[check] per-layer sum = {total:.2f} GFLOPs   get_flops = {ref:.2f}   (paper: 39.02 / 39.07)")

# ---------------------------------------------------------------- Part A
print("\nA. ORIGINAL ATTRIBUTION (as in the paper's Fig. 1b)")
bys = defaultdict(float)
for r in rows:
    if r["stride"] in (4, 8, 16, 32):
        bys[r["stride"]] += r["gflops"]
for s in (4, 8, 16, 32):
    print(f"  stride-{s:<2d} ({IMG // s:>3d}px)  {bys[s]:6.2f} GFLOPs  ({100 * bys[s] / total:4.1f}%)")
assigned = sum(bys.values())
print(f"  assigned total        {assigned:6.2f} GFLOPs  ({100 * assigned / total:4.1f}%)")
print(f"  NOT assigned          {total - assigned:6.2f} GFLOPs  ({100 * (total - assigned) / total:4.1f}%)")
print("  layers left out of the four stride bars:")
for r in rows:
    if r["stride"] not in (4, 8, 16, 32) and r["gflops"] > 0:
        why = "list output (detection head)" if r["stride"] is None else f"output at stride {r['stride']}"
        print(f"    layer {r['i']:>2d}  {r['type']:<14s} {r['gflops']:6.2f} GFLOPs "
              f"({100 * r['gflops'] / total:4.1f}%)  {why}")

# ---------------------------------------------------------------- Part B
print("\nB. COMPLETE ATTRIBUTION (detection head split by level)")
full = defaultdict(float)
for r in rows:
    if r["stride"] is not None:
        full[r["stride"]] += r["gflops"]
head_rest = 0.0
if det_levels:
    head_total = det_levels[0]["head"]
    for d in det_levels:
        full[d["stride"]] += d["gflops"]
    head_rest = head_total - sum(d["gflops"] for d in det_levels)
    print("  detection head per level:")
    for d in det_levels:
        print(f"    level {d['level']} (stride-{d['stride']:<2d})  {d['gflops']:6.2f} GFLOPs "
              f"({100 * d['gflops'] / total:4.1f}%)")
    print(f"    head remainder (DFL/decode)  {head_rest:6.2f} GFLOPs ({100 * head_rest / total:4.1f}%)")
other_list = sum(r["gflops"] for r in rows if r["stride"] is None) - (
    det_levels[0]["head"] if det_levels else 0.0)
print("  by stride:")
for s in sorted(full):
    print(f"    stride-{s:<2d} ({IMG // s:>3d}px)  {full[s]:6.2f} GFLOPs  ({100 * full[s] / total:4.1f}%)")
if head_rest:
    print(f"    head remainder        {head_rest:6.2f} GFLOPs  ({100 * head_rest / total:4.1f}%)")
if abs(other_list) > 1e-6:
    print(f"    other list-output     {other_list:6.2f} GFLOPs  ({100 * other_list / total:4.1f}%)")
grand = sum(full.values()) + head_rest + other_list
print(f"    sum                   {grand:6.2f} GFLOPs  ({100 * grand / total:4.1f}%)")
