"""Latency + compute profiling for YOLOv11-s baseline and reconstructed MASF-YOLO-s.

Produces, for the paper's efficiency/Pareto analysis:
  1. GPU batch-1 latency (median + mean +/- std, FPS) on the local CUDA device.
  2. CPU-ONNX batch-1 latency (deployment-relevant proxy).
  3. MASF per-layer compute breakdown by module type and by resolution (stride).

All numbers are measured, never assumed. GPU latency is architecture-determined,
so seed-0 weights are sufficient (all seeds share the same graph).

Usage:
    MKL_THREADING_LAYER=GNU python profile_masf.py
"""
import copy
import os
import statistics
import time

import numpy as np
import torch

from masf_modules import register_masf_modules

register_masf_modules()  # must precede any load/build of the custom architecture

from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

ROOT = "/media/liukun/Shield/VisDrone/datasets/VisDrone_Dataset"
BASELINE_PT = f"{ROOT}/runs/yolo11s_scratch_s0/weights/best.pt"
MASF_PT = f"{ROOT}/runs/masf_yolo_s0/weights/best.pt"
RESULTS = f"{ROOT}/runs/profiling_results.md"
IMG = 640


# --------------------------------------------------------------------- GPU latency
def measure_latency(model, device, imgsz=IMG, warmup=30, iters=200):
    model = model.fuse().eval().to(device)
    x = torch.randn(1, 3, imgsz, imgsz, device=device)
    cuda = device.type == "cuda"
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if cuda:
            torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if cuda:
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median": statistics.median(ts),
        "mean": statistics.mean(ts),
        "std": statistics.pstdev(ts),
        "fps": 1000.0 / statistics.median(ts),
    }


# ----------------------------------------------------------------- CPU-ONNX latency
def measure_onnx_cpu(yolo, imgsz=IMG, warmup=5, iters=50):
    path = yolo.export(format="onnx", imgsz=imgsz, opset=17, simplify=False, verbose=False)
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.randn(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {name: x})
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median": statistics.median(ts),
        "mean": statistics.mean(ts),
        "std": statistics.pstdev(ts),
        "fps": 1000.0 / statistics.median(ts),
        "path": path,
    }


# --------------------------------------------------------------- per-layer profiling
def per_layer(model, imgsz=IMG):
    import thop

    model = model.fuse().eval()
    x = torch.zeros(1, 3, imgsz, imgsz)
    y, rows = [], []
    for layer in model.model:
        f = layer.f
        inp = x if f == -1 else (y[f] if isinstance(f, int) else [x if j == -1 else y[j] for j in f])
        try:
            fl = thop.profile(copy.deepcopy(layer), inputs=(inp,), verbose=False)[0] * 2 / 1e9
        except Exception:
            fl = 0.0
        out = layer(inp)
        res = tuple(out.shape[-2:]) if torch.is_tensor(out) else None
        stride = (imgsz // res[0]) if res else None
        rows.append({"i": layer.i, "type": layer.type.split(".")[-1], "gflops": fl, "stride": stride})
        x = out
        y.append(out if layer.i in model.save else None)
    return rows


def summarize_profile(rows):
    from collections import defaultdict

    total = sum(r["gflops"] for r in rows)
    byt, bys = defaultdict(float), defaultdict(float)
    for r in rows:
        k = r["type"] if r["type"] in {"MFAM", "IEMA", "DASI"} else "other (conv/neck/head)"
        byt[k] += r["gflops"]
        if r["stride"] in (4, 8, 16, 32):
            bys[r["stride"]] += r["gflops"]
    return total, dict(byt), dict(bys)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lines = []
    lines.append("# Latency & Compute Profiling")
    lines.append(f"_device={device.type}, imgsz={IMG}, batch=1, FP32, fused; cpu_cores={os.cpu_count()}_\n")

    results = {}
    for tag, pt in [("YOLOv11-s (baseline)", BASELINE_PT), ("MASF-YOLO-s", MASF_PT)]:
        yolo = YOLO(pt)
        params = sum(p.numel() for p in yolo.model.parameters()) / 1e6
        gflops = get_flops(yolo.model, imgsz=IMG)
        gpu = measure_latency(yolo.model, device)
        cpu = measure_onnx_cpu(YOLO(pt))  # fresh handle for export
        results[tag] = dict(params=params, gflops=gflops, gpu=gpu, cpu=cpu)

    lines.append("## Accuracy-independent efficiency (per model)\n")
    lines.append("| Model | Params (M) | GFLOPs | GPU b1 median (ms) | GPU FPS | CPU-ONNX median (ms) |")
    lines.append("|---|---|---|---|---|---|")
    for tag, r in results.items():
        lines.append(
            f"| {tag} | {r['params']:.2f} | {r['gflops']:.1f} | "
            f"{r['gpu']['median']:.2f} (mean {r['gpu']['mean']:.2f}+/-{r['gpu']['std']:.2f}) | "
            f"{r['gpu']['fps']:.0f} | {r['cpu']['median']:.1f} |"
        )

    # MASF compute breakdown
    rows = per_layer(YOLO(MASF_PT).model)
    total, byt, bys = summarize_profile(rows)
    lines.append("\n## MASF-YOLO-s compute breakdown\n")
    lines.append(f"per-layer sum = {total:.2f} GFLOPs (sanity vs get_flops)\n")
    lines.append("By module type:")
    for k, v in sorted(byt.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {k}: {v:.2f} GFLOPs ({100*v/total:.1f}%)")
    lines.append("\nBy output resolution (stride):")
    for s in (4, 8, 16, 32):
        v = bys.get(s, 0.0)
        lines.append(f"- stride-{s} ({IMG//s}px): {v:.2f} GFLOPs ({100*v/total:.1f}%)")
    hi = bys.get(4, 0) + bys.get(8, 0)
    lines.append(f"- high-res (stride-4+8): {100*hi/total:.1f}% of compute")

    text = "\n".join(lines) + "\n"
    with open(RESULTS, "a") as fh:
        fh.write("\n" + text)
    print(text)
    print(f"[written to] {RESULTS}")


if __name__ == "__main__":
    main()