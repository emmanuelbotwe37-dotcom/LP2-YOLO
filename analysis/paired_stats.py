#!/usr/bin/env python3
"""Recompute the summary statistics of the paper from the per-seed results.

Per-seed values are re-validated best.pt checkpoints (Ultralytics 8.4.21, batch 12, 640 x 640),
as printed by revkit/rev_eval.py (see results/). Means are reported with the sample standard
deviation (n - 1). Paired differences use the same seed. Equivalence uses two one-sided t-tests
(TOST) at alpha = 0.05, i.e. a 90% confidence interval, with n = 3 seeds.

    python analysis/paired_stats.py
"""
import math
import statistics as st

T = 2.919986  # one-sided 95% t quantile, 2 degrees of freedom
TOL = 0.01    # equivalence tolerance in mAP

# VisDrone2019-DET: (mAP@0.5, mAP@0.5:0.95) for seeds 0, 1, 2
VAL = {
    "YOLOv11-s":        [(0.3713, 0.2177), (0.3729, 0.2190), (0.3731, 0.2192)],
    "MASF-YOLO-s":      [(0.4257, 0.2583), (0.4221, 0.2557), (0.4213, 0.2552)],
    "LP2-YOLO":         [(0.4182, 0.2517), (0.4244, 0.2557), (0.4262, 0.2574)],
    "LP2-YOLO-lite":    [(0.4047, 0.2429), (0.4037, 0.2431), (0.4059, 0.2436)],
    "Injection only":   [(0.3911, 0.2324), (0.3914, 0.2314), (0.3946, 0.2341)],
    "Stride-8 control": [(0.4082, 0.2446), (0.4064, 0.2416), (0.4103, 0.2446)],
}
TEST = {
    "YOLOv11-s":     [(0.3042, 0.1731), (0.3038, 0.1712), (0.3085, 0.1747)],
    "MASF-YOLO-s":   [(0.3436, 0.1982), (0.3489, 0.2018), (0.3468, 0.1996)],
    "LP2-YOLO":      [(0.3442, 0.1985), (0.3477, 0.2011), (0.3481, 0.2000)],
    "LP2-YOLO-lite": [(0.3365, 0.1916), (0.3379, 0.1928), (0.3356, 0.1917)],
}
# UAVDT (3,063 evaluation images): AP@0.5 per class for seeds 0, 1, 2
UAVDT = {
    "YOLOv11-s":     {"car": [.6898, .6672, .6717], "truck": [.0435, .0739, .0612], "bus": [.2147, .2752, .2150]},
    "MASF-YOLO-s":   {"car": [.7096, .7013, .6939], "truck": [.0360, .0637, .0311], "bus": [.1341, .1459, .3073]},
    "LP2-YOLO":      {"car": [.6645, .7094, .6873], "truck": [.0411, .0355, .0404], "bus": [.2341, .3784, .2145]},
    "LP2-YOLO-lite": {"car": [.7078, .6950, .6862], "truck": [.0665, .0652, .0562], "bus": [.2732, .2854, .1810]},
}
UAVDT_MAP = {"YOLOv11-s": [0.3160, 0.3388, 0.3159], "MASF-YOLO-s": [0.2932, 0.3036, 0.3441],
             "LP2-YOLO": [0.3132, 0.3745, 0.3141], "LP2-YOLO-lite": [0.3492, 0.3485, 0.3078]}


def ms(x):
    return f"{st.mean(x):.4f} +/- {st.stdev(x):.4f}"


def col(rows, i):
    return [r[i] for r in rows]


def paired(x, y, label, test_eq=False):
    d = [a - b for a, b in zip(x, y)]
    m, s = st.mean(d), st.stdev(d)
    hw = T * s / math.sqrt(len(d))
    lo, hi = m - hw, m + hw
    line = (f"  {label:34s} per seed {', '.join(f'{v:+.4f}' for v in d)} | mean {m:+.4f} SD {s:.4f} "
            f"| 90% CI [{lo:+.4f}, {hi:+.4f}]")
    if test_eq:
        line += f" | equivalent within +/-{TOL}: {'yes' if (lo > -TOL and hi < TOL) else 'not established'}"
    print(line)


print("VisDrone2019 val (mean +/- sample SD over seeds 0-2)")
for k, v in VAL.items():
    line = f"  {k:17s} mAP@0.5 {ms(col(v, 0))}   mAP@0.5:0.95 {ms(col(v, 1))}"
    if k in TEST:
        line += f"   test-dev mAP@0.5 {ms(col(TEST[k], 0))}"
    print(line)

print("\nPaired differences (same seed)")
L, M = VAL["LP2-YOLO"], VAL["MASF-YOLO-s"]
paired(col(L, 0), col(M, 0), "LP2 - MASF, val mAP@0.5", test_eq=True)
paired(col(L, 1), col(M, 1), "LP2 - MASF, val mAP@0.5:0.95", test_eq=True)
paired(col(TEST["LP2-YOLO"], 0), col(TEST["MASF-YOLO-s"], 0), "LP2 - MASF, test-dev mAP@0.5", test_eq=True)
paired(col(TEST["LP2-YOLO"], 1), col(TEST["MASF-YOLO-s"], 1), "LP2 - MASF, test-dev mAP@0.5:0.95", test_eq=True)
paired(col(VAL["Stride-8 control"], 0), col(L, 0), "Control - LP2, val mAP@0.5")
paired(col(VAL["Injection only"], 0), col(VAL["YOLOv11-s"], 0), "Injection - base, val mAP@0.5")
paired(col(M, 0), col(VAL["YOLOv11-s"], 0), "MASF - base, val mAP@0.5")

print("\nNoise threshold of Rule (3) (pooled sample SD of MASF-YOLO-s and LP2-YOLO)")
for i, name in ((0, "mAP@0.5"), (1, "mAP@0.5:0.95")):
    sig = math.sqrt(0.5 * (st.stdev(col(M, i)) ** 2 + st.stdev(col(L, i)) ** 2))
    print(f"  {name:13s} sigma-hat {sig:.4f}   2 x sigma-hat {2 * sig:.4f}")

print("\nUAVDT (3,063 evaluation images; AP@0.5)")
for k, v in UAVDT_MAP.items():
    cls = "  ".join(f"{c} {ms(x)} (range {max(x) - min(x):.3f})" for c, x in UAVDT[k].items())
    print(f"  {k:14s} mAP@0.5 {ms(v)}  |  {cls}")
means = [st.mean(v) for v in UAVDT_MAP.values()]
print(f"  largest difference between models {max(means) - min(means):.3f}; "
      f"largest range within one model {max(max(v) - min(v) for v in UAVDT_MAP.values()):.3f}")
