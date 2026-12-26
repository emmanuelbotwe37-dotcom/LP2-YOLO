# LP2-YOLO: Compute-Aware Small-Object Detection in UAV Imagery

Code, model configurations, training arguments, and measurement scripts for the paper

> **LP2-YOLO: Compute-Aware Small-Object Detection in UAV Imagery via Redundancy Removal and a Lightweight P2 Head**
> Botwe Emmanuel Martin Kwaku, Shurui Fan, Joshua Edem Agomor, Muhammad Faizan Saleem.
> 10th International Conference on Image and Graphics Processing (ICIGP 2027).

The paper reproduces MASF-YOLO from scratch under a protocol matched to a YOLOv11-s baseline, profiles
its compute, and shows that its DASI fusion module (13.5% of FLOPs in our reconstruction) can be removed
without a detectable change in accuracy. LP2-YOLO is the detector without DASI; LP2-YOLO-lite also replaces
the full stride-4 branch with a lightweight one.

## Contents

| Folder | What it holds |
| --- | --- |
| `masf/` | Custom modules (`masf_modules.py`), model YAMLs, the size-stratified AP script (`size_analysis.py`), and the FLOP-attribution script for Fig. 1 (`profile_strides.py`) |
| `runs/visdrone/`, `runs/uavdt/` | `args.yaml` (every training argument) and `results.csv` (training curves) for each run and seed |
| `data/` | Dataset YAMLs and the list of the 3,063 UAVDT evaluation images |
| `masf/train_*.py`, `masf/uavdt2yolo.py`, `masf/profile_masf.py` | Original training scripts, UAVDT conversion (every fifth frame), layer-wise FLOP profiler |
| `revkit/` | Scripts for the revision measurements: per-seed evaluation, FLOP recount, latency timing, stride-8 control, paired size analysis |
| `results/` | Raw outputs of those scripts |
| `analysis/paired_stats.py` | Recomputes the means, standard deviations, paired differences, and equivalence intervals reported in the paper |
| `figures/make_figs.py` | Regenerates Fig. 1 and Fig. 3 |
| `train.py` | Trains any configuration with the exact arguments of a paper run |

Datasets and trained weights are not stored in this repository.

## Models

| Model | Config | Params | GFLOPs |
| --- | --- | --- | --- |
| YOLOv11-s (baseline) | Ultralytics `yolo11s.yaml` | 9.42M | 21.3 |
| MASF-YOLO-s (our reconstruction) | `masf/yolo11s-masf.yaml` | 11.46M | 39.1 |
| LP2-YOLO | `masf/yolo11s-masf-nodasi.yaml` | 10.48M | 34.0 |
| LP2-YOLO-lite | `masf/yolo11s-ours-v2.yaml` | 10.30M | 30.8 |
| Injection only | `masf/yolo11s-ours.yaml` | 10.38M | 27.3 |
| Stride-8 control | `masf/yolo11s-lp2-s8.yaml` | 10.48M | 30.7 |

Run names in `runs/` map to models as follows: `yolo11s_scratch` = YOLOv11-s, `masf_yolo` = MASF-YOLO-s,
`masf_nodasi` = LP2-YOLO, `ours_v2_yolo` = LP2-YOLO-lite, `ours_yolo` = injection only, `lp2_s8` = stride-8
control. UAVDT runs: `uavdt_base`, `uavdt_masf`, `uavdt_lp2`, `uavdt_lp2lite`.

The stride-8 control is LP2-YOLO with every layer unchanged, except that the output of its stride-4 branch is
average-pooled 2×2 before the detection head. `revkit/make_s8_yaml.py` builds it from the LP2-YOLO YAML.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision            # CUDA build that matches your GPU
pip install ultralytics==8.4.21 thop onnx onnxruntime==1.31.0 pycocotools pyyaml pandas matplotlib
```

All runs in the paper were trained with Ultralytics 8.4.21. Latency was measured with PyTorch 2.14.1+cu126
and ONNX Runtime 1.31.0.

## Data

- **VisDrone2019-DET**: official split (6,471 train, 548 val, 1,610 test-dev images), ten categories,
  "ignored regions" and "others" excluded, converted to YOLO format. `data/visdrone.yaml` shows the layout we used.
- **UAVDT**: official M_attr sequence split, every fifth frame of the 30 fps videos: 4,840 training images
  (30 sequences) and 3,063 evaluation images (19 of the 20 test sequences; M0701 was missing from the converted
  copy used in our runs). `data/val_no_M0701.txt` lists the evaluation images.

Edit the `path:` entries in the dataset YAMLs to point to your copies.

## Training

All models are trained from scratch: SGD (learning rate 0.01, momentum 0.937), cosine schedule, 100 epochs,
batch 12, 640 × 640 input, seeds 0, 1, and 2. The complete argument list of every run is in its `args.yaml`.
`train.py` reuses it:

```bash
python train.py --like runs/visdrone/masf_nodasi_s0/args.yaml --data data/visdrone.yaml --seed 0
```

The baseline, MASF-YOLO-s, LP2-YOLO, LP2-YOLO-lite, and injection-only seed 0 were trained on an RTX 5090D;
injection-only seeds 1 and 2 and the stride-8 control on an RTX 3060, with the same Ultralytics version and
settings.

## Measurement protocols

The scripts in `revkit/` read trained checkpoints from `<VD_ROOT>/runs/<run>_s<seed>/weights/best.pt`. Set
`VD_ROOT`, `UAVDT_ROOT`, and `MASF_DIR` (this repository's `masf/` folder) before running them.

**FLOPs.** Twice the multiply-accumulates counted by thop (as in Ultralytics) for one 640 × 640 RGB image at
batch size 1, after Conv–BN fusion, with a 10-class head. `python revkit/rev_eval.py flops` also reports the
counts unfused, with an 80-class head, and with PyTorch's operator-level counter (38.9 to 40.3 GFLOPs for our
MASF-YOLO-s reconstruction under every convention, against 44.3 reported for the original).
`python masf/profile_strides.py --masf-dir masf --cfg yolo11s-masf.yaml` gives the per-layer attribution of Fig. 1.

**Latency** (`python revkit/rev_eval.py timing`). Batch-1 forward pass at 640 × 640, including box decoding
and excluding image preprocessing, host-to-device transfer, and NMS.
GPU: NVIDIA RTX 3060, fused PyTorch model, FP32 tensors with default cuDNN settings, CUDA-synchronized, median
of 200 runs after warm-up. CPU: Intel Core i9-9900, ONNX Runtime with eight intra-op threads, median of 50 runs.
Ten repeats with the models interleaved; mean ± SD over repeats.

**Accuracy.** `python revkit/rev_eval.py perseed` re-validates every checkpoint (batch 12, 640 × 640) on val and
test-dev. `python revkit/rev_eval.py uavdt` reports per-class UAVDT AP.

**Size-stratified AP.** `revkit/step3_size.sh` runs `masf/size_analysis.py` (pycocotools, IoU 0.50:0.95,
maxDets = 300, predictions at confidence 0.001) on all checkpoints. Object areas are in original image pixels;
bins are < 16², 16²–32², 32²–64², and > 64² px². `revkit/rev_size.py` computes the paired per-bin differences.

**Statistics.** `python analysis/paired_stats.py` recomputes the means (sample SD, n − 1), the paired
same-seed differences, and the two one-sided tests (α = 0.05, 90% confidence intervals, tolerance ±0.01 mAP).

## Main results (VisDrone2019, three seeds)

| Model | Val mAP@0.5 | Val mAP@0.5:0.95 | Test-dev mAP@0.5 | Params | GFLOPs | GPU (ms) | CPU (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YOLOv11-s | 0.3724 ± 0.0010 | 0.2186 ± 0.0008 | 0.3055 ± 0.0026 | 9.42M | 21.3 | 5.63 ± 0.04 | 44.8 ± 0.1 |
| MASF-YOLO-s (reproduced) | 0.4230 ± 0.0023 | 0.2564 ± 0.0017 | 0.3464 ± 0.0027 | 11.46M | 39.1 | 17.87 ± 0.03 | 149.5 ± 0.1 |
| **LP2-YOLO** | 0.4229 ± 0.0042 | 0.2549 ± 0.0029 | 0.3467 ± 0.0021 | 10.48M | 34.0 | 16.55 ± 0.03 | 141.0 ± 0.1 |
| LP2-YOLO-lite | 0.4048 ± 0.0011 | 0.2432 ± 0.0004 | 0.3367 ± 0.0012 | 10.30M | 30.8 | 14.75 ± 0.03 | 119.2 ± 0.1 |

## License

This code builds on [Ultralytics](https://github.com/ultralytics/ultralytics) and is released under the same
license, AGPL-3.0 (see `LICENSE`).

## Citation

```bibtex
@inproceedings{botwe2027lp2yolo,
  title     = {LP2-YOLO: Compute-Aware Small-Object Detection in UAV Imagery via Redundancy Removal and a Lightweight P2 Head},
  author    = {Botwe, Emmanuel Martin Kwaku and Fan, Shurui and Agomor, Joshua Edem and Saleem, Muhammad Faizan},
  booktitle = {Proceedings of the 10th International Conference on Image and Graphics Processing (ICIGP)},
  year      = {2027}
}
```
