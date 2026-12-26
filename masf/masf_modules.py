"""MASF-YOLO custom modules, reconstructed from Lu et al.,
"MASF-YOLO: An Improved YOLOv11 Network for Small Object Detection on Drone View".

Modules: MFAM (Multi-scale Feature Aggregation), IEMA (Improved Efficient Multi-scale
Attention), DASI (Dimension-Aware Selective Integration, from HCF-Net).

RECONSTRUCTION ASSUMPTIONS (paper is underspecified; documented for honesty):
- "DWConv" in the MFAM equations is read as depthwise conv + BN + SiLU (PKINet style),
  since PKINet [12] is cited as MFAM's basis and uses conv-bn-act.
- IEMA grouping factor = 16 (Fig 3 shows "Group=16"); base EMA structure follows
  Ouyang et al. 2023; the local branch is replaced by a 3x3 + 1x5 + 5x1 depthwise
  multi-scale branch plus an identity path (the paper's stated IEMA change).
- DASI follows the HCF-Net formulation: align low/high features to the current level,
  split channels into 4 partitions, per-partition sigmoid gate between low and high
  guided by the current feature, concat, residual, 3x3 tail.

Usage:
    from masf_modules import register_masf_modules
    register_masf_modules()          # call ONCE before YOLO("yolo11s-masf.yaml")
"""
import inspect
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import Conv


# ----------------------------------------------------------------------------- MFAM
class MFAM(nn.Module):
    """Multi-scale Feature Aggregation Module (Eqs 1-6, Fig 2).

    Y1=DW3(X) Y2=DW5(X) Y3=DW7x1(DW1x7(X)) Y4=DW9x1(DW1x9(X))
    Z = Y1+Y2+Y3+Y4+X ;  W = Conv1x1( Conv1x1(Z) + X )
    Channel-preserving by design; projects if c2 != c1.
    """

    def __init__(self, c1, c2=None):
        super().__init__()
        c2 = c1 if c2 is None else c2
        self.proj = nn.Identity() if c2 == c1 else Conv(c1, c2, 1)
        c = c2
        self.dw3 = self._dw(c, 3)
        self.dw5 = self._dw(c, 5)
        self.dw1x7 = self._dw(c, (1, 7))
        self.dw7x1 = self._dw(c, (7, 1))
        self.dw1x9 = self._dw(c, (1, 9))
        self.dw9x1 = self._dw(c, (9, 1))
        self.pw1 = Conv(c, c, 1)
        self.pw2 = Conv(c, c, 1)

    @staticmethod
    def _dw(c, k):
        pad = (k // 2) if isinstance(k, int) else (k[0] // 2, k[1] // 2)
        return nn.Sequential(
            nn.Conv2d(c, c, k, padding=pad, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )

    def forward(self, x):
        x = self.proj(x)
        y1 = self.dw3(x)
        y2 = self.dw5(x)
        y3 = self.dw7x1(self.dw1x7(x))
        y4 = self.dw9x1(self.dw1x9(x))
        z = y1 + y2 + y3 + y4 + x
        z = self.pw1(z)
        return self.pw2(z + x)


# ----------------------------------------------------------------------------- IEMA
class IEMA(nn.Module):
    """Improved Efficient Multi-scale Attention (Fig 3).

    EMA (Ouyang 2023) with the local branch replaced by a multi-scale depthwise
    block (3x3, 1x5, 5x1) plus identity. Channel-preserving; projects if c2 != c1.
    """

    def __init__(self, c1, c2=None, factor=16):
        super().__init__()
        c2 = c1 if c2 is None else c2
        self.proj = nn.Identity() if c2 == c1 else Conv(c1, c2, 1)
        c = c2
        # pick a group count that divides c (fallback down from `factor`)
        g_n = factor
        while c % g_n != 0 and g_n > 1:
            g_n -= 1
        self.groups = g_n
        gc = c // self.groups  # channels per group
        self.softmax = nn.Softmax(dim=-1)
        # NOTE: global/directional pooling done via .mean() in forward (ONNX-exportable;
        # mathematically identical to AdaptiveAvgPool over a full axis, no parameters).
        self.gn = nn.GroupNorm(gc, gc)
        self.conv1x1 = nn.Conv2d(gc, gc, 1)
        # multi-scale local branch (the IEMA change vs EMA's single 3x3)
        self.loc3 = nn.Conv2d(gc, gc, 3, padding=1, groups=gc)
        self.loc1x5 = nn.Conv2d(gc, gc, (1, 5), padding=(0, 2), groups=gc)
        self.loc5x1 = nn.Conv2d(gc, gc, (5, 1), padding=(2, 0), groups=gc)
        self.loc_fuse = nn.Conv2d(gc, gc, 1)

    def forward(self, x):
        x = self.proj(x)
        b, c, h, w = x.size()
        gx = x.reshape(b * self.groups, -1, h, w)
        x_h = gx.mean(dim=3, keepdim=True)                 # pool W -> (b*g, gc, h, 1)
        x_w = gx.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # pool H -> (b*g, gc, w, 1)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(gx * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        loc = self.loc3(gx) + self.loc1x5(gx) + self.loc5x1(gx) + gx
        x2 = self.loc_fuse(loc)
        gcp = c // self.groups
        x11 = self.softmax(x1.mean(dim=(2, 3), keepdim=True).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, gcp, -1)
        x21 = self.softmax(x2.mean(dim=(2, 3), keepdim=True).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, gcp, -1)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        return (gx * weights.sigmoid()).reshape(b, c, h, w)


# ----------------------------------------------------------------------------- DASI
class DASI(nn.Module):
    """Dimension-Aware Selective Integration (HCF-Net [17], Fig 4).

    YAML `from` order MUST be [low, current, high]:
      low  = shallower/higher-res skip, current = this level, high = deeper/lower-res.
    Aligns low & high to current's resolution, splits channels into 4 partitions,
    per-partition sigmoid gate between low and high guided by current, concat,
    residual with current, 3x3 tail. Output channels = c2.
    """

    def __init__(self, in_chs, c2):
        super().__init__()
        c_low, c_cur, c_high = in_chs
        self.low = Conv(c_low, c2, 1)
        self.cur = Conv(c_cur, c2, 1)
        self.high = Conv(c_high, c2, 1)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
        self.tail = Conv(c2, c2, 3)

    @staticmethod
    def _align(t, size):
        return t if t.shape[2:] == size else F.interpolate(t, size=size, mode="bilinear", align_corners=False)

    def forward(self, inputs):
        x_low, x_cur, x_high = inputs
        size = x_cur.shape[2:]
        low = self.low(self._align(x_low, size))
        high = self.high(self._align(x_high, size))
        cur = self.cur(x_cur)
        low4, cur4, high4 = low.chunk(4, 1), cur.chunk(4, 1), high.chunk(4, 1)
        out = []
        for l, c, hgh in zip(low4, cur4, high4):
            g = c.sigmoid()
            out.append(g * l + (1.0 - g) * hgh)
        out = torch.cat(out, dim=1)
        out = self.act(self.bn(out)) + cur
        return self.tail(out)


# ------------------------------------------------------------------------- P2Inject
class P2Inject(nn.Module):
    """High-resolution detail injection (the proposed contribution).

    Cheap alternative to a full stride-4 (P2) detection head: downsample the
    high-res backbone P2 feature to stride-8 with a depthwise-separable strided
    conv, then concat-fuse it into the P3 pathway. P3 predictions gain small-object
    detail without instantiating a stride-4 detection scale.

    YAML `from` order: [p2, p3]  (p2 = stride-4 backbone feature, p3 = stride-8 neck).
    Output channels = c2, at stride-8. ONNX-safe (DW conv + BN + SiLU + concat + 1x1).
    """

    def __init__(self, in_chs, c2):
        super().__init__()
        c_p2, c_p3 = in_chs
        self.down = nn.Sequential(
            nn.Conv2d(c_p2, c_p2, 3, stride=2, padding=1, groups=c_p2, bias=False),  # DW stride-2
            nn.BatchNorm2d(c_p2),
            nn.SiLU(),
            Conv(c_p2, c2, 1),  # pointwise -> c2
        )
        self.fuse = Conv(c2 + c_p3, c2, 1)

    def forward(self, inputs):
        p2, p3 = inputs
        d = self.down(p2)  # stride-4 -> stride-8
        if d.shape[2:] != p3.shape[2:]:  # guard against odd-dim off-by-one
            d = F.interpolate(d, size=p3.shape[2:], mode="nearest")
        return self.fuse(torch.cat([d, p3], dim=1))


# -------------------------------------------------------------------------- LiteFuse
class LiteFuse(nn.Module):
    """Lightweight depthwise-separable fusion for a cheap P2 detection branch.

    Concatenates its inputs (same resolution), reduces to c2 with a 1x1, then applies
    `n` depthwise-separable blocks. A low-cost replacement for a C3k2 at stride-4,
    used to restore stride-4 predictions without the full head's expense.

    YAML `from`: list of same-resolution features. Output channels = c2.
    ONNX-safe (concat + 1x1 + DW conv + BN + SiLU + pointwise).
    """

    def __init__(self, in_chs, c2, n=1):
        super().__init__()
        self.reduce = Conv(sum(in_chs), c2, 1)
        self.blocks = nn.Sequential(*[self._dwblock(c2) for _ in range(n)])

    @staticmethod
    def _dwblock(c):
        return nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),  # depthwise
            nn.BatchNorm2d(c),
            nn.SiLU(),
            Conv(c, c, 1),  # pointwise
        )

    def forward(self, inputs):
        x = torch.cat(inputs, dim=1) if isinstance(inputs, (list, tuple)) else inputs
        return self.blocks(self.reduce(x))


# ------------------------------------------------------------------- registration
def register_masf_modules():
    """Inject MFAM/IEMA/DASI/P2Inject into Ultralytics and patch parse_model to handle them.

    Source-rewrite adapts to the installed Ultralytics version automatically.
    Call once before constructing the model from the YAML.
    """
    import ultralytics.nn.tasks as T

    for cls in (MFAM, IEMA, DASI, P2Inject, LiteFuse):
        setattr(T, cls.__name__, cls)

    if getattr(T.parse_model, "_masf_patched", False):
        return

    src = inspect.getsource(T.parse_model)
    # 1) add MFAM & IEMA to base_modules ONLY (not repeat_modules, which shares the
    #    same closing line) -> anchor on the text that follows base_modules uniquely.
    marker = "            A2C2f,\n        }\n    )\n    repeat_modules"
    assert marker in src, "parse_model layout changed; update MASF registration marker."
    src = src.replace(
        marker,
        "            A2C2f,\n            MFAM,\n            IEMA,\n        }\n    )\n    repeat_modules",
    )
    # 2) add a DASI branch (multi-input) just before the final `else`
    else_marker = "        else:\n            c2 = ch[f]"
    assert else_marker in src, "parse_model layout changed; update MASF DASI marker."
    dasi_branch = (
        "        elif m in (DASI, P2Inject, LiteFuse):\n"
        "            c2 = make_divisible(min(args[0], max_channels) * width, 8)\n"
        "            args = [[ch[x] for x in f], c2]\n"
        "        else:\n"
        "            c2 = ch[f]"
    )
    src = src.replace(else_marker, dasi_branch)

    # exec the patched source in the tasks module namespace so it sees all globals
    ns = T.__dict__
    exec(compile(src, T.__file__, "exec"), ns)
    ns["parse_model"]._masf_patched = True
    T.parse_model = ns["parse_model"]