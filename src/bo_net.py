# RetinaNet 3D (ResNet-50, layers 1-2, FPN) in plain PyTorch; runs on Python 3.6 / torch 1.10; loads the public MONAI weights by name.
import torch, torch.nn as nn, torch.nn.functional as F
C3 = nn.Conv3d
class Bott(nn.Module):
    def __init__(s, i, p, st=1, ds=False):
        super().__init__(); o = p * 4
        s.conv1, s.bn1 = C3(i, p, 1, bias=False), nn.BatchNorm3d(p); s.conv2, s.bn2 = C3(p, p, 3, st, 1, bias=False), nn.BatchNorm3d(p); s.conv3, s.bn3 = C3(p, o, 1, bias=False), nn.BatchNorm3d(o)
        s.downsample = nn.Sequential(C3(i, o, 1, st), nn.BatchNorm3d(o)) if ds else None
    def forward(s, x):
        y = F.relu(s.bn1(s.conv1(x)), True); y = F.relu(s.bn2(s.conv2(y)), True); y = s.bn3(s.conv3(y)); return F.relu(y + (x if s.downsample is None else s.downsample(x)), True)
class Body(nn.Module):
    def __init__(s):
        super().__init__(); s.conv1, s.bn1 = C3(1, 64, 7, (2, 2, 1), 3, bias=False), nn.BatchNorm3d(64); s.maxpool = nn.MaxPool3d(3, 2, 1)
        s.layer1 = nn.Sequential(Bott(64, 64, 1, True), Bott(256, 64), Bott(256, 64)); s.layer2 = nn.Sequential(Bott(256, 128, 2, True), *[Bott(512, 128) for _ in range(3)])
    def forward(s, x): a = s.layer1(s.maxpool(F.relu(s.bn1(s.conv1(x)), True))); return a, s.layer2(a)
class FPN(nn.Module):
    def __init__(s, w): super().__init__(); s.inner_blocks = nn.ModuleList([C3(256, w, 1), C3(512, w, 1)]); s.layer_blocks = nn.ModuleList([C3(w, w, 3, padding=1), C3(w, w, 3, padding=1)])
    def forward(s, a, b):
        t = s.inner_blocks[1](b); p1 = s.layer_blocks[1](t); p0 = s.layer_blocks[0](s.inner_blocks[0](a) + F.interpolate(t, size=a.shape[2:], mode="nearest")); return [p0, p1, p1[:, :, ::2, ::2, ::2]]
class FE(nn.Module):
    def __init__(s, w): super().__init__(); s.body = Body(); s.fpn = FPN(w)
    def forward(s, x): return s.fpn(*s.body(x))
class Head(nn.Module):
    def __init__(s, w, n, name, out):
        super().__init__(); L = []
        for _ in range(n): L += [C3(w, w, 3, padding=1), nn.GroupNorm(8, w), nn.ReLU(True)]
        s.conv = nn.Sequential(*L); setattr(s, name, C3(w, out, 3, padding=1)); s.nm = name
    def forward(s, x): return getattr(s, s.nm)(s.conv(x))
class Net(nn.Module):
    def __init__(s, w=256, n=4): super().__init__(); s.feature_extractor = FE(w); s.classification_head = Head(w, n, "cls_logits", 3); s.regression_head = Head(w, n, "bbox_reg", 18)
    def forward(s, x, thr=None):
        """thr: logit threshold; the regression head runs only on levels that hold a candidate above it (same boxes, less work)."""
        f = s.feature_extractor(x); c = [s.classification_head(q) for q in f]; return c, [s.regression_head(q) if thr is None or bool((k > thr).any()) else None for q, k in zip(f, c)]
