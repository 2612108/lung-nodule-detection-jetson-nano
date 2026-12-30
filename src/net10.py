"""Bài 10: public MONAI RetinaNet rewritten for TensorRT 8.2 (same weights, same math)."""
import torch, torch.nn as nn
from monai.networks.nets import resnet
from monai.apps.detection.networks.retinanet_network import resnet_fpn_feature_extractor, RetinaNet
W = "/data/de_tai_ct_bung/weights/models/model.pt"
class GN(nn.Module):
    """GroupNorm from plain mean / mul ops, computed as 2-pass mean to keep FP16 in range."""
    def __init__(s, g):
        super().__init__(); s.g, s.eps = g.num_groups, g.eps; s.w = nn.Parameter(g.weight.data.view(1, -1, 1, 1, 1).clone()); s.b = nn.Parameter(g.bias.data.view(1, -1, 1, 1, 1).clone())
    def forward(s, x):
        B, C, H, W_, D = [int(v) for v in x.shape]; y = x.reshape(B, s.g, C // s.g * H, W_, D); m = y.mean((2, 3, 4), keepdim=True); d = y - m
        v = (d * d).mean((2, 3, 4), keepdim=True); return (d / torch.sqrt(v + s.eps)).reshape(B, C, H, W_, D) * s.w + s.b
def swap(m):
    for n, c in m.named_children():
        if isinstance(c, nn.GroupNorm): setattr(m, n, GN(c))
        else: swap(c)
def net():
    b = resnet.resnet50(spatial_dims=3, n_input_channels=1, conv1_t_stride=[2, 2, 1], conv1_t_size=[7, 7, 7]); f = resnet_fpn_feature_extractor(b, 3, False, [1, 2], None)
    n = RetinaNet(spatial_dims=3, num_classes=1, num_anchors=3, feature_extractor=f, size_divisible=[16, 16, 8], use_list_output=True); s = torch.load(W, map_location="cpu", weights_only=True); n.load_state_dict(s.get("model", s)); return n.eval()
class Flat(nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, x): return tuple(s.n(x))
