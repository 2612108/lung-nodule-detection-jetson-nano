# Bài 10: whole-scan nodule detection in small tiles. One file for the board (Python 3.6, torch 1.10) and the workstation.
import os, time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy import ndimage as ni
from bo_net import Net
SP = (0.703125, 0.703125, 1.25); ANC = torch.tensor([[6., 8, 4], [8, 6, 5], [10, 10, 6]]); THR = .02; LT = math.log(THR / (1 - THR)); CLIP = math.log(1000. / 16)
def sync(): torch.cuda.synchronize()   # keeps the queued work short: the board kills long unsynchronised queues
# ---------- 3x3x3 convolution as one 2D convolution over three neighbouring slices; slices are the batch (D, C, H, W)
def tri(y): z = F.pad(y, (0, 0, 0, 0, 0, 0, 1, 1)); return torch.cat([z[:-2], z[1:-1], z[2:]], 1)
class C2(nn.Module):
    def __init__(s, c): super().__init__(); s.w = nn.Parameter(c.weight.data.permute(0, 4, 1, 2, 3).reshape(c.out_channels, -1, 3, 3).contiguous()); s.b = None if c.bias is None else nn.Parameter(c.bias.data.clone())
    def forward(s, y): o = F.conv2d(tri(y), s.w, s.b, padding=1); sync(); return o
class C3as2(nn.Module):   # same, for a (1, C, H, W, D) tensor
    def __init__(s, c): super().__init__(); s.c = C2(c)
    def forward(s, x): return s.c(x[0].permute(3, 0, 1, 2).contiguous()).permute(1, 2, 3, 0)[None].contiguous()
def gn2(y, g, fix=None):   # GroupNorm in FP32; statistics of the whole tile, or fixed (mean, variance) per group measured in large windows
    D, C, H, W = y.shape; f = y.float().view(D, g.num_groups, -1, H, W); m = f.mean((0, 2, 3, 4), keepdim=True) if fix is None else fix[0].view(1, -1, 1, 1, 1); f = f - m; v = (f * f).mean((0, 2, 3, 4), keepdim=True) if fix is None else fix[1].view(1, -1, 1, 1, 1)
    f = (f / torch.sqrt(v + g.eps)).view(D, C, H, W) * g.weight.float().view(1, C, 1, 1) + g.bias.float().view(1, C, 1, 1); return f.to(y.dtype)
class Head2(nn.Module):
    def __init__(s, h): super().__init__(); s.c = nn.ModuleList([C2(m) for m in h.conv if isinstance(m, nn.Conv3d)]); s.g = nn.ModuleList([m for m in h.conv if isinstance(m, nn.GroupNorm)]); s.o = C2(getattr(h, h.nm)); s.fix = None; s.lv = 0
    def forward(s, x):
        y = x[0].permute(3, 0, 1, 2).contiguous()
        for i, (c, g) in enumerate(zip(s.c, s.g)): y = F.relu(gn2(c(y), g, None if s.fix is None else s.fix[s.lv][i]))
        return s.o(y).permute(1, 2, 3, 0)[None]
def fast(net):
    def go(m):
        for n, c in m.named_children():
            if isinstance(c, nn.Conv3d) and c.kernel_size == (3, 3, 3) and c.stride == (1, 1, 1): setattr(m, n, C3as2(c))
            else: go(c)
    go(net.feature_extractor); net.classification_head = Head2(net.classification_head); net.regression_head = Head2(net.regression_head); return net
class Slow(nn.Module):   # original 3D operators, only with a sync after each layer
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): o = s.m(x); sync(); return o
def native(net):
    def go(m):
        for n, c in m.named_children():
            if isinstance(c, nn.Conv3d): setattr(m, n, Slow(c))
            else: go(c)
    go(net); return net
def set_gn(net, path):   # file: {"cls": 3 levels x layers x (mean, variance) x groups, "reg": ...}
    q = torch.load(path, map_location="cpu"); net.classification_head.fix, net.regression_head.fix = [t.float().cuda() for t in (q["cls"], q["reg"])]; return net
def load(path, width=256, depth=4, half=True, mode="fast"):
    n = Net(width, depth).eval(); n.load_state_dict(torch.load(path, map_location="cpu")); n = (fast if mode == "fast" else native)(n); n = n.cuda(); return n.half() if half else n
# ---------- reading
def read_dicom(d):
    import pydicom
    # headers first, then one slice at a time into one array: the board has 4 GB for everything
    S = [(float(h.ImagePositionPatient[2]), f, h) for f in os.listdir(d) for h in [pydicom.dcmread(os.path.join(d, f), stop_before_pixels=True)]]; S.sort(key=lambda s: s[0]); h = S[0][2]; k, b = float(h.RescaleSlope), float(h.RescaleIntercept); a = np.empty((len(S), int(h.Rows), int(h.Columns)), np.int16)
    for i, q in enumerate(S): v = pydicom.dcmread(os.path.join(d, q[1])).pixel_array; a[i] = v if (k, b) == (1., 0.) else np.round(v.astype(np.int16) * k + b)
    z = [q[0] for q in S]; p = h.PixelSpacing; o = h.ImagePositionPatient
    return a, (float(o[0]), float(o[1]), z[0]), (float(p[1]), float(p[0]), (z[-1] - z[0]) / (len(z) - 1))
# ---------- lung region on a coarse grid, about 3 mm
def lung(a, sp):
    st = [max(1, int(round(3. / s))) for s in sp]; v = a[::st[2], ::st[1], ::st[0]]; g = [sp[2] * st[2], sp[1] * st[1], sp[0] * st[0]]; vox = g[0] * g[1] * g[2] / 1000.
    L, n = ni.label(v < -400); e = np.unique(np.concatenate([L[:, 0].ravel(), L[:, -1].ravel(), L[:, :, 0].ravel(), L[:, :, -1].ravel()])); c = np.bincount(L.ravel(), minlength=n + 1) * vox; c[e] = 0; c[0] = 0; m = (c > 100)[L]; vol = m.sum() * vox
    if vol < 1000: return np.ones_like(m), st, float(vol), False   # lungs not found: the whole scan is searched
    def ball(r): q = [int(math.ceil(r / k)) for k in g]; i = np.ogrid[tuple(slice(-k, k + 1) for k in q)]; return sum((j * k) ** 2 for j, k in zip(i, g)) <= r * r
    p = [int(math.ceil(15 / k)) for k in g]; w = np.pad(m, [(k, k) for k in p], mode="constant"); w = ni.binary_closing(w, ball(12)); w = w[tuple(slice(k, -k) for k in p)] | m
    return ni.binary_dilation(w, ball(5)), st, float(vol), True
# ---------- resampling: trilinear, same grid as SimpleITK; index order (x, y, z) of the reference (x and y reversed)
def axis(n, m, sp, st, rev):
    i = torch.arange(m, dtype=torch.float64) * st / sp; ok = i < n - .5; i = i.clamp(max=n - 1); lo = i.floor().long().clamp(max=n - 2 if n > 1 else 0); w = (i - lo.double()).float(); return (lo.flip(0), w.flip(0), ok.flip(0)) if rev else (lo, w, ok)
def lerp(v, d, ax): lo, w, ok = ax; s = [1] * v.dim(); s[d] = -1; w = w.view(s); return v.index_select(d, lo) * (1 - w) + v.index_select(d, lo + 1) * w
def cut(ax, a, b, dev): return tuple(t[a:b].to(dev) for t in ax)
class Vol:
    def __init__(s, a, sp, half):
        s.a = a; s.n = [int(math.ceil(k * p / q)) for k, p, q in zip(a.shape[::-1], sp, SP)]; s.lo = float(a.min()); s.half = half; s.ax = [axis(a.shape[2 - i], s.n[i], sp[i], SP[i], i < 2) for i in range(3)]
    def make(s, box):   # box: (x0,y0,z0,x1,y1,z1) in output index; returns normalised half/float volume on the GPU
        x0, y0, z0, x1, y1, z1 = box; X, Y = cut(s.ax[0], x0, x1, "cpu"), cut(s.ax[1], y0, y1, "cpu"); xa, ya = int(X[0].min()), int(Y[0].min()); xb, yb = int(X[0].max()) + 2, int(Y[0].max()) + 2; X, Y = [((u[0] - q).cuda(), u[1].cuda(), u[2].cuda()) for u, q in ((X, xa), (Y, ya))]; o = torch.zeros(x1 - x0, y1 - y0, z1 - z0, dtype=torch.float16 if s.half else torch.float32, device="cuda")
        for z in range(z0, z1, 24):
            e = min(z + 24, z1); lo, w, ok = cut(s.ax[2], z, e, "cpu"); p, q = int(lo.min()), int(lo.max()) + 2; v = torch.from_numpy(s.a[p:q, ya:yb, xa:xb].astype(np.float32)).cuda(); v = lerp(lerp(lerp(v, 0, ((lo - p).cuda(), w.cuda(), None)), 1, Y), 2, X)
            k = ok.cuda()[:, None, None] & Y[2][None, :, None] & X[2][None, None, :]; v = torch.where(k, v, torch.full_like(v, s.lo)); o[:, :, z - z0:e - z0] = ((v + 1024) / 1324).clamp(0, 1).permute(2, 1, 0).to(o.dtype)
        sync(); return o
def nms(b, s, t=.22, k=300):
    b, s = b.double(), s.double(); o = torch.argsort(s, descending=True); K = []; v = (b[:, 3:] - b[:, :3]).prod(1)
    while len(o) and len(K) < k:
        i = o[0]; K.append(int(i)); o = o[1:]
        if len(o): w = (torch.min(b[i, 3:], b[o, 3:]) - torch.max(b[i, :3], b[o, :3])).clamp(min=0).prod(1); o = o[w / (v[i] + v[o] - w) <= t]
    return K
@torch.no_grad()
def detect(net, a, og, sp, core=(96, 96, 64), mar=(16, 16, 8), gate=True, skip=True, info=None):
    """a: int16 (z, y, x) in HU, axes along LPS. Returns world boxes (x, y, z, w, h, d, score) like the reference."""
    half = next(net.parameters()).dtype == torch.float16; T = {}; t = time.time(); m, st, lv, found = lung(a, sp); T["lung"] = time.time() - t; t = time.time(); V = Vol(a, sp, half); n = V.n
    # lung region, coarse index -> output index range of each axis
    j = [np.where(m.any(tuple(k for k in range(3) if k != d)))[0] for d in (2, 1, 0)]; R = []
    for i in range(3):
        lo, hi = j[i][0] * st[i] * sp[i] / SP[i], (j[i][-1] + 1) * st[i] * sp[i] / SP[i]; lo, hi = (n[i] - 1 - hi, n[i] - 1 - lo) if i < 2 else (lo, hi); q = (16, 16, 8)[i]; R.append((max(0, int(lo) // q * q), min(n[i], int(math.ceil(hi)) + 1)))
    if not skip: R = [(0, k) for k in n]
    bx = [max(0, R[i][0] - mar[i]) for i in range(3)] + [min(n[i], R[i][1] + mar[i] + core[i]) for i in range(3)]; T["resample"] = 0.; t = time.time(); C = [[], [], []]; nt = nr = 0; dt = torch.float16 if half else torch.float32
    for x in range(R[0][0], R[0][1], core[0]):
        for y in range(R[1][0], R[1][1], core[1]):
            for z in range(R[2][0], R[2][1], core[2]):
                c0 = (x, y, z)
                if skip:
                    w = []
                    for i in range(3): p, q = c0[i], min(c0[i] + core[i], n[i]); p, q = (n[i] - q, n[i] - p) if i < 2 else (p, q); w.append(slice(int(p * SP[i] / sp[i] / st[i]), int(math.ceil(q * SP[i] / sp[i] / st[i])) + 1))
                    if not m[w[2], w[1], w[0]].any(): continue
                P = torch.zeros(1, 1, *[core[i] + 2 * mar[i] for i in range(3)], dtype=dt, device="cuda"); s0 = [c0[i] - mar[i] for i in range(3)]; l = [max(s0[i], bx[i]) for i in range(3)]; h = [min(s0[i] + P.shape[2 + i], bx[3 + i]) for i in range(3)]
                tr = time.time(); P[(0, 0) + tuple(slice(l[i] - s0[i], h[i] - s0[i]) for i in range(3))] = V.make(l + h); T["resample"] += time.time() - tr; nt += 1; f = net.feature_extractor(P); sync()
                for v in range(3):
                    net.classification_head.lv = net.regression_head.lv = v; sd = (4 << v, 4 << v, 2 << v); u = tuple(slice(mar[i] // sd[i], (mar[i] + core[i]) // sd[i]) for i in range(3)); k = net.classification_head(f[v])[(0, slice(None)) + u].float(); i = (k > LT).nonzero()
                    if len(i) == 0 and gate: continue
                    r = net.regression_head(f[v])[(0, slice(None)) + u].float(); nr += 1
                    if len(i): r = r.reshape((3, 6) + tuple(k.shape[1:])); C[v].append(torch.cat([i[:, 1:].float() * torch.tensor([float(q) for q in sd], device="cuda") + torch.tensor([float(q) for q in c0], device="cuda"), i[:, :1].float(), k[i[:, 0], i[:, 1], i[:, 2], i[:, 3]][:, None], r[i[:, 0], :, i[:, 1], i[:, 2], i[:, 3]]], 1).cpu())
    sync(); T["network"] = time.time() - t - T["resample"]; t = time.time(); B, S = [], []; N = torch.tensor([float(k) for k in n])
    for v in range(3):
        if not C[v]: continue
        q = torch.cat(C[v]); q = q[(q[:, :3] < N).all(1)]; q = q[torch.argsort(q[:, 4], descending=True)[:1000]]; sd = torch.tensor([4. * 2 ** v, 4. * 2 ** v, 2. * 2 ** v]); hf = (ANC * 2 ** v / 2).round()[q[:, 3].long()]; ctr = q[:, :3] + sd // 2; wh = 2 * hf
        c = q[:, 5:8] * wh + ctr; w = torch.exp(q[:, 8:11].clamp(max=CLIP)) * wh; b = torch.cat([(c - w / 2).clamp(min=0), torch.min(c + w / 2, N)], 1); g = (b[:, 3:] > b[:, :3]).all(1); B.append(b[g]); S.append(torch.sigmoid(q[g, 4]))
    if B: B, S = torch.cat(B), torch.cat(S); K = nms(B, S); b, s = B[K].double().numpy(), S[K].double().numpy()
    else: b, s = np.zeros((0, 6)), np.zeros(0)
    c, w = (b[:, :3] + b[:, 3:]) / 2, b[:, 3:] - b[:, :3]; c[:, 0], c[:, 1] = n[0] - c[:, 0], n[1] - c[:, 1]; T["boxes"] = time.time() - t; W = np.array(og) + (c - .5) * np.array(SP)
    il = np.ones(len(W), bool)
    if found and len(W): q = np.round((W - np.array(og)) / np.array(sp) / np.array(st)).astype(int); q = np.clip(q, 0, np.array(m.shape[::-1]) - 1); il = m[q[:, 2], q[:, 1], q[:, 0]]
    if info is not None: info.update(T=T, tiles=nt, reg=nr, lung_ml=lv, lung_found=found, out=n, region=[k for r in R for k in r], in_lung=[bool(k) for k in il])
    return np.c_[W, w * np.array(SP), s]
