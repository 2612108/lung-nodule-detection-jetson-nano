"""development only (Navarra): GroupNorm mean and variance per head, level, layer and group, measured in the large windows of the reference R. No nodule label is read. argv: n out.pt"""
import sys, os, json, zipfile, numpy as np, SimpleITK as sitk; sys.path.insert(0, "/data/de_tai_ct_bung/src"); from det28 import *
n, O = int(sys.argv[1]), sys.argv[2]; J = json.load(open("/data/de_tai_ct_bung/out/navarra_all.json")); S = sorted(np.random.default_rng(10).choice(len(J), n, replace=False).tolist()); z = zipfile.ZipFile("/data/navarra/LDCT_data.zip"); d = model(); N = d.network; A = {}; K = {}
def hook(h, i):
    def f(m, x):
        k = (h, i); l = K.get(k, 0) % 3; K[k] = K.get(k, 0) + 1; y = x[0].float(); q = y.reshape(8, -1); a = q.mean(1); A.setdefault((h, l, i), []).append(torch.stack([a, ((q - a[:, None]) ** 2).mean(1)]).cpu())
    return f
for h, m in (("cls", N.classification_head), ("reg", N.regression_head)):
    g = [c for c in m.conv if isinstance(c, torch.nn.GroupNorm)]; assert len(g) == 4 and all(c.num_groups == 8 for c in g); [c.register_forward_pre_hook(hook(h, i)) for i, c in enumerate(g)]
for i in S:
    p = O + ".nrrd"; open(p, "wb").write(z.read(J[i]["case"] + "LDCT.nrrd")); P = detect(d, sitk.ReadImage(p)); os.remove(p); b = np.array(J[i]["boxes"]).reshape(-1, 7); print(i, len(P), len(b), "max dscore vs stored %.4f" % abs(P[0, 6] - b[0, 6]) if len(P) and len(b) else "", flush=True)
B = {h: torch.stack([torch.stack([torch.stack(A[h, l, i]).mean(0) for i in range(4)]) for l in range(3)]) for h in ("cls", "reg")}; torch.save(B, O); V = {h: torch.stack([torch.stack([torch.stack(A[h, l, i]).std(0) for i in range(4)]) for l in range(3)]) for h in B}
for h in B: print(h, tuple(B[h].shape), "windows", len(A[h, 0, 0]), "spread of variance between windows (sd/mean), median %.3f" % float((V[h][:, :, 1] / B[h][:, :, 1]).median()))
print("GNBIG DONE")
