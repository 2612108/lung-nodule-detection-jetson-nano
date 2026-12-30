import sys, os, json, zipfile, numpy as np, SimpleITK as sitk; sys.path.insert(0, "/data/de_tai_10/src"); from dev_xuat import ghi
O = "/data/de_tai_10/gate/dev30"; J = json.load(open("/data/de_tai_ct_bung/out/navarra_all.json")); P = sorted(int(k) for k in os.listdir("/data/de_tai_10/gate/dev")); assert len(P) == 8
g = np.random.default_rng(20261229); S = sorted(P + g.choice([i for i in range(len(J)) if i not in P], 22, replace=False).tolist()); z = zipfile.ZipFile("/data/navarra/LDCT_data.zip"); os.makedirs(O, exist_ok=True)
for i in S:
    d = f"{O}/{i:03d}"
    if os.path.exists(d): continue
    p = f"{O}/x.nrrd"; open(p, "wb").write(z.read(J[i]["case"] + "LDCT.nrrd")); ghi(sitk.ReadImage(p), d); os.remove(p)
C = ["fast16", "fast32", "native16", "native32", "nogate16", "noskip16"]; R = [f"{i:03d} {c}" for i in S for c in C]; g.shuffle(R); open("/data/de_tai_10/out/moc_thu_tu.txt", "w").write("\n".join(R) + "\n"); print(len(S), len(R))
