"""development only (Navarra, 211 scans): run configurations with the board code on the workstation. argv: name=core,mar,gn,half ...  -> gate/chon/<name>/<i>.json"""
import sys, os, json, zipfile, time, numpy as np, SimpleITK as sitk, torch; from det10 import *
G = "/data/de_tai_10/gate/"; J = json.load(open("/data/de_tai_ct_bung/out/navarra_all.json")); z = zipfile.ZipFile("/data/navarra/LDCT_data.zip"); tp = lambda s: tuple(int(v) for v in s.split("x")); C = {}; N = {}
for a in sys.argv[1:]:
    k, v = a.split("="); c, m, gn, h = v.split(","); C[k] = (tp(c), tp(m), gn, h == "1"); os.makedirs(G + "chon/" + k, exist_ok=True)
    if (gn, h) not in N: N[gn, h] = load(G + "full.pt", half=h == "1"); N[gn, h] = N[gn, h] if gn == "tile" else set_gn(N[gn, h], G + gn)
for i, j in enumerate(J):
    T = [k for k in C if not os.path.exists(f"{G}chon/{k}/{i}.json")]
    if not T: continue
    p = G + "chon/x.nrrd"; open(p, "wb").write(z.read(j["case"] + "LDCT.nrrd")); im = sitk.DICOMOrient(sitk.ReadImage(p), "LPS"); os.remove(p); assert np.allclose(im.GetDirection(), np.eye(3).ravel(), atol=1e-3); a = sitk.GetArrayFromImage(im).astype(np.int16); s = []
    for k in T:
        c, m, gn, h = C[k]; t = time.time(); I = {}; b = detect(N[gn, "1" if h else "0"], a, im.GetOrigin(), im.GetSpacing(), c, m, info=I); json.dump(dict(boxes=b.round(4).tolist(), in_lung=I["in_lung"], tiles=I["tiles"], sec=time.time() - t), open(f"{G}chon/{k}/{i}.json", "w")); s.append(f"{k} {len(b)} {time.time() - t:.0f}s")
    print(i, len(j["boxes"]), *s, flush=True)
print("CHON DONE")
