"""Bài 10, A-3: larger tiles (core 128x128x96) on 8 pilot scans, original and rewritten convolution. Small-tile time of the same scans where measured (A-2)."""
import json, glob, os, numpy as np
D = "/data/de_tai_10/out/moc_bo/"; R = {}
for c in ("native16", "fast16"):
    L = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(D + "lon_" + c + "/*.json"))}; s = np.array([L[k]["sec"] for k in L], float)
    m = {k: json.load(open(D + c + "/" + k + ".json"))["sec"] for k in L if os.path.exists(D + c + "/" + k + ".json")}
    R[c] = dict(n=len(L), err=sum(bool(L[k]["err"]) for k in L), med=float(np.median(s)), lo=float(s.min()), hi=float(s.max()), in600=int((s <= 600).sum()), sec={k: L[k]["sec"] for k in L}, gpu=[min(L[k]["gpu_mb"] for k in L), max(L[k]["gpu_mb"] for k in L)], small=m, ratio_small=float(np.median([L[k]["sec"] / m[k] for k in m])) if m else None, keys=[k for k in L[next(iter(L))] if k != "boxes"])
json.dump(R, open("/data/de_tai_10/out/moc_lon.json", "w"), indent=1); print(json.dumps(R))
