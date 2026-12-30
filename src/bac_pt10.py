"""Bài 10: descriptive ladder R -> tiles FP32 -> lung tiles FP32 -> lung tiles FP16 -> board (protocol section 4 and 8). Same scoring, lung rule and bootstrap as phan_tich10.py. Written after the main result was read."""
import json, csv, os, numpy as np; from lib10 import *; from gom10 import board
D = "/data/de_tai_10/out/"; O = D + "bac_thang.json"; assert not os.path.exists(O); X = json.load(open(D + "gom.json")); T = json.load(open(D + "thu_tu.json")); SER = [T[k] for k in sorted(T)]
for n in ("bac1_fp32_all", "bac2_fp32_lung", "bac3_fp16_lung"):
    X["arms"][n], r = board(D + n); print(n, "errors", sum(bool(q["err"]) for q in r.values()))
M = {s: [] for s in SER}
for q in csv.DictReader(open("/data/lung_shared/z440_data/nlst_full/meta/nlst501_refs.csv")):
    s = q["series"]
    if s in M: o, sp = X["geo"][s]; M[s].append((o[0] + float(q["col"]) * sp[0], o[1] + float(q["row"]) * sp[1], float(q["z_mm"]), float(q["diameter"]), q["ref"] == "True"))
A = {k: Arm([score([(*b[:3], 0, 0, 0, b[3]) for b in X["arms"][k][s] if b[4]], M[s], 5.) for s in SER]) for k in ("R", "bac1_fp32_all", "bac2_fp32_lung", "bac3_fp16_lung", "J")}
one = lambda a, v: a.at(v, 1); L = list(A); res = {f"{b} - {a}": compare(A[b], A[a], one, 10000) for a, b in zip(L, L[1:])}
json.dump(res, open(O, "w"), indent=1)
for k, c in res.items(): print(k, *[round(100 * c[x], 2) for x in ("b", "a", "diff")], [round(100 * z, 2) for z in c["ci"]])
