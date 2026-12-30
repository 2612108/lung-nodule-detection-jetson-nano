"""Bài 10: paired bootstrap intervals for the size groups already reported in Table 2 (asked by the mock review of 30/12; written after all results were known). Threshold at 1 FP/scan per arm and resample, as in the primary analysis."""
import json, csv, numpy as np; from lib10 import *
D = "/data/de_tai_10/out/"; X = json.load(open(D + "gom.json")); T = json.load(open(D + "thu_tu.json")); SER = [T[k] for k in sorted(T)]; M = {s: [] for s in SER}
for q in csv.DictReader(open("/data/lung_shared/z440_data/nlst_full/meta/nlst501_refs.csv")):
    s = q["series"]
    if s in M: o, sp = X["geo"][s]; M[s].append((o[0] + float(q["col"]) * sp[0], o[1] + float(q["row"]) * sp[1], float(q["z_mm"]), float(q["diameter"]), q["ref"] == "True", q["label"] == "1"))
att = np.array([(m[3], m[5]) for s in SER for m in M[s] if m[4]], float); assert len(att) == 1612
A = {k: Arm([score([(*b[:3], 0, 0, 0, b[3]) for b in X["arms"][k][s] if b[4]], [m[:5] for m in M[s]], 5.) for s in SER]) for k in X["arms"]}; Y = [k for k in A if k[0] == "Y"]
P = dict(lt6=att[:, 0] < 6, d6_10=(att[:, 0] >= 6) & (att[:, 0] <= 10), gt10=att[:, 0] > 10, cancer=att[:, 1] == 1)
def f(a, v): t = max(a.thr(v, 1), 0); h = a.g >= t; q = v[a.j]; return np.array([(q[z] * h[z]).sum() / q[z].sum() for z in P.values()])
w = np.ones(492); g = lambda v: (f(A["J"], v) - f(A["R"], v), f(A["J"], v) - np.mean([f(A[k], v) for k in Y], 0)); e = g(w); V = np.array([g(v) for v in boots(492, 10000)]); R = {}
for i, n in enumerate(P): R[n] = {c: [round(100 * float(x), 1) for x in (e[j][i], *np.percentile(V[:, j, i], [2.5, 97.5]))] for j, c in enumerate(("J-R", "J-Y"))}
json.dump(R, open(D + "nhom_ci.json", "w"), indent=1); print(R)
for k in "RJ": a = A[k]; z = P["gt10"]; t = max(a.thr(w, 1), 0); print(k, "gt10 missed", int((a.g[z] < t).sum()), "no box at all", int((a.g[z] < 0).sum()), "median diam missed", np.median(att[z][a.g[z] < t, 0]), "found", np.median(att[z][a.g[z] >= t, 0]))
