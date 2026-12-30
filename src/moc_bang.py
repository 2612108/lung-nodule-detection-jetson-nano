"""Bài 10, A-2: table of the six speed configurations on 30 development scans. Paired by scan; bootstrap over scans (10,000, seed 20261230).
Ratio = median over scans of sec(config)/sec(fast16). A box (score >= 0.05) matches when a box of the other run lies within 0.5 mm of its centre and 0.02 of its score."""
import json, glob, os, numpy as np
D = "/data/de_tai_10/out/moc_bo/"; C = "fast16 fast32 nogate16 noskip16 native16 native32".split()
L = {c: {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(D + c + "/*.json"))} for c in C}; K = sorted(L["fast16"]); assert len(K) == 30
S = {c: np.array([L[c][k]["sec"] for k in K], float) for c in C}; I = np.random.default_rng(20261230).integers(0, 30, (10000, 30)); R = {}
def mt(A, B, t=.05):
    n = m = 0; dp = ds = 0.
    for k in K:
        a = np.array([b for b in A[k]["boxes"] if b[6] >= t]).reshape(-1, 7); b = np.array([b for b in B[k]["boxes"]]).reshape(-1, 7)
        for q in a:
            n += 1; d = np.linalg.norm(b[:, :3] - q[:3], axis=1) if len(b) else np.array([9.]); i = d.argmin()
            if d[i] <= .5 and abs(b[i, 6] - q[6]) <= .02: m += 1; dp = max(dp, d[i]); ds = max(ds, abs(b[i, 6] - q[6]))
    return n, m, round(float(dp), 4), round(float(ds), 4)
for c in C:
    s = S[c]; q = s / S["fast16"]; b = np.median(q[I], 1); a, z = mt(L["fast16"], L[c]), mt(L[c], L["fast16"])
    R[c] = dict(med=float(np.median(s)), lo=float(s.min()), hi=float(s.max()), ratio=float(np.median(q)), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])], gpu=int(max(L[c][k]["gpu_mb"] for k in K)), gpu_rng=[int(min(L[c][k]["gpu_mb"] for k in K)), int(max(L[c][k]["gpu_mb"] for k in K))], match=f"{a[1] + z[1]}/{a[0] + z[0]}", match_max=[a[2:], z[2:]], net=float(np.median([L[c][k]["T"]["network"] for k in K])), err=sum(bool(L[c][k]["err"]) for k in K))
R["_fp32"] = dict(zip(("fast32_in_native32", "native32_in_fast32"), (mt(L["fast32"], L["native32"]), mt(L["native32"], L["fast32"]))))
q = S["native32"] / S["fast32"]; R["_fp32"]["ratio"] = [float(np.median(q))] + [float(x) for x in np.percentile(np.median(q[I], 1), [2.5, 97.5])]
json.dump(R, open("/data/de_tai_10/out/moc_bang.json", "w"), indent=1)
for k, v in R.items(): print(k, v)
