"""development only: compare configurations with R on Navarra. argv: names of gate/chon/*  (only scans finished by all of them)"""
import sys, os, json, numpy as np; from lib10 import *
G = "/data/de_tai_10/gate/"; J = json.load(open("/data/de_tai_ct_bung/out/navarra_all.json")); N = json.load(open(G + "nav_ref.json")); C = sys.argv[1:]; I = [i for i in range(211) if all(os.path.exists(f"{G}chon/{c}/{i}.json") for c in C)]; w = np.ones(len(I)); M = {i: [(*m, True) for m in N[i]["marks"]] for i in I}
S = {"R": {i: [b for b, k in zip(J[i]["boxes"], N[i]["in_lung"]) if k] for i in I}}
for c in C: S[c] = {i: (lambda o: [b for b, k in zip(o["boxes"], o["in_lung"]) if k])(json.load(open(f"{G}chon/{c}/{i}.json"))) for i in I}
A = {c: Arm([score(S[c][i], M[i]) for i in I]) for c in S}; print("scans", len(I), "nodules", len(A["R"].g))
for c in S:
    a = A[c]; t = max(a.thr(w, 1), 0); L = []
    for i in I:
        b = np.array(S[c][i], float).reshape(-1, 7)
        for r in S["R"][i]:
            if r[6] >= .5: d = np.linalg.norm(b[:, :3] - r[:3], axis=1) if len(b) else np.array([99.]); L.append((r[6], b[d.argmin(), 6] if d.min() <= 2 else 0.))
    L = np.array(L); x = "" if c == "R" else "FROC c-R %.3f, 95%% CI %.3f to %.3f | sens@1 diff %.3f, CI %.3f to %.3f" % (*[v for f in (lambda a, v: a.froc(v), lambda a, v: a.at(v, 1)) for q in [compare(a, A["R"], f, 1000)] for v in (q["diff"], *q["ci"])],)
    print(f"{c:12s} FROC {a.froc(w):.3f} sens@1 {a.at(w, 1):.3f} thr@1 {t:.3f} | R boxes >=.5: {len(L)}, kept >=.5 {int((L[:, 1] >= .5).sum())}, mean {L[:, 0].mean():.3f} -> {L[:, 1].mean():.3f} | {x}")
