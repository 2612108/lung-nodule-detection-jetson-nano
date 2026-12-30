"""Bài 10: the locked analysis. argv: gia | that. 'that' runs once. Needs gom.json (gom10.py) and nguong.json (Navarra thresholds of J and R, amendment A-1)."""
import sys, os, json, csv, numpy as np; sys.path.insert(0, "/data/de_tai_10/src"); from lib10 import *
D = "/data/de_tai_10/out/"; real = sys.argv[1] == "that"; NB = 10000 if real else 200; O = D + ("ket_qua_10.json" if real else "gia_10.json"); assert not (real and os.path.exists(O)), "already run"
ref = list(csv.DictReader(open("/data/lung_shared/z440_data/nlst_full/meta/nlst501_refs.csv"))); T = json.load(open(D + "thu_tu.json")); SER = [T[k] for k in sorted(T)]; assert len(SER) == 492
if real: X = json.load(open(D + "gom.json")); H = json.load(open(D + "nguong.json"))
else:   # invented results: J loses LOSS of the hits of R
    g = np.random.default_rng(3); LOSS = float(sys.argv[2]) if len(sys.argv) > 2 else .0; X = dict(geo={s: [[-180., -180., -300.], [.7, .7, 1.25]] for s in SER}, arms={k: {s: [] for s in SER} for k in ("R", "J", "Y0", "Y1", "Y2")}, run={}); H = dict(R=.6, J=.6); by = {}
    for q in ref: by.setdefault(q["series"], []).append(q)
    for i, s in enumerate(SER):
        X["run"][s] = dict(k=i, sec=float(g.normal(290, 30)), err="", T=dict(network=250.), gpu_mb=900, ram_free_mb=300, swap_mb=100, temp=[70, 70, 921.6])
        for q in by.get(s, []):
            p = [-180 + float(q["col"]) * .7, -180 + float(q["row"]) * .7, float(q["z_mm"])]; u = g.random() < .6; c = g.beta(6, 1.5)
            for k in X["arms"]:
                if (u and g.random() >= LOSS if k == "J" else u if k == "R" else g.random() < .45): X["arms"][k][s].append([*p, float(np.clip(c + g.normal(0, .02), 0, 1)), True])
        for k in X["arms"]: X["arms"][k][s] += [[*(g.uniform(-900, -800, 3)), float(g.beta(1, 2)), bool(g.random() < .9)] for _ in range(g.poisson(6))]
M = {s: [] for s in SER}; at = {s: [] for s in SER}
for q in ref:
    s = q["series"]
    if s in M: o, sp = X["geo"][s]; M[s].append((o[0] + float(q["col"]) * sp[0], o[1] + float(q["row"]) * sp[1], float(q["z_mm"]), float(q["diameter"]), q["ref"] == "True")); at[s].append((float(q["diameter"]), q["label"] == "1", q["ref"] == "True"))
att = np.array([(a[0], a[1]) for s in SER for a in at[s] if a[2]], float); assert len(att) == 1612 and sum(any(a[2] for a in at[s]) for s in SER) == 457, len(att)
def arm(name, lung=True, tol=5.): return Arm([score([(*b[:3], 0, 0, 0, b[3]) for b in X["arms"][name][s] if b[4] or not lung], M[s], tol) for s in SER])
A = {k: arm(k) for k in X["arms"]}; w = np.ones(492); one = lambda a, v: a.at(v, 1); Ys = [k for k in A if k[0] == "Y"]; assert len(Ys) == 3
res = {}; c = compare(A["J"], A["R"], one, NB); c["met"] = c["ci"][0] > -.03; res["P1_accuracy"] = c
sec = [X["run"][s]["sec"] if not X["run"][s]["err"] and X["run"][s]["sec"] is not None else np.inf for s in SER]; k = int(sum(v <= 600 for v in sec)); fin = np.array([v for v in sec if np.isfinite(v)]); res["P2_time"] = dict(within_10min=k, n=492, ci=wilson(k, 492), met=wilson(k, 492)[0] >= .95, within_5min=int(sum(v <= 300 for v in sec)), failed=int(np.sum(~np.isfinite(sec))), median_iqr=np.percentile(fin, [25, 50, 75]).tolist(), max=float(fin.max()))
res["both_primary_met"] = bool(res["P1_accuracy"]["met"] and res["P2_time"]["met"])
# key secondary 1: thresholds fixed on Navarra
V = np.array([(A["J"].sens(v, H["J"]) - A["R"].sens(v, H["R"]), A["J"].fps(v, H["J"]) - A["R"].fps(v, H["R"])) for v in boots(492, NB)]); e = dict(thresholds=H, **{a: dict(sens=A[a].sens(w, H[a]), fp=A[a].fps(w, H[a])) for a in "JR"}, d_sens_ci=ci(V[:, 0]), d_fp_ci=ci(V[:, 1])); e["met"] = bool(e["d_sens_ci"][0] > -.03 and e["d_fp_ci"][1] < .25); res["K1_fixed_threshold"] = e
# key secondary 2: against the 2D detector, mean of three seeds
mean = lambda L, f: (lambda _, v: float(np.mean([f(A[k], v) for k in L]))); V = np.array([(one(A["J"], v), mean(Ys, one)(0, v)) for v in boots(492, NB)]); d = V[:, 0] - V[:, 1]; res["K2_J_minus_Y"] = dict(J=one(A["J"], w), Y=mean(Ys, one)(0, w), diff=one(A["J"], w) - mean(Ys, one)(0, w), ci=ci(d), met=ci(d)[0] > 0)
res["K2_J_minus_Y"]["in_hierarchy"] = res["K1_fixed_threshold"]["in_hierarchy"] = res["both_primary_met"]; res["K2_J_minus_Y"]["in_hierarchy"] = bool(res["both_primary_met"] and e["met"])
# descriptive
class Sub(Arm):
    def __init__(s, a, keep): s.__dict__.update(a.__dict__); s.g, s.j = a.g[keep], a.j[keep]
P = dict(lt6=att[:, 0] < 6, d6_10=(att[:, 0] >= 6) & (att[:, 0] <= 10), gt10=att[:, 0] > 10, cancer=att[:, 1] == 1); res["desc"] = {k: dict(froc=a.froc(w), curve=[a.at(w, r) for r in FPR], **{n: dict(n=int(z.sum()), sens=float((a.g[z] >= max(a.thr(w, 1), 0)).mean())) for n, z in P.items()}) for k, a in A.items()}
res["froc_J_minus_R"] = compare(A["J"], A["R"], lambda a, v: a.froc(v), min(NB, 2000)); res["strict_match"] = compare(arm("J", tol=0), arm("R", tol=0), one, NB); res["no_lung_rule"] = compare(arm("J", False), arm("R", False), one, NB)
r = sorted((X["run"][s] for s in SER), key=lambda q: q["k"]); res["by_order"] = [float(np.median([q["sec"] for q in b if q["sec"] is not None and not q["err"]] or [np.nan])) for b in np.array_split(np.array(r, object), 10)]; res["stages"] = {n: np.percentile([q["T"][n] for q in r if q["T"] and n in q["T"]], [25, 50, 75]).tolist() for n in sorted({n for q in r if q["T"] for n in q["T"]})}
for n, f in (("gpu_mb", max), ("ram_free_mb", min), ("swap_mb", max)): v = [q[n] for q in r if q.get(n) is not None]; res[n] = f(v) if v else None
v = [q["temp"] for q in r if q.get("temp")]; res["max_temp"] = max(max(t[:2]) for t in v) if v else None; res["errors"] = [(q["k"], q["err"]) for q in r if q["err"]]
json.dump(res, open(O, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k not in ("desc",)})[:3500])
