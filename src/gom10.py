"""Bài 10: collect every arm into one file for the locked analysis. RUN ONLY AFTER AMENDMENT A-1 AND THE BOARD RUN. argv: board_out_dir out.json
arms[name][series] = list of [x, y, z, score, in_lung]; run[series] = seconds, error, order, stage times, memory, temperature."""
import sys, os, json, csv, numpy as np, pydicom; from det10 import lung, read_dicom
Q = "/data/de_tai_10/out/"; T = json.load(open(Q + "thu_tu.json")); assert len(T) == 492; assert os.path.exists("/data/de_tai_10/LOCK_A1.md5"), "amendment A-1 is not locked"
def inside(m, st, og, sp, W): q = np.clip(np.round((W - og) / sp / st).astype(int), 0, np.array(m.shape[::-1]) - 1); return m[q[:, 2], q[:, 1], q[:, 0]]
def board(d):   # results written by chay10.py
    A, N = {}, {}
    for k, s in T.items(): f = f"{d}/{k}.json"; o = json.load(open(f)) if os.path.exists(f) else dict(boxes=[], err="no result", sec=None); b = [] if o["err"] else o["boxes"]; l = o.get("in_lung", [True] * len(b)); A[s] = [[*q[:3], q[6], bool(i)] for q, i in zip(b, l)]; N[s] = dict(k=int(k), sec=o.get("sec"), err=o["err"], T=o.get("T"), gpu_mb=o.get("gpu_mb"), ram_free_mb=o.get("ram_free_mb"), swap_mb=o.get("swap_mb"), temp=o.get("temp"))
    return A, N
if __name__ == "__main__":
    J, run = board(sys.argv[1]); Y = {s: {} for s in range(3)}; G = {}; R = {}
    for s in Y:
        for r in csv.DictReader(open(f"/data/paper17/data/cand/A_11n_s{s}_nlst501.csv")): Y[s].setdefault(r["scan"], []).append([float(r[k]) for k in ("col", "row", "z_mm", "score")])
    A = dict(J=J, R={}, **{f"Y{s}": {} for s in Y})
    for k, s in T.items():
        a, og, sp = read_dicom(Q + "nlst_dicom/" + k); m, st, _, found = lung(a, sp); og, sp, st = map(np.array, (og, sp, st)); G[s] = [og.tolist(), sp.tolist()]
        f = lambda W: inside(m, st, og, sp, W) if found else np.ones(len(W), bool)
        b = np.array(json.load(open(f"/data/de_tai_ct_bung/out/boxes/{s}.json"))["F"], float).reshape(-1, 7); A["R"][s] = [[*q[:3], q[6], bool(i)] for q, i in zip(b.tolist(), f(b[:, :3]))]
        for y in Y: b = np.array(Y[y].get(s, []), float).reshape(-1, 4); W = np.c_[og[0] + b[:, 0] * sp[0], og[1] + b[:, 1] * sp[1], b[:, 2]]; A[f"Y{y}"][s] = [[*q, float(c), bool(i)] for q, c, i in zip(W.tolist(), b[:, 3], f(W))]
    json.dump(dict(arms=A, run=run, geo=G), open(sys.argv[2], "w"))
