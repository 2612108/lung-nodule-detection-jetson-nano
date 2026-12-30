"""Bài 10, A-2 arm Y: time of the 2D detector on the board and agreement with the workstation run (yolo/chuan) on the same 30 scans.
A linked candidate with score >= 0.05 matches when the other run has one within 1 pixel in plane, 1 slice, and 0.05 of its score."""
import json, os, glob, numpy as np
K = sorted(os.path.basename(f)[:-5] for f in glob.glob("yolo/chuan/*.json")); A = {k: json.load(open(f"out/moc_bo/yolo/{k}.json")) for k in K}; C = {k: json.load(open(f"yolo/chuan/{k}.json")) for k in K}; assert len(K) == 30 and not any(A[k]["err"] for k in K)
def mt(X, Y, t=.05):
    n = m = 0
    for k in K:
        y = np.array(Y[k]).reshape(-1, 5)
        for q in X[k]:
            if q[3] < t: continue
            n += 1; m += bool(len(y) and ((np.hypot(y[:, 0] - q[0], y[:, 1] - q[1]) <= 1) & (abs(y[:, 2] - q[2]) <= 1) & (abs(y[:, 3] - q[3]) <= .05)).any())
    return n, m
B = {k: A[k]["cand"] for k in K}; a, b = mt(B, C), mt(C, B); s = np.array([A[k]["sec"] for k in K]); f = np.array([json.load(open(f"out/moc_bo/fast16/{k}.json"))["sec"] for k in K]); q = f / s
R = dict(med=float(np.median(s)), lo=float(s.min()), hi=float(s.max()), net=float(np.median([A[k]["net"] for k in K])), load=float(np.median([A[k]["load"] for k in K])), match=[a, b], ratio3d=float(np.median(q)))
json.dump(R, open("out/moc_yolo.json", "w"), indent=1); print(R)
