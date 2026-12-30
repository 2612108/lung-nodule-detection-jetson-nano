"""Bài 10 scoring. A scan of one arm = (fp scores, best score per reference nodule or -1). Scores are rounded to 3 decimals in every arm."""
import numpy as np
FPR = (.125, .25, .5, 1, 2, 4, 8)
def score(boxes, marks, tol=5.):
    """boxes: n x 7 world (center, size, score); marks: list (x, y, z, diameter, is_ref). Boxes on a single-reader mark or repeated hits are ignored."""
    b = np.asarray(boxes, float).reshape(-1, 7); s = np.round(b[:, 6], 3); r = np.array([m[4] for m in marks], bool)
    if not len(marks): return s, np.zeros(0)
    P = np.array([m[:4] for m in marks], float); D = np.linalg.norm(b[:, None, :3] - P[None, :, :3], axis=2) <= np.maximum(P[:, 3] / 2, tol)[None]
    return s[~D.any(1)] if len(b) else s, np.array([s[D[:, i]].max() if len(b) and D[:, i].any() else -1. for i in range(len(P))])[r]
class Arm:
    def __init__(s, X):
        s.n = len(X); f = np.concatenate([x[0] for x in X]); i = np.concatenate([np.full(len(x[0]), k) for k, x in enumerate(X)]); o = np.argsort(-f, kind="stable"); s.f, s.i = f[o], i[o].astype(int); s.g = np.concatenate([x[1] for x in X]); s.j = np.concatenate([np.full(len(x[1]), k) for k, x in enumerate(X)]).astype(int); s.last = np.r_[s.f[1:] != s.f[:-1], True] if len(s.f) else np.zeros(0, bool)
    def thr(s, w, r):
        """lowest score t with weighted false positives (score >= t) per scan <= r; just above the first excluded score."""
        c = np.cumsum(w[s.i]); bad = np.where((c > r * w.sum() + 1e-9) & s.last)[0]; return -np.inf if not len(bad) else s.f[bad[0]] + 1e-6
    def sens(s, w, t): v = w[s.j]; return float((v * (s.g >= t)).sum() / v.sum())
    def fps(s, w, t): return float((w[s.i] * (s.f >= t)).sum() / w.sum())
    def at(s, w, r): return s.sens(w, max(s.thr(w, r), 0))
    def froc(s, w): return float(np.mean([s.at(w, r) for r in FPR]))
def boots(n, B=10000, seed=20261227): g = np.random.default_rng(seed); return (np.bincount(g.integers(0, n, n), minlength=n).astype(float) for _ in range(B))
def ci(v): return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def wilson(k, n, z=1.959964): p = k / n; d = 1 + z * z / n; m = p + z * z / 2 / n; h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n); return [float((m - h) / d), float((m + h) / d)]
def compare(A, B, f, nb=10000, seed=20261227):
    """f(arm, weights) -> number; A minus B, paired bootstrap of scans (one scan per person)."""
    w = np.ones(A.n); a, b = f(A, w), f(B, w); V = np.array([(f(A, v), f(B, v)) for v in boots(A.n, nb, seed)]); return dict(a=a, b=b, diff=a - b, ci_a=ci(V[:, 0]), ci_b=ci(V[:, 1]), ci=ci(V[:, 0] - V[:, 1]))
