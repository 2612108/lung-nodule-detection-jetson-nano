import sys, time, numpy as np; sys.path.insert(0, "/data/de_tai_10/src"); from lib10 import *
# exact small cases
m = [(0, 0, 0, 8, True), (50, 0, 0, 4, False)]; b = [(1, 0, 0, 5, 5, 5, .9), (2, 0, 0, 5, 5, 5, .8), (51, 0, 0, 4, 4, 4, .7), (0, 80, 0, 4, 4, 4, .6), (0, 0, 5.5, 4, 4, 4, .95)]
f, g = score(b, m); assert sorted(f.tolist()) == [.6, .95] and g.tolist() == [.9]; f, g = score([], m); assert len(f) == 0 and g.tolist() == [-1]
X = Arm([(np.array([.9, .5]), np.array([.7])), (np.array([.8]), np.array([.85, -1.]))]); w = np.ones(2); assert abs(X.at(w, 1) - 2 / 3) < 1e-9 and abs(X.at(w, .5) - 1 / 3) < 1e-9 and X.at(w, 2) == 2 / 3, (X.at(w, 1), X.at(w, .5))
X = Arm([(np.array([.9, .9, .9]), np.array([.9])), (np.zeros(0), np.array([.95]))]); assert X.at(w, 1) == .5   # ties: the whole tied group is excluded
assert abs(wilson(477, 492)[0] - .9503) < 2e-4
# simulated truth: loss of 0 and of 6 points
def sim(seed, loss, n=492):
    r = np.random.default_rng(seed); A, B = [], []
    for _ in range(n):
        k = r.poisson(3.3); u = r.random(k); s = np.where(u < .6, r.beta(6, 1.5, k), -1); t = np.where(r.random(k) < loss / .43, -1, np.clip(s + r.normal(0, .02, k), 0, 1) * (s > 0) - (s < 0)); q = r.beta(1, 2, r.poisson(6)); A.append((np.round(q, 3), np.round(s, 3))); B.append((np.round(np.clip(q + r.normal(0, .02, len(q)), 0, 1), 3), np.round(t, 3)))
    return Arm(A), Arm(B)
for loss in (0, .06):
    H = []; t = time.time()
    for sd in range(12): A, B = sim(sd, loss); c = compare(B, A, lambda a, w: a.at(w, 1), 400); H.append((c["diff"], c["ci"][0], c["ci"][1]))
    H = np.array(H); print("loss", loss, "mean diff %.3f" % H[:, 0].mean(), "half width %.3f" % ((H[:, 2] - H[:, 1]) / 2).mean(), "NI met", int((H[:, 1] > -.03).sum()), "/12", round(time.time() - t), "s")
print("TEST OK")
