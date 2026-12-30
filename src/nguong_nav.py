"""Navarra thresholds for 1 false positive per scan, lung rule applied (amendment A-1). -> out/nguong.json"""
import json, numpy as np; from lib10 import *
G = "/data/de_tai_10/gate/"; J = json.load(open("/data/de_tai_ct_bung/out/navarra_all.json")); N = json.load(open(G + "nav_ref.json")); w = np.ones(211); keep = lambda b, k: [x for x, y in zip(b, k) if y]
A = {"R": Arm([score(keep(j["boxes"], n["in_lung"]), [(*m, True) for m in n["marks"]]) for j, n in zip(J, N)])}; B = [json.load(open(f"{G}chon/o96_tile_fp16/{i}.json")) for i in range(211)]; A["J"] = Arm([score(keep(b["boxes"], b["in_lung"]), [(*m, True) for m in n["marks"]]) for b, n in zip(B, N)])
H = {k: float(a.thr(w, 1)) for k, a in A.items()}; json.dump(H, open("/data/de_tai_10/out/nguong.json", "w")); print({k: (H[k], round(a.sens(w, H[k]), 3), round(a.fps(w, H[k]), 3)) for k, a in A.items()})
