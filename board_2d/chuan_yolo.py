"""workstation reference: the original predict call of the 2D study on the same DICOM scans (CPU)"""
import os, sys, json, numpy as np; sys.path[:0] = ["/data/de_tai_10/src"]; from det10 import read_dicom; import importlib.util as u
s = u.spec_from_file_location("d", "/data/paper17/src/detect.py"); d = u.module_from_spec(s); s.loader.exec_module(d); from ultralytics import YOLO; import torch; torch.set_num_threads(4)
m = YOLO("/data/paper17/runs/A_11n_s0/weights/best.pt"); O = "/data/de_tai_10/yolo/chuan"; os.makedirs(O, exist_ok=True)
for c in sorted(os.listdir("/data/de_tai_10/gate/dev30"))[:int(sys.argv[1])]:
    f = f"{O}/{c}.json"
    if os.path.exists(f): continue
    a, og, sp = read_dicom("/data/de_tai_10/gate/dev30/" + c); n = len(a); zs = np.arange(n) * sp[2]; z1 = np.arange(0, zs[-1] + 1e-6, 1.); ix = np.interp(z1, zs, np.arange(n)); Z = len(z1); lo = np.floor(ix).astype(int); hi = np.minimum(lo + 1, n - 1)
    g = lambda k: (lambda k: np.clip((a[lo[k]].astype(np.float32) * (1 - np.float32(ix[k] - lo[k])) + a[hi[k]].astype(np.float32) * np.float32(ix[k] - lo[k]) + 1000) / 1400 * 255, 0, 255).astype(np.uint8))(int(np.clip(k, 0, Z - 1))); B = []
    for k in range(Z):
        r = m.predict(np.stack([g(k - 2), g(k), g(k + 2)], -1), imgsz=512, conf=.01, iou=.5, device="cpu", verbose=False)[0]
        for (x1, y1, x2, y2), p in zip(r.boxes.xyxy.numpy(), r.boxes.conf.numpy()): B.append([k, (y1 + y2) / 2, (x1 + x2) / 2, max(x2 - x1, y2 - y1) / 2, p])
    C = [[q["row"], q["col"], q["zi"], q["score"], q["n_slices"]] for q in d.link(np.array(B).reshape(-1, 5), sp[0])]; json.dump(C, open(f, "w")); print(c, Z, len(C), flush=True)
