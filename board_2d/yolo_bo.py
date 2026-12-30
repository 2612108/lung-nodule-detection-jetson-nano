"""Bài 10, amendment A-2, arm Y: the 2D detector on one scan, from DICOM to linked candidates. Works with TensorRT (board) or onnxruntime/cv-free CPU check.
argv: dicom_dir out.json onnx [trt|ort]. Same steps as detect.py of the 2D study: 1-mm slices, window -1000..400, 2.5D input (z-2, z, z+2), conf 0.01, IoU 0.5, slice linking."""
import sys, os, json, time, numpy as np; t00 = time.time(); from det10 import read_dicom
D, OUT, F, BE = sys.argv[1:5]
class TRT:
    def __init__(s, f):
        import tensorrt as trt, ctypes; s.C = ctypes; g = f.replace(".onnx", "_fp16.trt"); lg = trt.Logger(trt.Logger.ERROR)
        if not os.path.exists(g):
            b = trt.Builder(lg); net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)); p = trt.OnnxParser(net, lg)
            if not p.parse(open(f, "rb").read()): print([str(p.get_error(i)) for i in range(p.num_errors)]); sys.exit(1)
            c = b.create_builder_config(); c.max_workspace_size = 1 << 28; c.set_flag(trt.BuilderFlag.FP16); open(g, "wb").write(bytes(b.build_serialized_network(net, c)))
        s.e = trt.Runtime(lg).deserialize_cuda_engine(open(g, "rb").read()); s.k = s.e.create_execution_context(); s.u = ctypes.CDLL("libcudart.so.10.2"); s.sh = [tuple(s.e.get_binding_shape(i)) for i in range(2)]; s.B = [s.al(int(np.prod(q)) * 4) for q in s.sh]; s.o = np.empty(s.sh[1], np.float32)
    def al(s, n): q = s.C.c_void_p(); assert s.u.cudaMalloc(s.C.byref(q), s.C.c_size_t(n)) == 0; return q.value
    def cp(s, a, b, n, k): assert s.u.cudaMemcpy(s.C.c_void_p(a), s.C.c_void_p(b), s.C.c_size_t(n), k) == 0
    def __call__(s, x): x = np.ascontiguousarray(x); s.cp(s.B[0], x.ctypes.data, x.nbytes, 1); assert s.k.execute_v2(s.B); s.cp(s.o.ctypes.data, s.B[1], s.o.nbytes, 2); return s.o
class ORT:
    def __init__(s, f): import onnxruntime as o; q = o.SessionOptions(); q.intra_op_num_threads = 4; s.s = o.InferenceSession(f, q, providers=["CPUExecutionProvider"]); s.n = s.s.get_inputs()[0].name
    def __call__(s, x): return s.s.run(None, {s.n: x})[0]
def post(o):   # 1 x 5 x N, (cx, cy, w, h, conf)
    p = o[0].T; p = p[p[:, 4] > .01]
    if not len(p): return p
    b = np.c_[p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2, p[:, 4]].astype(np.float64); b = b[np.argsort(-b[:, 4], kind="stable")]; a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]); K = []; i = np.arange(len(b))
    while len(i) and len(K) < 300:
        k = i[0]; K.append(k); i = i[1:]; w = np.clip(np.minimum(b[k, 2], b[i, 2]) - np.maximum(b[k, 0], b[i, 0]), 0, None) * np.clip(np.minimum(b[k, 3], b[i, 3]) - np.maximum(b[k, 1], b[i, 1]), 0, None); i = i[w / (a[k] + a[i] - w) <= .5]
    return b[K]
def link(B, sp):
    if not len(B): return []
    B = B[np.argsort(B[:, 0], kind="stable")]; T, op = [], []
    for z in np.unique(B[:, 0]):
        c = B[B[:, 0] == z]; new = []; used = set()
        for t in op:
            l = t[-1]
            if z - l[0] > 1: T.append(t); continue
            d = np.hypot(c[:, 1] - l[1], c[:, 2] - l[2]) * sp; h = np.maximum(np.maximum(c[:, 3], l[3]) * sp, 3.); ok = [i for i in np.argsort(d) if d[i] <= h[i] and i not in used]
            if ok: used.add(ok[0]); t.append(c[ok[0]]); new.append(t)
            else: T.append(t)
        new += [[c[i]] for i in range(len(c)) if i not in used]; op = new
    R = []
    for t in T + op: a = np.array(t); w = a[:, 4]; R.append([float((a[:, j] * w).sum() / w.sum()) for j in (1, 2, 0)] + [float(w.max()), len(a)])
    return R
net = (TRT if BE == "trt" else ORT)(F); tl = time.time() - t00; t = time.time(); a, og, sp = read_dicom(D); tr = time.time() - t; assert a.shape[1:] == (512, 512), a.shape
n = a.shape[0]; zs = np.arange(n) * sp[2]; z1 = np.arange(0, zs[-1] + 1e-6, 1.); ix = np.interp(z1, zs, np.arange(n)); Z = len(z1); S = {}
def sl(k):   # one 1-mm slice, windowed to 8 bits
    k = min(max(k, 0), Z - 1)
    if k not in S: lo = int(ix[k]); hi = min(lo + 1, n - 1); w = np.float32(ix[k] - lo); S[k] = np.clip((a[lo].astype(np.float32) * (1 - w) + a[hi].astype(np.float32) * w + 1000.) / 1400. * 255., 0, 255).astype(np.uint8)
    return S[k]
B = []; tn = 0.
for k in range(Z):
    x = np.stack([sl(k + 2), sl(k), sl(k - 2)])[None].astype(np.float32) / 255.; S.pop(k - 3, None); q = time.time(); o = net(x); tn += time.time() - q   # channel order as ultralytics feeds it (reversed)
    B += [[k, (y0 + y1) / 2, (x0 + x1) / 2, max(x1 - x0, y1 - y0) / 2, c] for x0, y0, x1, y1, c in post(o)]
C = link(np.array(B).reshape(-1, 5), sp[0]); J = dict(case=os.path.basename(os.path.normpath(D)), sec=time.time() - t, load=tl, read=tr, net=tn, slices=Z, cand=C, err=""); json.dump(J, open(OUT, "w")); print(J["case"], Z, "slices", len(C), "cand sec %.1f net %.1f load %.1f" % (J["sec"], tn, tl))
