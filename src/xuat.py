import sys, torch, copy, time; sys.path.insert(0, "/data/de_tai_10/src"); from net10 import *
torch.set_num_threads(4); n = net(); r = Flat(n); q = copy.deepcopy(n); swap(q); q = Flat(q)
print("params M", sum(p.numel() for p in n.parameters()) / 1e6)
for t in sys.argv[1:]:
    sz = tuple(int(v) for v in t.split("x")); x = torch.rand(1, 1, *sz)
    with torch.no_grad(): a, b = r(x), q(x)
    print(t, [tuple(o.shape) for o in a], "maxdiff", max(float((u - v).abs().max()) for u, v in zip(a, b)))
    torch.onnx.export(q, x, f"/data/de_tai_10/gate/r_{t}.onnx", opset_version=11, input_names=["x"], output_names=[f"o{i}" for i in range(len(a))], dynamo=False, do_constant_folding=True)
