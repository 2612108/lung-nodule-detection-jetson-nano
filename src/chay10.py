# run on the board: every DICOM folder of a list -> boxes + times. argv: in_dir out_dir [key=value ...]
import sys, os, json, time, gc, numpy as np, torch
t00 = time.time(); from det10 import *; D, O = sys.argv[1:3]; kw = dict(a.split("=") for a in sys.argv[3:]); os.makedirs(O, exist_ok=True); g = lambda k, d: kw.get(k, d); tp = lambda s: tuple(int(v) for v in s.split("x"))
net = load(g("w", "full.pt"), int(g("width", 256)), int(g("depth", 4)), g("half", "1") == "1", g("mode", "fast")); torch.backends.cudnn.benchmark = False; net = set_gn(net, g("gn", "")) if g("gn", "") else net; print("load s", round(time.time() - t00, 1), flush=True)
import ctypes; trim = ctypes.CDLL("libc.so.6").malloc_trim   # gives freed memory back between scans
def temp():
    try: return [int(open("/sys/devices/virtual/thermal/thermal_zone%d/temp" % i).read()) / 1000. for i in (1, 2)] + [int(open("/sys/devices/57000000.gpu/devfreq/57000000.gpu/cur_freq").read()) / 1e6]
    except Exception: return []
n0 = len(os.listdir(O))
for c in sorted(os.listdir(D)):
    f = os.path.join(O, c + ".json")
    if os.path.exists(f) or not os.path.isdir(os.path.join(D, c)): continue
    if int(g("max", 0)) and len(os.listdir(O)) >= n0 + int(g("max", 0)): break
    I = {}; t = time.time(); torch.cuda.reset_peak_memory_stats()
    try: a, og, sp = read_dicom(os.path.join(D, c)); tr = time.time() - t; b = detect(net, a, og, sp, tp(g("core", "96x96x64")), tp(g("mar", "16x16x8")), g("gate", "1") == "1", g("skip", "1") == "1", I); I["T"]["read"] = tr; J = dict(case=c, shape=a.shape, sp=sp, boxes=b.round(4).tolist(), err="", **I)
    except RuntimeError as e: J = dict(case=c, boxes=[], err=str(e)[:300], **I)
    J["sec"] = time.time() - t; J["gpu_mb"] = torch.cuda.max_memory_allocated() >> 20; J["temp"] = temp()
    try: M = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo")}; J["swap_mb"] = M["SwapTotal"] - M["SwapFree"]; J["ram_free_mb"] = int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) >> 10
    except Exception: pass
    open(f + ".tmp", "w").write(json.dumps(J)); os.replace(f + ".tmp", f); print(c, J.get("shape"), "boxes", len(J["boxes"]), "sec %.1f" % J["sec"], {k: round(v, 1) for k, v in I.get("T", {}).items()}, "tiles", I.get("tiles"), "reg", I.get("reg"), "gpu MB", J["gpu_mb"], J["temp"], "free", J.get("ram_free_mb"), "swap", J.get("swap_mb"), J["err"], flush=True); a = None; gc.collect(); torch.cuda.empty_cache(); trim(0)
print("CHAY10 DONE", flush=True)
