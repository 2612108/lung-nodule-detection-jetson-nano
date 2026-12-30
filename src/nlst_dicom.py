"""NLST501 volumes (NIfTI) -> one DICOM file per slice, random run order fixed by default_rng(20261227). No outcome is read. One scan at a time."""
import sys, os, csv, json, numpy as np, SimpleITK as sitk; sys.path.insert(0, "/data/de_tai_10/src"); sys.argv = sys.argv[:1]; from dev_xuat import ghi
V = "/data/lung_shared/z440_data/nlst_full"; O = "/data/de_tai_10/out/nlst_dicom"; os.makedirs(O, exist_ok=True); sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
S = sorted({r["series"] for r in csv.DictReader(open(f"{V}/meta/nlst501_refs.csv"))}); assert len(S) == 492; P = np.random.default_rng(20261227).permutation(492); M = {f"{k:03d}": S[i] for k, i in enumerate(P)}; json.dump(M, open("/data/de_tai_10/out/thu_tu.json", "w"), indent=0)
for k, s in M.items():
    if os.path.exists(f"{O}/{k}.ok"): continue
    if os.statvfs("/data").f_bavail * os.statvfs("/data").f_frsize < 60e9: print("STOP disk"); break
    im = sitk.ReadImage(f"{V}/volumes/{s}.nii.gz"); import shutil; shutil.rmtree(f"{O}/{k}", ignore_errors=True); ghi(im, f"{O}/{k}"); r = sitk.ImageSeriesReader(); r.SetFileNames(sorted(f"{O}/{k}/{f}" for f in os.listdir(f"{O}/{k}"))); b = r.Execute(); im = sitk.DICOMOrient(im, "LPS")
    A, B = sitk.GetArrayViewFromImage(im), sitk.GetArrayViewFromImage(b); assert A.shape == B.shape and np.array_equal(np.asarray(A).astype(np.int16), np.asarray(B).astype(np.int16)) and np.allclose(im.GetOrigin(), b.GetOrigin(), atol=1e-3) and np.allclose(im.GetSpacing(), b.GetSpacing(), atol=1e-3), (k, im.GetSpacing(), b.GetSpacing(), im.GetOrigin(), b.GetOrigin())
    open(f"{O}/{k}.ok", "w").write(json.dumps([im.GetSize(), im.GetSpacing(), im.GetOrigin()])); print(k, im.GetSize(), flush=True)
print("DICOM DONE", len([f for f in os.listdir(O) if f.endswith(".ok")]))
