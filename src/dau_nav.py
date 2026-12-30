"""development only: Navarra nodule marks (mask components >= 3 mm: center, diameter) and the lung-rule flag of every reference box. -> gate/nav_ref.json"""
import json, zipfile, os, numpy as np, SimpleITK as sitk; from det10 import lung
J = json.load(open("/data/de_tai_ct_bung/out/navarra_all.json")); z = zipfile.ZipFile("/data/navarra/LDCT_data.zip"); N = set(z.namelist()); O = []; G = "/data/de_tai_10/gate/"
def rd(m): p = G + "t.nrrd"; open(p, "wb").write(z.read(m)); im = sitk.ReadImage(p); os.remove(p); return im
for i, j in enumerate(J):
    im = sitk.DICOMOrient(rd(j["case"] + "LDCT.nrrd"), "LPS"); a = sitk.GetArrayFromImage(im).astype(np.int16); og, sp = np.array(im.GetOrigin()), np.array(im.GetSpacing()); m, st, lv, found = lung(a, im.GetSpacing()); b = np.array(j["boxes"], float).reshape(-1, 7); q = np.clip(np.round((b[:, :3] - og) / sp / np.array(st)).astype(int), 0, np.array(m.shape[::-1]) - 1); fl = m[q[:, 2], q[:, 1], q[:, 0]] if found else np.ones(len(b), bool); M = []
    if j["case"] + "LDCT_seg.nrrd" in N:
        cc = sitk.ConnectedComponent(sitk.Cast(rd(j["case"] + "LDCT_seg.nrrd") > 0, sitk.sitkUInt8)); f = sitk.LabelShapeStatisticsImageFilter(); f.Execute(cc); M = [(*f.GetCentroid(l), 2 * (f.GetPhysicalSize(l) * .75 / np.pi) ** (1 / 3)) for l in f.GetLabels()]; M = [k for k in M if k[3] >= 3]
    O.append(dict(marks=M, in_lung=[bool(k) for k in fl], lung_ml=lv, found=bool(found)))
    if i % 40 == 0: print(i, len(M), int(fl.sum()), len(fl), flush=True)
json.dump(O, open(G + "nav_ref.json", "w")); print("NAV", sum(len(o["marks"]) for o in O), "marks; lungs not found", sum(not o["found"] for o in O))
