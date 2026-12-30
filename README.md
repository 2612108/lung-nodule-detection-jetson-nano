# Lung nodule detection in complete chest CT scans on a 4-GB embedded board

Code, dated plans, and per-scan results for the manuscript "Lung nodule detection in complete chest CT scans on a 4-GB embedded board: time and accuracy of a 3D detector for settings with limited computing" (Quang-Tuyen Lai, Thanh-Nghia Nguyen; HCM-UTE).

- `src/`: `bo_net.py` (3x3x3 convolution written as one 2D convolution), `det10.py` (pipeline: DICOM reading, lung region, tiles, gated box head, merging), `chay10.py` (runner, one process per scan), `lib10.py` (scoring and bootstrap), `phan_tich10.py` (locked main analysis), `bac_pt10.py` (workstation ladder), `moc_*.py` and `lon_bo.sh` (timing on the board).
- `board_2d/`: export and board run of the 2D YOLO11n comparison.
- `plans/`: protocol, amendments, and checksums (in Vietnamese). `LOCK_A4.md5` seals a plan that was not run; the note at the end of `SUA_DOI_A4.md` was added after the seal.
- `results/`: boxes, scores, and time of each scan. `board_nlst/` is the main run of 492 scans; `board_timing/` holds the development scans; `thu_tu.json` maps the case number to the series UID; `gom.json` collects all arms.

Images and network weights are not included. NLST images and annotations: The Cancer Imaging Archive. Navarra cohort: Zenodo. Detector weights: MONAI model zoo, `lung_nodule_ct_detection` 0.6.11. Paths in the scripts refer to the authors' machines and must be changed.

This is research code. It is not a medical device and was not tested on African scans or in a hospital.
