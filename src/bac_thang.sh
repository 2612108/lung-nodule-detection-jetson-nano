#!/bin/bash
# workstation ladder on NLST501, one change at a time, with the locked code. RESULTS STAY UNOPENED until the board boxes are locked. Logs hold box counts: do not read them, use the file count.
cd /data/de_tai_10/src; export OMP_NUM_THREADS=4; Y="nice -n 15 /data/huong5_maisi/venv/bin/python -W ignore chay10.py ../out/nlst_dicom"; F="core=96x96x64 mar=16x16x8 gate=1 mode=fast w=../out/full.pt"
$Y ../out/bac1_fp32_all $F half=0 skip=0 > ../out/bac1.log 2>&1; $Y ../out/bac2_fp32_lung $F half=0 skip=1 > ../out/bac2.log 2>&1; $Y ../out/bac3_fp16_lung $F half=1 skip=1 > ../out/bac3.log 2>&1
for d in bac1_fp32_all bac2_fp32_lung bac3_fp16_lung; do echo $d $(ls ../out/$d/*.json | wc -l) errors $(grep -L '"err": ""' ../out/$d/*.json | wc -l); find ../out/$d -name '*.json' | sort | xargs md5sum > ../LOCK_$d.md5; done
