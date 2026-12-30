#!/bin/bash
# board, after the 3D baselines: 2D detector on the 30 development scans, one process per scan. The first call only builds the engine.
. ~/ai/env.sh; cd ~/bai10; pgrep -f "^bash moc_bo.sh" && { echo "3D baselines still running"; exit 1; }; mkdir -p moc/yolo; k=$(ls dev30 | head -1)
[ -f y11n_s0_fp16.trt ] || timeout 3600 python3 yolo_bo.py dev30/$k moc/dung_thu.json y11n_s0.onnx trt || exit 1
for k in $(ls dev30 | shuf --random-source=<(yes 20261229)); do [ -f moc/yolo/$k.json ] || timeout -k 20 1800 python3 yolo_bo.py dev30/$k moc/yolo/$k.json y11n_s0.onnx trt >> moc/log/yolo.log 2>&1 || echo "FAIL $k" >> moc/log/yolo.log; done; echo YOLO_DONE >> moc/log/yolo.log
