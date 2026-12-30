from ultralytics import YOLO; import shutil
m = YOLO("/data/paper17/runs/A_11n_s0/weights/best.pt"); f = m.export(format="onnx", imgsz=512, opset=11, simplify=True, batch=1, dynamic=False, nms=False, device="cpu"); shutil.move(f, "/data/de_tai_10/yolo/y11n_s0.onnx")
