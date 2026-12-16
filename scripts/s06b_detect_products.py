#!/usr/bin/env python3
"""Step 6b: product detection on every detail frame with the SKU-110K YOLOv8l weights.
Two scales (640: close-up large packs, 1280: small dense items) merged with class-agnostic NMS.
Output: outputs/s06_detections/<video>.json  {file: [[x1,y1,x2,y2,conf], ...]} (1920-px frame coords)
"""
import argparse
import json
from pathlib import Path

import cv2
import torch
import torchvision
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="models/sku110k_yolov8l.pt")
ap.add_argument("--frames_root", default="outputs/s03_frames")
ap.add_argument("--videos", nargs="+", default=["IMG_1197", "IMG_1198", "IMG_1199_3", "IMG_1199_4"])
ap.add_argument("--out", default="outputs/s06_detections")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--iou", type=float, default=0.5)
ap.add_argument("--vis_every", type=int, default=40)
a = ap.parse_args()

model = YOLO(a.weights)
out = Path(a.out); (out / "vis").mkdir(parents=True, exist_ok=True)
for v in a.videos:
    files = sorted((Path(a.frames_root) / v / "images").glob("*.jpg"))
    res = {}
    for k, f in enumerate(files):
        boxes = []
        for sz in (640, 1280):
            r = model.predict(str(f), imgsz=sz, conf=a.conf, max_det=1000, verbose=False)[0]
            boxes.append(torch.cat([r.boxes.xyxy, r.boxes.conf[:, None]], 1).cpu())
        b = torch.cat(boxes)
        keep = torchvision.ops.nms(b[:, :4], b[:, 4], a.iou)
        b = b[keep]
        res[f.name] = [[round(float(x), 1) for x in row[:4]] + [round(float(row[4]), 3)] for row in b]
        if k % a.vis_every == 0:
            im = cv2.imread(str(f))
            for x1, y1, x2, y2, c in res[f.name]:
                cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                cv2.putText(im, f"{c:.2f}", (int(x1), int(y1) + 25), 0, 0.8, (0, 255, 0), 2)
            cv2.imwrite(str(out / "vis" / f"{v}_{f.stem}.jpg"), cv2.resize(im, None, fx=0.5, fy=0.5))
    (out / f"{v}.json").write_text(json.dumps(res))
    n = [len(x) for x in res.values()]
    print(v, "frames", len(n), "boxes", sum(n), "mean/frame", round(sum(n) / len(n), 1), flush=True)
