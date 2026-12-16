#!/usr/bin/env python3
"""Step 6 (validation): COCO YOLO vs SKU-110K YOLO on real shelf frames.

No ground truth exists for our frames, so we report label-free statistics
(detections / image, confidence, fraction of image area covered by boxes,
inference time) and save side-by-side visualisations for visual checking.
COCO has no "product" class, so for COCO we report all classes and the
subset of classes that plausibly correspond to retail items.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

COCO_RETAIL = {"bottle", "cup", "bowl", "wine glass", "banana", "apple", "orange", "sandwich",
               "donut", "cake", "book", "toothbrush", "scissors", "vase", "teddy bear", "pizza",
               "hot dog", "broccoli", "carrot", "clock", "cell phone", "handbag", "backpack"}


def draw(img, boxes, color, title):
    im = img.copy()
    for b in boxes:
        x1, y1, x2, y2 = map(int, b[:4])
        cv2.rectangle(im, (x1, y1), (x2, y2), color, 3)
    cv2.rectangle(im, (0, 0), (im.shape[1], 70), (0, 0, 0), -1)
    cv2.putText(im, title, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_root", default="outputs/s03_frames")
    ap.add_argument("--videos", nargs="+", default=["IMG_1197", "IMG_1198", "IMG_1199_3", "IMG_1199_4"])
    ap.add_argument("--per_video", type=int, default=10)
    ap.add_argument("--out", default="outputs/s06_yolo_compare")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    imgs = []
    for v in args.videos:
        files = sorted((Path(args.frames_root) / v / "images").glob("*.jpg"))
        idx = np.linspace(0, len(files) - 1, args.per_video).astype(int)
        imgs += [files[i] for i in idx]

    configs = [
        ("coco_yolo11s_640", "models/coco_yolo11s.pt", 640),
        ("coco_yolo11s_1280", "models/coco_yolo11s.pt", 1280),
        ("sku_yolo11s_640", "models/sku110k_yolo11s.pt", 640),
        ("sku_yolo11s_1280", "models/sku110k_yolo11s.pt", 1280),
        ("sku_yolov8l_640", "models/sku110k_yolov8l.pt", 640),
        ("sku_yolov8l_1280", "models/sku110k_yolov8l.pt", 1280),
    ]
    colors = {"coco": (0, 0, 255), "sku": (0, 255, 0)}
    per_img = {str(p): {} for p in imgs}
    summary = {}
    vis_boxes = {}
    for name, w, sz in configs:
        model = YOLO(w)
        model.predict(str(imgs[0]), imgsz=sz, conf=args.conf, verbose=False)  # warm-up
        n, confs, cover, retail, t = [], [], [], [], []
        cls_hist = {}
        for p in imgs:
            t0 = time.time()
            r = model.predict(str(p), imgsz=sz, conf=args.conf, max_det=1000, verbose=False)[0]
            t.append(time.time() - t0)
            b = r.boxes.xyxy.cpu().numpy()
            c = r.boxes.conf.cpu().numpy()
            names = [r.names[int(k)] for k in r.boxes.cls.cpu().numpy()]
            for nm in names:
                cls_hist[nm] = cls_hist.get(nm, 0) + 1
            h, wd = r.orig_shape
            mask = np.zeros((h // 4, wd // 4), np.uint8)
            for x1, y1, x2, y2 in (b / 4).astype(int):
                mask[y1:y2, x1:x2] = 1
            n.append(len(b)); confs += c.tolist(); cover.append(mask.mean())
            retail.append(sum(nm in COCO_RETAIL for nm in names) if name.startswith("coco") else len(b))
            per_img[str(p)][name] = len(b)
            vis_boxes[(name, str(p))] = b
        summary[name] = dict(weights=w, imgsz=sz, images=len(imgs),
                             dets_per_img_mean=round(float(np.mean(n)), 1),
                             dets_per_img_median=float(np.median(n)),
                             product_like_dets_per_img=round(float(np.mean(retail)), 1),
                             conf_mean=round(float(np.mean(confs)), 3) if confs else None,
                             box_area_coverage_mean=round(float(np.mean(cover)), 3),
                             ms_per_img=round(1000 * float(np.mean(t)), 1),
                             top_classes=dict(sorted(cls_hist.items(), key=lambda x: -x[1])[:10]))
        print(name, json.dumps({k: v for k, v in summary[name].items() if k != "top_classes"}))

    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "per_image_counts.json").write_text(json.dumps(per_img, indent=2))

    # side-by-side: COCO-1280 | SKU yolo11s-1280 | SKU yolov8l-1280
    for p in imgs[:: max(1, len(imgs) // 12)]:
        img = cv2.imread(str(p))
        panels = []
        for name in ["coco_yolo11s_1280", "sku_yolo11s_1280", "sku_yolov8l_1280"]:
            b = vis_boxes[(name, str(p))]
            panels.append(draw(img, b, colors[name.split("_")[0]], f"{name}: {len(b)}"))
        sbs = np.hstack(panels)
        sbs = cv2.resize(sbs, (sbs.shape[1] // 2, sbs.shape[0] // 2))
        cv2.imwrite(str(out / "vis" / f"{p.parent.parent.name}_{p.stem}.jpg"), sbs, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # markdown table
    lines = ["| config | imgsz | dets/img | product-like dets/img | mean conf | box coverage | ms/img |",
             "|---|---|---|---|---|---|---|"]
    for k, s in summary.items():
        lines.append(f"| {k} | {s['imgsz']} | {s['dets_per_img_mean']} | {s['product_like_dets_per_img']} | "
                     f"{s['conf_mean']} | {s['box_area_coverage_mean']} | {s['ms_per_img']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
