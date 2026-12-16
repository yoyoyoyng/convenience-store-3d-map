#!/usr/bin/env python3
"""Step 8a: re-extract the overview-video frames used by SLAM3R at higher resolution
(same frame indices as outputs/s03_frames/IMG_1195/frames.csv) for feature matching."""
import argparse
import csv
from pathlib import Path

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--video", default="data/videos/IMG_1195.MOV")
ap.add_argument("--frames_csv", default="outputs/s03_frames/IMG_1195/frames.csv")
ap.add_argument("--out", default="outputs/s08_registration/overview_hr")
ap.add_argument("--long_side", type=int, default=1440)
a = ap.parse_args()

rows = [r for r in csv.DictReader(open(a.frames_csv)) if r["decision"] == "kept"]
want = {int(r["frame_idx"]): r["file"] for r in rows}
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(a.video)
i, last = 0, max(want)
while i <= last:
    if i in want:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]; s = a.long_side / max(h, w)
        cv2.imwrite(str(out / want[i]), cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    else:
        cap.grab()
    i += 1
print(len(list(out.glob("*.jpg"))), "frames written to", out)
