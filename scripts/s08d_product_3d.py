#!/usr/bin/env python3
"""Step 8d: 3-D position of every detected product box.

detail-frame box centre --H--> overview frame pixel (overview_hr, 1440 px)
  --> SLAM3R input crop (resize short side to 224, centre crop 224x224)
  --> registered pointmap of that overview frame (SLAM3R world)  --> aligned frame (z-up, floor z=0)
Up to 5 accepted overview matches are tried; the median of valid lookups is used.
A lookup is valid if the pixel lies inside the 224 crop and pointmap confidence >= --min_conf.
Output: outputs/s08_registration/products3d_<video>.json  {file: [ {box, xyz|null, n_lookups} ]}
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--videos", nargs="+", default=["IMG_1197", "IMG_1198", "IMG_1199_3", "IMG_1199_4"])
ap.add_argument("--reg_dir", default="outputs/s08_registration")
ap.add_argument("--det_dir", default="outputs/s06_detections")
ap.add_argument("--preds", default="outputs/s04_slam3r/IMG_1195/preds_compact.npz")
ap.add_argument("--T", default="outputs/s04_slam3r/aligned/T_slam_to_aligned.json")
ap.add_argument("--min_conf", type=float, default=3.0)
a = ap.parse_args()

z = np.load(a.preds)
pcd = z["registered_pcds"].astype(np.float32)
conf = z["registered_confs"].astype(np.float32)
T = np.array(json.load(open(a.T))["T_slam_to_aligned"])
summary = {}
for v in a.videos:
    rp = Path(a.reg_dir) / f"{v}_reg.json"
    if not rp.exists():
        continue
    reg = json.load(open(rp))
    oh, ow = reg["overview_shape"]
    s224 = 224 / min(oh, ow)
    off_y = (max(oh, ow) * s224 - 224) / 2 if oh > ow else 0
    off_x = (max(oh, ow) * s224 - 224) / 2 if ow > oh else 0
    dets = json.load(open(Path(a.det_dir) / f"{v}.json"))
    out, n_tot, n_ok = {}, 0, 0
    for fr in reg["frames"]:
        boxes = dets.get(fr["file"], [])
        if not boxes:
            continue
        c = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes], np.float32)
        P = [[] for _ in boxes]
        for m in fr["matches"][:5]:
            q = cv2.perspectiveTransform(c.reshape(-1, 1, 2), np.array(m["H"])).reshape(-1, 2)
            u = q[:, 0] * s224 - off_x; vv = q[:, 1] * s224 - off_y
            for i, (uu, v_) in enumerate(zip(u, vv)):
                if 0 <= uu < 224 and 0 <= v_ < 224:
                    ui, vi = int(uu), int(v_)
                    if conf[m["overview_idx"], vi, ui] >= a.min_conf:
                        P[i].append(pcd[m["overview_idx"], vi, ui])
        items = []
        for b, ps in zip(boxes, P):
            n_tot += 1
            if ps:
                w = np.median(np.array(ps), 0)
                xyz = (T[:3, :3] @ w + T[:3, 3]).tolist()
                n_ok += 1
            else:
                xyz = None
            items.append(dict(box=b[:4], xyz=xyz, n_lookups=len(ps),
                              overview_idx=fr["matches"][0]["overview_idx"] if fr["matches"] else None))
        out[fr["file"]] = items
    (Path(a.reg_dir) / f"products3d_{v}.json").write_text(json.dumps(out))
    summary[v] = dict(boxes=n_tot, with_3d=n_ok, ratio=round(n_ok / max(n_tot, 1), 3),
                      frames_registered=sum(bool(f["matches"]) for f in reg["frames"]), frames=len(reg["frames"]))
    print(v, summary[v], flush=True)
(Path(a.reg_dir) / "products3d_summary.json").write_text(json.dumps(summary, indent=2))
