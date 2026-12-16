#!/usr/bin/env python3
"""Step 17 (photoreal track): product 3-D positions from the joint SfM (replaces s08 SLAM3R+homography lookup).

For every YOLO box of a detail frame (s07 linked output, same 1080x1920 images as the SfM input), take the SfM
keypoints of that image that have a triangulated 3-D point and fall inside the (10 % shrunk) box; position =
robust median (2-pass, drop points > 0.25 m from the first median) transformed to the world frame (s16).
Frames flagged as SfM outliers (s13b) are skipped.

Output: outputs/s17_products/products3d_<video>.json  {frame: [{box, xyz, n_pts, spread}]}
        outputs/s17_products/summary.json
"""
import argparse, json
from pathlib import Path
import os
RUN = os.environ.get("STORE_RUN", "all")  # SfM / 3DGS run name (all = first 5 videos, all2 = + re-shoot videos)
DETAIL_VIDEOS = os.environ.get("STORE_VIDEOS", "IMG_1197 IMG_1198 IMG_1199_3 IMG_1199_4").split()

import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--run", default=RUN)
ap.add_argument("--videos", nargs="+", default=DETAIL_VIDEOS)
ap.add_argument("--shrink", type=float, default=0.10)
ap.add_argument("--min_pts", type=int, default=3)
a = ap.parse_args()

W = json.load(open(ROOT / "outputs/s16_world" / a.run / "world.json"))
s, R, t = W["s"], np.array(W["R"]), np.array(W["t"])
bad = set(W["outlier_images"])
rec = pycolmap.Reconstruction(str(ROOT / "outputs/s13_sfm" / a.run / "sparse/0"))
by_name = {im.name: im for im in rec.images.values()}
xyz_all = {pid: p.xyz for pid, p in rec.points3D.items()}
out = ROOT / "outputs/s17_products"; out.mkdir(parents=True, exist_ok=True)
summ = {}
for v in a.videos:
    linked = json.load(open(ROOT / f"outputs/s07_ocr/linked_{v}.json"))
    res, n_box, n_3d, n_named, n_named3d, spreads, frames_reg = {}, 0, 0, 0, 0, [], 0
    for f, items in linked.items():
        im = by_name.get(f"{v}/{f}")
        if im is None or im.name in bad:
            res[f] = [dict(box=it["box"], xyz=None, n_pts=0) for it in items]
            n_box += len(items); n_named += sum(bool(it["name"]) for it in items)
            continue
        frames_reg += 1
        kp = [(p.xy, p.point3D_id) for p in im.points2D if p.has_point3D()]
        uv = np.array([k[0] for k in kp]) if kp else np.zeros((0, 2))
        X = (s * np.array([xyz_all[k[1]] for k in kp]) @ R.T + t) if kp else np.zeros((0, 3))
        lst = []
        for it in items:
            x1, y1, x2, y2 = it["box"]
            dx, dy = (x2 - x1) * a.shrink, (y2 - y1) * a.shrink
            m = (uv[:, 0] > x1 + dx) & (uv[:, 0] < x2 - dx) & (uv[:, 1] > y1 + dy) & (uv[:, 1] < y2 - dy) if len(uv) else []
            P = X[m] if len(uv) else X
            n_box += 1; n_named += bool(it["name"])
            if len(P) >= a.min_pts:
                med = np.median(P, 0)
                P2 = P[np.linalg.norm(P - med, axis=1) < 0.25]
                if len(P2) >= a.min_pts:
                    med = np.median(P2, 0)
                    sp = float(np.median(np.linalg.norm(P2 - med, axis=1)))
                    lst.append(dict(box=it["box"], xyz=[round(float(c), 4) for c in med], n_pts=int(len(P2)), spread=round(sp, 4)))
                    n_3d += 1; n_named3d += bool(it["name"]); spreads.append(sp)
                    continue
            lst.append(dict(box=it["box"], xyz=None, n_pts=int(len(P))))
        res[f] = lst
    json.dump(res, open(out / f"products3d_{v}.json", "w"))
    summ[v] = dict(frames=len(linked), frames_in_sfm=frames_reg, boxes=n_box, boxes_with_3d=n_3d,
                   frac_3d=round(n_3d / max(n_box, 1), 3), named=n_named, named_with_3d=n_named3d,
                   frac_named_3d=round(n_named3d / max(n_named, 1), 3),
                   median_point_spread_m=round(float(np.median(spreads)), 3) if spreads else None)
    print(v, summ[v], flush=True)
json.dump(summ, open(out / "summary.json", "w"), indent=1)
