#!/usr/bin/env python3
"""Step 16 (photoreal track): define the web/world frame directly from the joint SfM (no warping to the layout).

The layout fit (s15) was not reliable (layout proportions != real store), so the SfM itself is the map.
World frame (Three.js convention, right-handed): y = up (gravity from camera up-vectors), x/z = dominant wall
directions (Hough on the top-view occupancy), floor at y = 0, origin at the room centre.
Of the 4 yaw choices, the one that puts the CLIP 'ramen' shelves top-left (min x, min z) is taken, i.e. the same
viewing orientation as the store layout (ramen wing top-left). Scale: camera held at ~1.4 m (assumption; only
relative positions matter for the service).

Output: outputs/s16_world/<run>/world.json   X_world = s * R @ X_sfm + t
        outputs/s16_world/<run>/world_topview.png
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--run", default="all")
ap.add_argument("--cam_height", type=float, default=1.4)
a = ap.parse_args()
sd = ROOT / "outputs/s13_sfm" / a.run
g = json.load(open(sd / "gravity.json")); B = np.array(g["basis"]); bad = set(g["outlier_images"])
rec = pycolmap.Reconstruction(str(sd / "sparse/0"))
Cs = []
for im in rec.images.values():
    if im.name in bad:
        continue
    c = im.cam_from_world; c = c() if callable(c) else c; M = np.asarray(c.matrix())
    Cs.append(-M[:, :3].T @ M[:, 3])
Cs = np.array(Cs); Cg = Cs @ B.T
P = np.array([p.xyz for p in rec.points3D.values()]); Pg = P @ B.T
lo3, hi3 = Cg.min(0) - 2, Cg.max(0) + 2
inb = np.all((Pg >= lo3) & (Pg <= hi3), 1)
Pg = Pg[inb]
# floor: lowest dense height level (histogram peak in the lowest 15 %)
h = Pg[:, 2]
cam_h = float(np.median(Cg[:, 2]))
hist, edges = np.histogram(h[h < np.percentile(h, 15)], bins=60)
floor = float(edges[hist.argmax()] + (edges[1] - edges[0]) / 2)
scale = a.cam_height / (cam_h - floor)
# dominant yaw from occupancy edges
band = (h > floor + 0.1 / scale) & (h < cam_h)
xy = Pg[band, :2]
cell = np.ptp(xy, 0).max() / 300
g0 = xy.min(0)
ij = ((xy - g0) / cell).astype(int)
occ = np.zeros(ij.max(0)[::-1] + 1, np.int32); np.add.at(occ, (ij[:, 1], ij[:, 0]), 1)
occ_b = ((occ >= 3) * 255).astype(np.uint8)
lines = cv2.HoughLinesP(occ_b, 1, np.pi / 360, 30, minLineLength=25, maxLineGap=4)
ang = np.array([np.arctan2(l[0][3] - l[0][1], l[0][2] - l[0][0]) for l in lines]) % (np.pi / 2)
w = np.array([np.hypot(l[0][3] - l[0][1], l[0][2] - l[0][0]) for l in lines])
H, E = np.histogram(ang, bins=90, range=(0, np.pi / 2), weights=w)
Hs = np.convolve(np.r_[H[-2:], H, H[:2]], np.ones(5) / 5, "valid")
yaw0 = float((E[Hs.argmax()] + E[1] / 2))
# candidate frames: world x = cos(phi) a + sin(phi) b (grav coords), y = up, z = x × y
zt = json.load(open(ROOT / "outputs/s15_sfm_plan" / a.run / "zone_targets.json"))
ram = np.array([r["target"] for r in zt if r["zone"] == "ramen"])
cen = np.r_[np.percentile(Pg[:, :2], [2, 98], 0).mean(0), floor]
best = None
for k in range(4):
    phi = yaw0 + k * np.pi / 2
    xg = np.array([np.cos(phi), np.sin(phi), 0.0]); yg = np.array([0, 0, 1.0]); zg = np.cross(xg, yg)
    Rg = np.stack([xg, yg, zg])                # grav coords -> world (rows)
    r = (ram - cen) @ Rg.T
    sc = -(np.median(r[:, 0]) + np.median(r[:, 2]))
    if best is None or sc > best[0]:
        best = (sc, phi, Rg)
_, phi, Rg = best
R = Rg @ B                                     # sfm -> world rotation
assert abs(np.linalg.det(R) - 1) < 1e-6
t = -scale * (Rg @ cen)
T = dict(s=float(scale), R=R.tolist(), t=t.tolist(), floor_grav=floor, cam_h_grav=cam_h, yaw_deg=float(np.degrees(phi)),
         cam_height_m_assumed=a.cam_height, outlier_images=sorted(bad),
         note="X_world = s * R @ X_sfm + t  (y up, metres under the camera-height assumption)")
out = ROOT / "outputs/s16_world" / a.run; out.mkdir(parents=True, exist_ok=True)
(out / "world.json").write_text(json.dumps(T, indent=1))

# top view in world frame (x right, z down) with zone targets
W = (scale * (P[inb] @ R.T) + t)
Cw = scale * (Cs @ R.T) + t
lo, hi = np.percentile(W[:, [0, 2]], [1, 99], 0)
S = 900 / (hi - lo).max()
img = np.full((1000, 1000, 3), 255, np.uint8)
sel = (W[:, 1] > 0.1) & (W[:, 1] < 1.9)
for x, y in ((W[sel][:, [0, 2]] - lo) * S + 50).astype(int):
    if 0 <= x < 1000 and 0 <= y < 1000: img[y, x] = (170, 170, 170)
col = dict(ramen=(0, 0, 255), drinks=(255, 0, 0), bag_snacks=(0, 160, 0), household=(200, 0, 200),
           chilled_food=(255, 200, 0), sweets=(0, 140, 255), counter=(0, 0, 0))
for r in zt:
    pw = scale * (Rg @ (np.array(r["target"]) - cen))
    x, y = ((pw[[0, 2]] - lo) * S + 50).astype(int)
    cv2.circle(img, (int(x), int(y)), 3, col[r["zone"]], -1)
for x, y in ((Cw[:, [0, 2]] - lo) * S + 50).astype(int):
    cv2.circle(img, (int(x), int(y)), 1, (0, 200, 200), -1)
for i, (k, c) in enumerate(col.items()): cv2.putText(img, k, (10, 20 + 20 * i), 0, 0.6, c, 2)
gx = np.arange(np.floor(lo[0]), hi[0] + 1)
for v in gx: cv2.line(img, (int((v - lo[0]) * S + 50), 990), (int((v - lo[0]) * S + 50), 980), (0, 0, 0), 1)
cv2.putText(img, "ticks = 1 m", (850, 975), 0, 0.5, (0, 0, 0), 1)
cv2.imwrite(str(out / "world_topview.png"), img)
ext = np.percentile(W[sel], [2, 98], 0)
print(json.dumps(dict(scale=scale, yaw_deg=T["yaw_deg"], floor=floor, room_extent_m=(ext[1] - ext[0]).round(2).tolist())))
