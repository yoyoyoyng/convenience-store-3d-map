"""Per detail frame: observed-shelf location (median of its triangulated SfM points, gravity frame) + CLIP zone (s08c).
Output: outputs/s15_sfm_plan/<run>/zone_targets.json, zones_topview.png"""
import json, sys, numpy as np, pycolmap, cv2
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
run = sys.argv[1] if len(sys.argv) > 1 else "all"
sd = ROOT / "outputs/s13_sfm" / run
g = json.load(open(sd / "gravity.json")); B = np.array(g["basis"]); bad = set(g["outlier_images"])
rec = pycolmap.Reconstruction(str(sd / "sparse/0"))
zones = {}
for v in ["IMG_1197", "IMG_1198", "IMG_1199_3", "IMG_1199_4"]:
    zones[v] = json.load(open(ROOT / f"outputs/s08_registration/zones_{v}.json"))["frames"]
rows = []
for im in rec.images.values():
    v, f = im.name.split("/")
    if im.name in bad or v not in zones or f not in zones[v]:
        continue
    ids = [p.point3D_id for p in im.points2D if p.has_point3D()]
    if len(ids) < 30:
        continue
    X = np.array([rec.points3D[i].xyz for i in ids]) @ B.T
    c = im.cam_from_world; c = c() if callable(c) else c; M = np.asarray(c.matrix())
    rows.append(dict(name=im.name, zone=zones[v][f]["zone"], pmax=max(zones[v][f]["probs"]),
                     target=np.median(X, 0).tolist(), cam=(B @ (-M[:, :3].T @ M[:, 3])).tolist()))
out = ROOT / "outputs/s15_sfm_plan" / run; out.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(out / "zone_targets.json", "w"))
T = np.array([r["target"] for r in rows]); Cc = np.array([r["cam"] for r in rows])
lo, hi = np.percentile(np.r_[T, Cc][:, :2], [1, 99], 0); S = 900 / (hi - lo).max()
img = np.full((1000, 1000, 3), 255, np.uint8)
occ = cv2.imread(str(sd / "topview.png"))
col = dict(ramen=(0, 0, 255), drinks=(255, 0, 0), bag_snacks=(0, 160, 0), household=(200, 0, 200),
           chilled_food=(255, 200, 0), sweets=(0, 140, 255), counter=(0, 0, 0))
P = np.array([p.xyz for p in rec.points3D.values()]) @ B.T
P = P[np.all((P[:, :2] > lo - 1) & (P[:, :2] < hi + 1), 1)]
for x, y in ((P[::3, :2] - lo) * S + 50).astype(int):
    if 0 <= x < 1000 and 0 <= y < 1000: img[y, x] = (200, 200, 200)
for r in rows:
    x, y = ((np.array(r["target"][:2]) - lo) * S + 50).astype(int)
    cv2.circle(img, (int(x), int(y)), 4, col[r["zone"]], -1)
for i, (k, c) in enumerate(col.items()): cv2.putText(img, k, (10, 20 + 20 * i), 0, 0.6, c, 2)
cv2.imwrite(str(out / "zones_topview.png"), img)
import collections
print(len(rows), collections.Counter(r["zone"] for r in rows))
