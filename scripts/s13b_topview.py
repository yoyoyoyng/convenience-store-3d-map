"""Top view of the joint SfM model: gravity from mean camera up-vector, height-filtered points + camera centres per video."""
import sys, json, numpy as np, pycolmap, cv2
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
run = sys.argv[1] if len(sys.argv) > 1 else "all"
d = ROOT / "outputs/s13_sfm" / run
rec = pycolmap.Reconstruction(str(d / "sparse/0"))
C, Y, V = [], [], []
for im in rec.images.values():
    c = im.cam_from_world; c = c() if callable(c) else c
    M = np.asarray(c.matrix()); R, t = M[:, :3], M[:, 3]
    C.append(-R.T @ t); Y.append(R.T @ np.array([0, 1, 0.])); V.append(im.name.split("/")[0])
C, Y = np.array(C), np.array(Y)
up = -Y.mean(0); up /= np.linalg.norm(up)
P = np.array([p.xyz for p in rec.points3D.values()]); col = np.array([p.color for p in rec.points3D.values()])
# basis
a = np.cross(up, [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(up, a)
B = np.stack([a, b, up])
pc, cc = P @ B.T, C @ B.T
# robust: drop cameras far from the median (close-up segments that global SfM placed badly)
dist = np.linalg.norm(cc - np.median(cc, 0), axis=1)
ok = dist < 10
outl = sorted(np.array([n for n in V])[~ok].tolist())
names = [im.name for im in rec.images.values()]
bad = [n for n, o in zip(names, ok) if not o]
cc, V = cc[ok], [v for v, o in zip(V, ok) if o]
lo3, hi3 = cc.min(0) - 2, cc.max(0) + 2
pin = np.all((pc >= lo3) & (pc <= hi3), 1)
cam_h = np.median(cc[:, 2])
keep = pin & (pc[:, 2] > cam_h - 1.6) & (pc[:, 2] < cam_h + 0.6)   # in SfM units; cam height ~1.4m so rough
lo, hi = np.percentile(np.r_[pc[keep, :2], cc[:, :2]], [1, 99], axis=0)
S = 900 / (hi - lo).max()
img = np.full((1000, 1000, 3), 255, np.uint8)
def px(xy): return ((xy - lo) * S + 50).astype(int)
for (x, y), c in zip(px(pc[keep, :2]), col[keep]):
    if 0 <= x < 1000 and 0 <= y < 1000: img[y, x] = c[::-1]
cols = {"IMG_1195": (0, 0, 255), "IMG_1197": (0, 160, 0), "IMG_1198": (255, 0, 0), "IMG_1199_3": (0, 140, 255), "IMG_1199_4": (200, 0, 200)}
for (x, y), v in zip(px(cc[:, :2]), V): cv2.circle(img, (int(x), int(y)), 3, cols.get(v, (0, 0, 0)), -1)  # re-shoot videos: black
for i, (v, c) in enumerate(cols.items()): cv2.putText(img, v, (10, 20 + 18 * i), 0, 0.5, c, 1)
cv2.imwrite(str(d / "topview.png"), img)
json.dump(dict(up=up.tolist(), basis=B.tolist(), cam_height_med=float(cam_h), outlier_images=bad), open(d / "gravity.json", "w"))
print("outlier cams", len(bad), "up", up, "cam spread", np.ptp(cc, 0))
