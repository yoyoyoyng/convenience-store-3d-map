#!/usr/bin/env python3
"""Step 19 (photoreal track): export the trained 3DGS for the web viewer.

* ceiling removed (y > --y_max) so the store can be looked at from above (dollhouse view)
* cropped to the camera region + margin (drops background floaters)
* near-transparent / huge gaussians dropped, the rest ranked by opacity x volume and capped at --max_n (mobile)
* written as .splat (32 B / gaussian: xyz f32, scale f32, rgba u8, quat u8), the format GaussianSplats3D loads

Output: web3d/data/scene.splat, outputs/s19_store/splat_export.json
"""
import argparse, json
from pathlib import Path
import os
RUN = os.environ.get("STORE_RUN", "all")  # SfM / 3DGS run name (all = first 5 videos, all2 = + re-shoot videos)
DETAIL_VIDEOS = os.environ.get("STORE_VIDEOS", "IMG_1197 IMG_1198 IMG_1199_3 IMG_1199_4").split()

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--gs", default=f"outputs/s14_3dgs/{RUN}/point_cloud.ply")
ap.add_argument("--out", default="web3d/data/scene.splat")
ap.add_argument("--y_max", type=float, default=1.95)
ap.add_argument("--margin", type=float, default=0.8)
ap.add_argument("--y_min", type=float, default=-0.05, help="below = reflections of the glossy floor")
ap.add_argument("--min_op", type=float, default=0.2)
ap.add_argument("--max_scale", type=float, default=0.12)
ap.add_argument("--max_n", type=int, default=1_000_000)
ap.add_argument("--aisle_clear", type=float, default=-1.0,
                help="m: outside every fixture footprint (+ --fixture_pad) drop gaussians higher than this "
                     "(aisles / beyond the walls hold nothing but floor, which the viewer also draws as a plane)")
ap.add_argument("--no_aisle_clear", action="store_true")
ap.add_argument("--fixture_pad", type=float, default=0.05)
ap.add_argument("--store", default="outputs/s19_store/store.json")
ap.add_argument("--extra_fixtures", default="", help="optional extra fixture polygons for the aisle mask (s18 ones cover aisles, so off)")
ap.add_argument("--floor_band", type=float, default=0.12, help="m: large flat gaussians allowed this close to the floor")
a = ap.parse_args()

raw = open(ROOT / a.gs, "rb").read()
he = raw.index(b"end_header\n") + len(b"end_header\n")
props = [l.split()[-1].decode() for l in raw[:he].split(b"\n") if l.startswith(b"property")]
D = np.frombuffer(raw[he:], np.float32).reshape(-1, len(props)); c = {p: i for i, p in enumerate(props)}
xyz = D[:, [c["x"], c["y"], c["z"]]]
op = 1 / (1 + np.exp(-D[:, c["opacity"]]))
sc = np.exp(D[:, [c["scale_0"], c["scale_1"], c["scale_2"]]])
rgb = np.clip(0.5 + 0.28209479177387814 * D[:, [c["f_dc_0"], c["f_dc_1"], c["f_dc_2"]]], 0, 1)
q = D[:, [c["rot_0"], c["rot_1"], c["rot_2"], c["rot_3"]]]
q = q / np.linalg.norm(q, axis=1, keepdims=True)

W = json.load(open(ROOT / f"outputs/s16_world/{RUN}/world.json"))
import pycolmap  # camera region in world frame
rec = pycolmap.Reconstruction(str(ROOT / f"outputs/s13_sfm/{RUN}/sparse/0"))
bad = set(W["outlier_images"]); R, t, s = np.array(W["R"]), np.array(W["t"]), W["s"]
C = []
for im in rec.images.values():
    if im.name in bad:
        continue
    cf = im.cam_from_world; cf = cf() if callable(cf) else cf; M = np.asarray(cf.matrix())
    C.append(s * R @ (-M[:, :3].T @ M[:, 3]) + t)
C = np.array(C)
lo, hi = C.min(0) - a.margin, C.max(0) + a.margin
keep = (xyz[:, 1] < a.y_max) & (xyz[:, 1] > a.y_min) & np.all((xyz[:, [0, 2]] > lo[[0, 2]]) & (xyz[:, [0, 2]] < hi[[0, 2]]), 1)
# large gaussians are mostly floaters seen from above - except the flat floor ones (y ~ 0), which are kept
keep &= (op > a.min_op) & ((sc.max(1) < a.max_scale) | ((np.abs(xyz[:, 1]) < a.floor_band) & (sc.max(1) < 0.5)))
# aisles are empty air: whatever floats there above the floor is a reconstruction artefact
n_aisle = 0
if not a.no_aisle_clear:
    import cv2
    polys = [f["polygon"] for f in json.load(open(ROOT / a.store))["fixtures"]]
    if a.extra_fixtures and (ROOT / a.extra_fixtures).exists():
        polys += [f["polygon"] for f in json.load(open(ROOT / a.extra_fixtures))["fixtures"]]
    g = 0.05; ox, oz = lo[0], lo[2]
    H, Wd = int((hi[2] - oz) / g) + 1, int((hi[0] - ox) / g) + 1
    m = np.zeros((H, Wd), np.uint8)
    for P in polys:
        P = np.asarray(P, float)
        cv2.fillPoly(m, [np.round(np.c_[(P[:, 0] - ox) / g, (P[:, 1] - oz) / g]).astype(np.int32)], 1)
    k = int(round(a.fixture_pad / g)) * 2 + 1
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ix = np.clip(((xyz[:, 0] - ox) / g).astype(int), 0, Wd - 1); iz = np.clip(((xyz[:, 2] - oz) / g).astype(int), 0, H - 1)
    aisle = (m[iz, ix] == 0) & (xyz[:, 1] > a.aisle_clear)
    n_aisle = int((keep & aisle).sum()); keep &= ~aisle
    dbg = cv2.cvtColor(m * 90, cv2.COLOR_GRAY2BGR)  # kept gaussians above the floor, top view, over the mask
    up = keep & (xyz[:, 1] > a.aisle_clear)
    dbg[iz[up], ix[up]] = (0, 0, 255)
    cv2.imwrite(str(ROOT / "outputs/s19_store/aisle_mask.png"), cv2.flip(dbg, 0) if False else dbg)
imp = op * sc.prod(1) ** (1 / 3)
idx = np.nonzero(keep)[0]
idx = idx[np.argsort(-imp[idx])][: a.max_n]
buf = np.zeros(len(idx), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
buf["p"] = xyz[idx]; buf["s"] = sc[idx]
buf["c"] = np.round(np.c_[rgb[idx], op[idx]] * 255).clip(0, 255)
buf["r"] = np.round(q[idx] * 128 + 128).clip(0, 255)
out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
buf.tofile(out)
info = dict(source=a.gs, total=int(len(xyz)), after_crop_filter=int(keep.sum()), removed_aisle=n_aisle, exported=int(len(idx)),
            size_mb=round(out.stat().st_size / 1e6, 1), params=vars(a))
(ROOT / "outputs/s19_store").mkdir(parents=True, exist_ok=True)
json.dump(info, open(ROOT / "outputs/s19_store/splat_export.json", "w"), indent=1)
print(info)
