#!/usr/bin/env python3
"""Step 18 (photoreal track): shelf / fridge fixtures from the trained 3DGS (dense, world frame).

Gaussian centres (opacity > --min_op, small scale) are written as a z-up cloud (x_w, z_w, y_w) and passed to the
existing geometric extractor s05b (occupancy -> components -> line split -> oriented rectangles).
Rectangles are converted back to world x/z polygons.

Output: outputs/s18_fixtures/<run>/{splat_zup.ply, fixtures.json (s05b), fixtures_topview.png, fixtures_world.json}
"""
import argparse, json, subprocess, sys
from pathlib import Path
import os
RUN = os.environ.get("STORE_RUN", "all")  # SfM / 3DGS run name (all = first 5 videos, all2 = + re-shoot videos)
DETAIL_VIDEOS = os.environ.get("STORE_VIDEOS", "IMG_1197 IMG_1198 IMG_1199_3 IMG_1199_4").split()

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--gs", default=f"outputs/s14_3dgs/{RUN}/point_cloud.ply")
ap.add_argument("--run", default=RUN)
ap.add_argument("--min_op", type=float, default=0.5)
ap.add_argument("--max_scale", type=float, default=0.05, help="m, largest gaussian axis")
ap.add_argument("--cell", type=float, default=0.05)
ap.add_argument("--min_pts", type=int, default=25)
ap.add_argument("--z_lo", type=float, default=0.3)
ap.add_argument("--z_hi", type=float, default=1.8)
a = ap.parse_args()
out = ROOT / "outputs/s18_fixtures" / a.run; out.mkdir(parents=True, exist_ok=True)

raw = open(ROOT / a.gs, "rb").read()
hdr_end = raw.index(b"end_header\n") + len(b"end_header\n")
props = [l.split()[-1].decode() for l in raw[:hdr_end].split(b"\n") if l.startswith(b"property")]
D = np.frombuffer(raw[hdr_end:], np.float32).reshape(-1, len(props))
col = {p: i for i, p in enumerate(props)}
xyz = D[:, [col["x"], col["y"], col["z"]]]
op = 1 / (1 + np.exp(-D[:, col["opacity"]]))
sc = np.exp(D[:, [col["scale_0"], col["scale_1"], col["scale_2"]]]).max(1)
rgb = np.clip(0.5 + 0.28209479 * D[:, [col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]]], 0, 1)
m = (op > a.min_op) & (sc < a.max_scale)
print(f"gaussians {len(xyz)}, kept {m.sum()}")
pc = o3d.geometry.PointCloud()
pc.points = o3d.utility.Vector3dVector(xyz[m][:, [0, 2, 1]].astype(np.float64))   # z-up for s05b (x, z_w, y_w)
pc.colors = o3d.utility.Vector3dVector(rgb[m].astype(np.float64))
ply = out / "splat_zup.ply"
o3d.io.write_point_cloud(str(ply), pc)
subprocess.run([sys.executable, str(ROOT / "scripts/s05b_extract_shelves.py"), "--ply", str(ply), "--out", str(out),
                "--cell", str(a.cell), "--min_pts", str(a.min_pts), "--z_lo", str(a.z_lo), "--z_hi", str(a.z_hi),
                "--spatiallm"], check=True, cwd=ROOT)
fx = json.load(open(out / "fixtures.json"))
res = []
for f in fx["fixtures"]:
    c, s_ = np.cos(f["yaw"]), np.sin(f["yaw"])
    u, v = np.array([c, s_]), np.array([-s_, c])
    ctr = np.array([f["cx"], f["cy"]])
    L, Dp = f["length"] / 2, f["depth"] / 2
    poly = [ctr + u * L + v * Dp, ctr - u * L + v * Dp, ctr - u * L - v * Dp, ctr + u * L - v * Dp]
    res.append(dict(id=f["id"], center=[float(ctr[0]), float(ctr[1])], length=f["length"], depth=f["depth"],
                    yaw=f["yaw"], height=f["z_top"], n_points=f["n_points"],
                    polygon=[[round(float(p[0]), 3), round(float(p[1]), 3)] for p in poly],
                    axis=[(ctr + u * L).round(3).tolist(), (ctr - u * L).round(3).tolist()]))
json.dump(dict(note="world x/z (metres); y up; polygons from s05b on splat centres", fixtures=res),
          open(out / "fixtures_world.json", "w"), indent=1)
print("fixtures", len(res))
