#!/usr/bin/env python3
"""Render top / front / side orthographic views of a colored point cloud (PLY) with matplotlib."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

ap = argparse.ArgumentParser()
ap.add_argument("ply")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=400000)
ap.add_argument("--zmax", type=float, default=None, help="drop points above this z in top view (ceiling)")
a = ap.parse_args()

pcd = o3d.io.read_point_cloud(a.ply)
P = np.asarray(pcd.points)
C = np.asarray(pcd.colors) if pcd.has_colors() else np.full_like(P, 0.3)
idx = np.random.default_rng(0).choice(len(P), min(a.n, len(P)), replace=False)
P, C = P[idx], C[idx]
fig, ax = plt.subplots(1, 3, figsize=(24, 8))
top = P[:, 2] < a.zmax if a.zmax is not None else np.ones(len(P), bool)
o = np.argsort(P[top, 2])
ax[0].scatter(P[top][o, 0], P[top][o, 1], c=C[top][o], s=0.3); ax[0].set_title("top (x-y)"); ax[0].set_aspect("equal")
o = np.argsort(-P[:, 1])
ax[1].scatter(P[o, 0], P[o, 2], c=C[o], s=0.3); ax[1].set_title("front (x-z)"); ax[1].set_aspect("equal")
o = np.argsort(P[:, 0])
ax[2].scatter(P[o, 1], P[o, 2], c=C[o], s=0.3); ax[2].set_title("side (y-z)"); ax[2].set_aspect("equal")
plt.tight_layout(); plt.savefig(a.out, dpi=70)
print("bbox min", P.min(0), "max", P.max(0))
