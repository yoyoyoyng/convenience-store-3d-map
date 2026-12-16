#!/usr/bin/env python3
"""Step 4b: recover the similarity transform used by semantic3d/pipelines/prepare_pointcloud.py
(floor-normal rotation, yaw, shift, scale) - that script saves only parameters, not the matrix.
Its statistical outlier removal is deterministic, so we redo it to get point correspondences
and solve x_aligned = s R x + t by least squares (Umeyama)."""
import json

import numpy as np
import open3d as o3d

src = o3d.io.read_point_cloud("outputs/s04_slam3r/IMG_1195/IMG_1195_images_recon.ply")
dst = np.asarray(o3d.io.read_point_cloud("outputs/s04_slam3r/aligned/IMG_1195_aligned.ply").points)
_, ind = src.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
X = np.asarray(src.points)[ind]
assert len(X) == len(dst), (len(X), len(dst))
mx, my = X.mean(0), dst.mean(0)
Xc, Yc = X - mx, dst - my
U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
R = U @ D @ Vt
s = np.trace(np.diag(S) @ D) / Xc.var(0).sum()
t = my - s * R @ mx
T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = t
err = np.linalg.norm((X @ (s * R).T + t) - dst, axis=1)
print("scale", s, "residual max", err.max(), "mean", err.mean())
json.dump(dict(T_slam_to_aligned=T.tolist(), scale=s, residual_max=float(err.max())),
          open("outputs/s04_slam3r/aligned/T_slam_to_aligned.json", "w"), indent=2)
