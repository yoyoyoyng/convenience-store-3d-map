#!/usr/bin/env python3
"""Step 5b: geometric fallback for shelf / fridge / counter extraction.

SpatialLM (trained on residential scenes) gives unstable, seed-dependent boxes on our
convenience-store cloud, so fixtures are extracted geometrically:

 1. keep points with fixture height  z in [z_lo, z_hi]  (drops floor and ceiling)
 2. 2-D occupancy histogram on the floor plane (cell = --cell m)
 3. threshold by point density, morphological close/open
 4. connected components -> oriented rectangles (cv2.minAreaRect) = fixtures
 5. per fixture: footprint, height (z 95th pct), mean colour, point count

Also overlays the SpatialLM boxes (if present) for comparison.
Outputs: outputs/s05_spatiallm/fixtures.json, fixtures_topview.png
"""
import argparse
import json
import re
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d


def parse_spatiallm(txt):
    boxes = []
    for m in re.finditer(r"Bbox\((\w+),([-\d.e]+),([-\d.e]+),([-\d.e]+),([-\d.e]+),([-\d.e]+),([-\d.e]+),([-\d.e]+)\)", txt):
        c, x, y, z, a, sx, sy, sz = m.groups()
        boxes.append(dict(cls=c, x=float(x), y=float(y), z=float(z), angle=float(a), sx=float(sx), sy=float(sy), sz=float(sz)))
    return boxes


def rect_corners(cx, cy, sx, sy, ang):
    c, s = np.cos(ang), np.sin(ang)
    pts = np.array([[-sx / 2, -sy / 2], [sx / 2, -sy / 2], [sx / 2, sy / 2], [-sx / 2, sy / 2]])
    return pts @ np.array([[c, s], [-s, c]]) + [cx, cy]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", default="outputs/s04_slam3r/aligned/IMG_1195_aligned.ply")
    ap.add_argument("--out", default="outputs/s05_spatiallm")
    ap.add_argument("--cell", type=float, default=0.04)
    ap.add_argument("--z_lo", type=float, default=0.25)
    ap.add_argument("--z_hi", type=float, default=1.9)
    ap.add_argument("--min_pts", type=int, default=60, help="points per cell to count as occupied")
    ap.add_argument("--close_k", type=int, default=5, help="closing kernel (cells)")
    ap.add_argument("--min_fill", type=float, default=0.45, help="split components whose rect fill ratio is below this")
    ap.add_argument("--merge_angle", type=float, default=15)
    ap.add_argument("--merge_dist", type=float, default=0.6, help="m, perpendicular centre distance")
    ap.add_argument("--merge_overlap", type=float, default=0.3)
    ap.add_argument("--min_area", type=float, default=0.12, help="m^2")
    ap.add_argument("--spatiallm", nargs="*", default=["outputs/s05_spatiallm/layout_object_seed0.txt",
                                                      "outputs/s05_spatiallm/layout_all.txt"])
    a = ap.parse_args()

    pcd = o3d.io.read_point_cloud(a.ply)
    P = np.asarray(pcd.points); C = np.asarray(pcd.colors)
    m = (P[:, 2] > a.z_lo) & (P[:, 2] < a.z_hi)
    Q, QC = P[m], C[m]
    x0, y0 = P[:, 0].min(), P[:, 1].min()
    W = int(np.ceil((P[:, 0].max() - x0) / a.cell)) + 1
    H = int(np.ceil((P[:, 1].max() - y0) / a.cell)) + 1
    ix = ((Q[:, 0] - x0) / a.cell).astype(int); iy = ((Q[:, 1] - y0) / a.cell).astype(int)
    hist = np.zeros((H, W), np.int32)
    np.add.at(hist, (iy, ix), 1)
    occ = (hist >= a.min_pts).astype(np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a.close_k, a.close_k))
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, k, iterations=2)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)

    def split_lines(px, rng, tol_cells=4, min_cells=20):
        """sequential RANSAC line extraction on the pixels of one component -> list of pixel subsets"""
        parts, rest = [], px.copy()
        while len(rest) >= min_cells:
            best = None
            for _ in range(300):
                p1, p2 = rest[rng.choice(len(rest), 2, replace=False)]
                d = p2 - p1; nrm = np.hypot(*d)
                if nrm < 5: continue
                nvec = np.array([-d[1], d[0]]) / nrm
                inl = np.abs((rest - p1) @ nvec) < tol_cells
                if best is None or inl.sum() > best.sum(): best = inl
            if best is None or best.sum() < min_cells: break
            parts.append(rest[best]); rest = rest[~best]
        return parts

    rng = np.random.default_rng(0)
    pieces = []  # (component id, pixel array)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] * a.cell ** 2 < a.min_area:
            continue
        ys, xs = np.nonzero(lab == i)
        px = np.stack([xs, ys], 1).astype(np.float32)
        (_, _), (w, h), _ = cv2.minAreaRect(px)
        fill = len(px) / max(w * h, 1)
        if fill < a.min_fill and max(w, h) * a.cell > 1.5:
            sub = split_lines(px, rng)
            pieces += [s_ for s_ in sub if len(s_) * a.cell ** 2 >= a.min_area]
        else:
            pieces.append(px)

    def rect_of(px):
        (cx, cy), (w, h), ang = cv2.minAreaRect(px)
        ang = np.deg2rad(ang)
        if w < h:
            w, h, ang = h, w, ang + np.pi / 2
        return np.array([cx, cy]), w, h, ang

    # merge parallel, nearby, axially-overlapping pieces (two faces of one gondola,
    # or drift-duplicated copies of one wall unit)
    merged = True
    while merged:
        merged = False
        R = [rect_of(p_) for p_ in pieces]
        for i_ in range(len(pieces)):
            for j_ in range(i_ + 1, len(pieces)):
                (c1, w1, h1, a1), (c2, w2, h2, a2) = R[i_], R[j_]
                dang = abs((a1 - a2 + np.pi / 2) % np.pi - np.pi / 2)
                if dang > np.deg2rad(a.merge_angle):
                    continue
                u = np.array([np.cos(a1), np.sin(a1)]); nv = np.array([-u[1], u[0]])
                perp = abs((c2 - c1) @ nv) * a.cell
                ax1 = (pieces[i_] - c1) @ u; ax2 = (pieces[j_] - c1) @ u
                ov = min(ax1.max(), ax2.max()) - max(ax1.min(), ax2.min())
                if perp < a.merge_dist and ov > a.merge_overlap * min(np.ptp(ax1), np.ptp(ax2)):
                    pieces[i_] = np.concatenate([pieces[i_], pieces[j_]]); del pieces[j_]
                    merged = True; break
            if merged:
                break

    pid = np.full(lab.shape, -1, np.int32)
    for k_, px in enumerate(pieces):
        pid[px[:, 1].astype(int), px[:, 0].astype(int)] = k_
    pt_piece = pid[iy, ix]
    fixtures = []
    for k_, px in enumerate(pieces):
        (cx, cy), (w, h), ang = cv2.minAreaRect(px)
        cx, cy = x0 + (cx + 0.5) * a.cell, y0 + (cy + 0.5) * a.cell
        w, h = max(w, 1) * a.cell, max(h, 1) * a.cell
        ang = np.deg2rad(ang)
        if w < h:  # make "length" the long side
            w, h, ang = h, w, ang + np.pi / 2
        inside = pt_piece == k_
        zs = Q[inside, 2]
        fixtures.append(dict(cx=float(cx), cy=float(cy), length=float(w), depth=float(max(h, 0.3)), yaw=float(ang),
                             z_top=float(np.percentile(zs, 95)) if len(zs) else a.z_hi,
                             n_points=int(inside.sum()), area_cells=int(len(px)),
                             mean_rgb=[float(v) for v in QC[inside].mean(0)] if inside.any() else [0.5] * 3))
    fixtures.sort(key=lambda f: (round(f["cy"], 0), f["cx"]))
    for j, f in enumerate(fixtures):
        f["id"] = f"S{j + 1:02d}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = dict(source=a.ply, params=vars(a), grid_origin=[float(x0), float(y0)], grid_shape=[H, W])
    (out / "fixtures.json").write_text(json.dumps(dict(meta=meta, fixtures=fixtures), indent=2))
    np.save(out / "occupancy.npy", occ)

    fig, axs = plt.subplots(1, 2, figsize=(22, 10))
    for ax, title in zip(axs, ["geometric fixtures (this work)", "SpatialLM boxes (red=object seed0, blue=walls 'all')"]):
        sel = np.random.default_rng(0).choice(len(Q), min(250000, len(Q)), replace=False)
        ax.scatter(Q[sel, 0], Q[sel, 1], c=QC[sel], s=0.2)
        ax.set_aspect("equal"); ax.set_title(title)
    for f in fixtures:
        c = rect_corners(f["cx"], f["cy"], f["length"], f["depth"], f["yaw"])
        axs[0].fill(c[:, 0], c[:, 1], fc=(0, 0.6, 0, 0.25), ec="g", lw=2)
        axs[0].text(f["cx"], f["cy"], f["id"], fontsize=11, weight="bold")
    for path, col in zip(a.spatiallm, ["r", "b"]):
        if not Path(path).exists():
            continue
        txt = Path(path).read_text()
        for b in parse_spatiallm(txt):
            c = rect_corners(b["x"], b["y"], b["sx"], b["sy"], b["angle"])
            axs[1].fill(c[:, 0], c[:, 1], fc="none", ec=col, lw=2)
            axs[1].text(b["x"], b["y"], b["cls"], fontsize=8, color=col)
        for w in re.finditer(r"Wall\(([-\d.e]+),([-\d.e]+),[-\d.e]+,([-\d.e]+),([-\d.e]+),", txt):
            ax_, ay_, bx_, by_ = map(float, w.groups())
            axs[1].plot([ax_, bx_], [ay_, by_], col, lw=1.5)
    plt.tight_layout(); plt.savefig(out / "fixtures_topview.png", dpi=60)
    print(f"{len(fixtures)} fixtures")
    for f in fixtures:
        print(f["id"], f"center=({f['cx']:.2f},{f['cy']:.2f}) L={f['length']:.2f} D={f['depth']:.2f} top={f['z_top']:.2f} n={f['n_points']}")


if __name__ == "__main__":
    main()
