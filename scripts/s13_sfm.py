#!/usr/bin/env python3
"""Step 13 (photoreal track): joint, globally consistent camera poses for ALL store videos.

Why: SLAM3R drifted and each detail video was registered separately -> inaccurate product map.
A joint SfM over the overview + all detail videos closes loops (the detail videos revisit the
same shelves) and gives one consistent frame for 3DGS and for product positions.

 images  : overview frames (outputs/s08_registration/overview_hr, 1440 px) + detail frames
           (outputs/s03_frames/<video>/images, 1920 px); one camera per video (CameraMode.PER_FOLDER)
 features: DISK (kornia) at --feat_long px, keypoints written in full-image pixels
 pairs   : temporal neighbours within a video (+-k) + DINOv2 retrieval top-N over all images
 matching: LightGlue (GPU), written raw; COLMAP geometric verification; pycolmap.global_mapping
Output: outputs/s13_sfm/<run>/{database.db, pairs.txt, sparse/<k>/, images/ (symlinks), log}
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import cv2
import kornia.feature as KF
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F

dev = torch.device("cuda")
ROOT = Path(__file__).resolve().parents[1]
SRC = {"IMG_1195": ROOT / "outputs/s08_registration/overview_hr"}
for v in ["IMG_1197", "IMG_1198", "IMG_1199_3", "IMG_1199_4"]:
    SRC[v] = ROOT / f"outputs/s03_frames/{v}/images"


def load(path, long_side, mult=1):
    im = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    s = long_side / max(im.shape[:2])
    w, h = int(im.shape[1] * s) // mult * mult, int(im.shape[0] * s) // mult * mult
    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(im).permute(2, 0, 1).float().div(255), (im.shape[1] / w if False else s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=list(SRC))
    ap.add_argument("--run", default="all")
    ap.add_argument("--feat_long", type=int, default=1280)
    ap.add_argument("--n_kp", type=int, default=3000)
    ap.add_argument("--seq", type=int, default=6, help="temporal neighbours per side")
    ap.add_argument("--retrieval", type=int, default=15)
    ap.add_argument("--limit", type=int, default=None, help="max frames per video (testing)")
    ap.add_argument("--focal_ratio", type=float, default=0.875)
    ap.add_argument("--mapper", choices=["global", "incremental"], default="global")
    a = ap.parse_args()

    out = ROOT / "outputs/s13_sfm" / a.run
    img_root = out / "images"
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for v in a.videos:
        SRC.setdefault(v, ROOT / f"outputs/s03_frames/{v}/images")  # extra (re-shoot) videos
        (img_root / v).mkdir(parents=True, exist_ok=True)
        for f in sorted(SRC[v].glob("*.jpg"))[: a.limit]:
            link = img_root / v / f.name
            if not link.exists():
                link.symlink_to(f.resolve())
            names.append(f"{v}/{f.name}")
    print("images", len(names), flush=True)
    db_path = out / "database.db"
    if db_path.exists():
        db_path.unlink()
    pycolmap.Database.open(db_path).close()  # create an empty database
    opts = pycolmap.ImageReaderOptions()
    opts.camera_model = "OPENCV"
    pycolmap.import_images(db_path, img_root, pycolmap.CameraMode.PER_FOLDER, image_names=names, options=opts)
    db = pycolmap.Database.open(db_path)
    # focal prior: a 240-frame test run (overview + IMG_1198) estimated f = 0.87-0.88 x long side for both
    # iPhone video cameras; giving it as a prior is what COLMAP's global mapper asks for.
    for cam in db.read_all_cameras():
        f = a.focal_ratio * max(cam.width, cam.height)
        cam.params = [f, f, cam.width / 2, cam.height / 2, 0, 0, 0, 0]
        cam.has_prior_focal_length = True
        db.update_camera(cam)
    name2id = {im.name: im.image_id for im in db.read_all_images()}

    # features + global descriptors
    t0 = time.time()
    disk = KF.DISK.from_pretrained("depth").to(dev).eval()
    lg = KF.LightGlueMatcher("disk").to(dev).eval()
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(3, 1, 1)
    feats, gdesc = {}, []
    with torch.no_grad():
        for i, n in enumerate(names):
            t, s = load(img_root / n, a.feat_long)
            f = disk(t.to(dev)[None], a.n_kp, pad_if_not_divisible=True)[0]
            kp_full = (f.keypoints / s).cpu().numpy().astype(np.float32)
            db.write_keypoints(name2id[n], kp_full)
            feats[n] = (f.keypoints.half().cpu(), f.descriptors.half().cpu(), t.shape[1:])
            tg, _ = load(img_root / n, 448, 14)
            tok = dino.forward_features(((tg.to(dev) - mean) / std)[None])["x_norm_patchtokens"][0]
            gdesc.append(F.normalize(tok.clamp(min=1e-6).pow(3).mean(0).pow(1 / 3), dim=0))
            if i % 200 == 0:
                print(f"features {i}/{len(names)} {time.time() - t0:.0f}s", flush=True)
    G = torch.stack(gdesc)

    # pairs
    pairs = set()
    vid = [n.split("/")[0] for n in names]
    for i in range(len(names)):
        for d in range(1, a.seq + 1):
            if i + d < len(names) and vid[i + d] == vid[i]:
                pairs.add((i, i + d))
    sim = (G @ G.T).cpu().numpy()
    np.fill_diagonal(sim, -1)
    for i in range(len(names)):
        for j in np.argsort(-sim[i])[: a.retrieval]:
            if vid[i] == vid[j] and abs(i - j) <= a.seq:
                continue
            pairs.add((min(i, j), max(i, j)))
    pairs = sorted(pairs)
    print("pairs", len(pairs), flush=True)
    with open(out / "pairs.txt", "w") as fo:
        for i, j in pairs:
            fo.write(f"{names[i]} {names[j]}\n")

    # matching
    t0 = time.time()
    with torch.no_grad():
        for k, (i, j) in enumerate(pairs):
            k0, d0, hw0 = feats[names[i]]; k1, d1, hw1 = feats[names[j]]
            k0, d0, k1, d1 = k0.to(dev).float(), d0.to(dev).float(), k1.to(dev).float(), d1.to(dev).float()
            l0 = KF.laf_from_center_scale_ori(k0[None], torch.ones(1, len(k0), 1, 1, device=dev))
            l1 = KF.laf_from_center_scale_ori(k1[None], torch.ones(1, len(k1), 1, 1, device=dev))
            _, idx = lg(d0, d1, l0, l1, hw1=hw0, hw2=hw1)
            if len(idx) >= 15:
                db.write_matches(name2id[names[i]], name2id[names[j]], idx.cpu().numpy().astype(np.uint32))
            if k % 2000 == 0:
                print(f"match {k}/{len(pairs)} {time.time() - t0:.0f}s", flush=True)
    db.close()

    print("geometric verification", flush=True)
    pycolmap.verify_matches(db_path, out / "pairs.txt")
    sparse = out / "sparse"
    sparse.mkdir(exist_ok=True)
    t0 = time.time()
    if a.mapper == "global":
        recs = pycolmap.global_mapping(db_path, img_root, sparse)
    else:
        recs = pycolmap.incremental_mapping(db_path, img_root, sparse)
    summ = {}
    for k, r in recs.items():
        regs = [im.name for im in r.images.values() if im.has_pose]
        per = {v: sum(n.startswith(v + "/") for n in regs) for v in a.videos}
        summ[int(k)] = dict(registered=len(regs), points3D=r.num_points3D(), per_video=per,
                            mean_reproj_error=r.compute_mean_reprojection_error())
    summ = dict(images=len(names), pairs=len(pairs), mapper=a.mapper, mapping_s=round(time.time() - t0),
                models=summ)
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
