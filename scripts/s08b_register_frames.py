#!/usr/bin/env python3
"""Step 8b: register every detail frame to the overview (SLAM3R) frames.

SIFT voting + homography registered only ~23% of a test subset (close-up vs. overview
scale gap), so the learned pipeline is used:
 1. retrieval : DINOv2 ViT-S/14 global descriptor (GeM over patch tokens) -> top-K overview frames
 2. matching  : DISK keypoints + LightGlue (kornia) between detail frame and each candidate
 3. geometry  : RANSAC homography (shelf faces are near-planar); accept when
                inliers >= --min_inliers and the warped detail outline is convex & plausible
Output: outputs/s08_registration/<video>_reg.json  (per detail frame: accepted overview matches,
        homography maps detail-frame pixels (frames at 1920 px) -> overview pixels (1440 px)).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import kornia.feature as KF
import numpy as np
import torch
import torch.nn.functional as F

dev = torch.device("cuda")


def load_rgb(path, long_side):
    im = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    s = long_side / max(im.shape[:2])
    im = cv2.resize(im, (int(im.shape[1] * s) // 14 * 14, int(im.shape[0] * s) // 14 * 14), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(im).permute(2, 0, 1).float().div(255), s


@torch.no_grad()
def dino_desc(model, t):
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(3, 1, 1)
    x = ((t.to(dev) - mean) / std)[None]
    tok = model.forward_features(x)["x_norm_patchtokens"][0]  # (N, C)
    g = tok.clamp(min=1e-6).pow(3).mean(0).pow(1 / 3)  # GeM
    return F.normalize(g, dim=0)


@torch.no_grad()
def disk_feats(disk, t, n):
    f = disk(t.to(dev)[None], n, pad_if_not_divisible=True)[0]
    return f.keypoints, f.descriptors


def sane(H, w, h, W, Hh):
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(c, H).reshape(-1, 2).astype(np.float32)
    if not cv2.isContourConvex(p):
        return False
    area = cv2.contourArea(p)
    return 0.003 * W * Hh < area < 0.9 * W * Hh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overview_dir", default="outputs/s08_registration/overview_hr")
    ap.add_argument("--frames_root", default="outputs/s03_frames")
    ap.add_argument("--videos", nargs="+", default=["IMG_1197", "IMG_1198", "IMG_1199_3", "IMG_1199_4"])
    ap.add_argument("--out", default="outputs/s08_registration")
    ap.add_argument("--match_long", type=int, default=1024, help="long side for DISK on both images")
    ap.add_argument("--n_kp", type=int, default=2048)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--min_inliers", type=int, default=25)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(dev).eval()
    disk = KF.DISK.from_pretrained("depth").to(dev).eval()
    lg = KF.LightGlueMatcher("disk").to(dev).eval()

    ofiles = sorted(Path(a.overview_dir).glob("*.jpg"))
    oshape = cv2.imread(str(ofiles[0])).shape[:2]
    odesc, ofeat = [], []
    for f in ofiles:
        t, s = load_rgb(f, a.match_long)
        odesc.append(dino_desc(dino, load_rgb(f, 518)[0]))
        kp, de = disk_feats(disk, t, a.n_kp)
        ofeat.append((kp, de.half(), t.shape[1:], s))  # keypoints in DISK-image coords, scale to overview_hr
    odesc = torch.stack(odesc)
    print("overview features ready", len(ofiles), flush=True)

    def lg_match(kp0, de0, hw0, kp1, de1, hw1):
        with torch.no_grad():
            l0 = KF.laf_from_center_scale_ori(kp0[None], torch.ones(1, len(kp0), 1, 1, device=dev))
            l1 = KF.laf_from_center_scale_ori(kp1[None], torch.ones(1, len(kp1), 1, 1, device=dev))
            _, idx = lg(de0.float(), de1.float(), l0, l1, hw1=hw0, hw2=hw1)
        return idx

    def try_overview(df, c, full_wh):
        kp, de, hw, s = df
        okp, ode, ohw, os_ = ofeat[c]
        idx = lg_match(kp, de, hw, okp, ode, ohw)
        if len(idx) < a.min_inliers:
            return None
        src = (kp[idx[:, 0]] / s).cpu().numpy()  # -> detail frame pixels (1920 px)
        dst = (okp[idx[:, 1]] / os_).cpu().numpy()  # -> overview_hr pixels
        H, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 10.0, maxIters=5000, confidence=0.999)
        if H is None or int(inl.sum()) < a.min_inliers or not sane(H, full_wh[0], full_wh[1], oshape[1], oshape[0]):
            return None
        return dict(overview_idx=int(c), overview_file=ofiles[c].name, n_lg=int(len(idx)), inliers=int(inl.sum()), H=H.tolist())

    for v in a.videos:
        files = sorted((Path(a.frames_root) / v / "images").glob("*.jpg"))[:: a.stride][: a.limit]
        t0 = time.time()
        feats, res = [], []
        for f in files:
            full_h, full_w = cv2.imread(str(f)).shape[:2]
            t, s = load_rgb(f, a.match_long)
            q = dino_desc(dino, load_rgb(f, 518)[0])
            kp, de = disk_feats(disk, t, a.n_kp)
            feats.append((kp, de.half(), t.shape[1:], s))
            sims = (odesc @ q).cpu().numpy()
            res.append(dict(file=f.name, wh=(full_w, full_h), cands=[int(c) for c in np.argsort(-sims)[: a.topk]],
                            matches=[], source=None))
        # pass 1: retrieval candidates
        for k, e in enumerate(res):
            for c in e["cands"]:
                m = try_overview(feats[k], c, e["wh"])
                if m:
                    e["matches"].append(m)
            if e["matches"]:
                e["source"] = "retrieval"
            if k % 25 == 0:
                print(f"{v} pass1 {k}/{len(res)} {(time.time() - t0) / (k + 1):.2f}s/frame", flush=True)
        n1 = sum(bool(e["matches"]) for e in res)
        # pass 2: temporal neighbours' overview frames (+-6) as candidates, repeated until no change
        changed = True
        while changed:
            changed = False
            for k, e in enumerate(res):
                if e["matches"]:
                    continue
                cset = set()
                for j in range(max(0, k - 3), min(len(res), k + 4)):
                    if res[j]["matches"] and res[j]["source"] != "chain":
                        oi = res[j]["matches"][0]["overview_idx"]
                        cset.update(range(max(0, oi - 6), min(len(ofiles), oi + 7)))
                for c in sorted(cset - set(e["cands"])):
                    m = try_overview(feats[k], c, e["wh"])
                    if m:
                        e["matches"].append(m)
                if e["matches"]:
                    e["source"] = "temporal"; changed = True
        n2 = sum(bool(e["matches"]) for e in res)
        # pass 3: chain through a registered neighbouring detail frame (<= 2 frames away)
        for k, e in enumerate(res):
            if e["matches"]:
                continue
            for dk in (1, -1, 2, -2):
                j = k + dk
                if not (0 <= j < len(res)) or not res[j]["matches"] or res[j]["source"] == "chain":
                    continue
                kp0, de0, hw0, s0 = feats[k]; kp1, de1, hw1, s1 = feats[j]
                idx = lg_match(kp0, de0, hw0, kp1, de1, hw1)
                if len(idx) < 40:
                    continue
                Hkj, inl = cv2.findHomography((kp0[idx[:, 0]] / s0).cpu().numpy(), (kp1[idx[:, 1]] / s1).cpu().numpy(),
                                              cv2.USAC_MAGSAC, 10.0)
                if Hkj is None or inl.sum() < 40:
                    continue
                best = res[j]["matches"][0]
                H = np.array(best["H"]) @ Hkj
                if sane(H, e["wh"][0], e["wh"][1], oshape[1], oshape[0]):
                    e["matches"] = [dict(overview_idx=best["overview_idx"], overview_file=best["overview_file"],
                                         inliers=min(best["inliers"], int(inl.sum())), chained_from=res[j]["file"], H=H.tolist())]
                    e["source"] = "chain"
                    break
        n3 = sum(bool(e["matches"]) for e in res)
        for e in res:
            e["matches"].sort(key=lambda m_: -m_["inliers"])
            e["matches"] = e["matches"][:5]
        print(f"{v}: registered retrieval={n1} +temporal={n2 - n1} +chain={n3 - n2} -> {n3}/{len(res)} "
              f"({time.time() - t0:.0f}s)", flush=True)
        (out / f"{v}_reg.json").write_text(json.dumps(dict(overview_shape=oshape, frames=res,
                                                         summary=dict(retrieval=n1, temporal=n2 - n1, chain=n3 - n2, total=len(res)))))


if __name__ == "__main__":
    main()
