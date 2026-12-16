#!/usr/bin/env python3
"""Step 3: OpenCV frame extraction with blur / near-duplicate filtering.

- Samples the video at --fps (frames per second of video time).
- Blur filter: variance of Laplacian on a 640px-wide grayscale copy.
  A frame is rejected when its sharpness is below
      max(--blur_abs, --blur_rel * median sharpness of the surrounding window).
  The relative rule adapts to scene texture (a white wall is never as
  "sharp" as a snack shelf).
- Duplicate filter: compare with the last *kept* frame using a 32x32
  grayscale thumbnail (mean abs diff) - frames that barely changed are dropped.
- Writes kept frames (resized so the long side == --long_side), a
  frames.csv log with every sampled frame + reason, and a contact sheet.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def thumb(gray):
    return cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--end", type=float, default=None, help="seconds")
    ap.add_argument("--long_side", type=int, default=1280)
    ap.add_argument("--blur_abs", type=float, default=30.0)
    ap.add_argument("--blur_rel", type=float, default=0.55)
    ap.add_argument("--blur_win", type=int, default=7, help="neighbours (sampled frames) for median")
    ap.add_argument("--dup_thresh", type=float, default=4.0, help="mean abs diff (0-255) on 32x32 thumbs")
    ap.add_argument("--jpg_quality", type=int, default=92)
    args = ap.parse_args()

    out = Path(args.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.jpg"):
        old.unlink()

    cap = cv2.VideoCapture(args.video)
    vfps = cap.get(cv2.CAP_PROP_FPS)
    nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = int(args.start * vfps)
    end_f = nfr if args.end is None else min(nfr, int(args.end * vfps))
    step = max(1, int(round(vfps / args.fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    # pass 1: decode sampled frames, compute sharpness, keep resized copies in RAM
    samples = []
    fidx = start_f
    while fidx < end_f:
        if (fidx - start_f) % step == 0:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            s = args.long_side / max(h, w)
            small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
            g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            g640 = cv2.resize(g, (640, int(640 * g.shape[0] / g.shape[1])))
            samples.append(dict(frame_idx=fidx, t=fidx / vfps, img=small, sharp=sharpness(g640), th=thumb(g)))
        else:
            if not cap.grab():
                break
        fidx += 1
    cap.release()

    sh = np.array([d["sharp"] for d in samples])
    kept, last_th = [], None
    rows = []
    for i, d in enumerate(samples):
        lo, hi = max(0, i - args.blur_win), min(len(samples), i + args.blur_win + 1)
        local_med = float(np.median(sh[lo:hi]))
        thr = max(args.blur_abs, args.blur_rel * local_med)
        reason = "kept"
        diff = None
        if d["sharp"] < thr:
            reason = "blur"
        else:
            if last_th is not None:
                diff = float(np.abs(d["th"] - last_th).mean())
                if diff < args.dup_thresh:
                    reason = "duplicate"
        if reason == "kept":
            name = f"{len(kept):05d}_f{d['frame_idx']:06d}.jpg"
            cv2.imwrite(str(img_dir / name), d["img"], [cv2.IMWRITE_JPEG_QUALITY, args.jpg_quality])
            last_th = d["th"]
            kept.append(name)
        rows.append(dict(frame_idx=d["frame_idx"], time_s=round(d["t"], 3), sharpness=round(d["sharp"], 1),
                         blur_threshold=round(thr, 1), diff_prev_kept=None if diff is None else round(diff, 2),
                         decision=reason, file=name if reason == "kept" else ""))

    with open(out / "frames.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    stats = dict(video=str(args.video), video_fps=vfps, video_frames=nfr, sample_fps=args.fps, step=step,
                 start_s=args.start, end_s=end_f / vfps, sampled=len(samples), kept=len(kept),
                 rejected_blur=sum(r["decision"] == "blur" for r in rows),
                 rejected_duplicate=sum(r["decision"] == "duplicate" for r in rows),
                 sharpness_median=float(np.median(sh)) if len(sh) else None,
                 params=vars(args))
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    # contact sheet: up to 24 kept + up to 8 rejected-for-blur examples
    def tile(path_or_img, label, color):
        im = cv2.imread(str(path_or_img)) if isinstance(path_or_img, Path) else path_or_img
        im = cv2.resize(im, (180, 320))
        cv2.putText(im, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return im
    tiles = [tile(img_dir / k, k[:5], (0, 255, 0)) for k in kept[:: max(1, len(kept) // 24)][:24]]
    blur_s = [d for d, r in zip(samples, rows) if r["decision"] == "blur"][:8]
    tiles += [tile(d["img"], f"BLUR {d['sharp']:.0f}", (0, 0, 255)) for d in blur_s]
    if tiles:
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
        cv2.imwrite(str(out / "contact_sheet.jpg"), sheet)
    print(json.dumps({k: v for k, v in stats.items() if k != "params"}, indent=2))


if __name__ == "__main__":
    main()
