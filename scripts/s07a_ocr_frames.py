#!/usr/bin/env python3
"""Step 7a: PaddleOCR (PP-OCRv5, Korean) on every kept frame of the detail videos.

Output: outputs/s07_ocr/<video>.jsonl, one line per frame:
  {"file": ..., "texts": [{"text", "score", "poly": [[x,y]*4]}]}
Resumable: frames already in the jsonl are skipped.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
from paddleocr import PaddleOCR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_root", default="outputs/s03_frames")
    ap.add_argument("--videos", nargs="+", default=["IMG_1197", "IMG_1198", "IMG_1199_3", "IMG_1199_4"])
    ap.add_argument("--out", default="outputs/s07_ocr")
    ap.add_argument("--limit", type=int, default=None, help="max frames per video (testing)")
    ap.add_argument("--min_score", type=float, default=0.5)
    ap.add_argument("--save_vis_every", type=int, default=25)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "vis").mkdir(parents=True, exist_ok=True)
    ocr = PaddleOCR(lang="korean", use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False, device="cpu")
    for v in args.videos:
        files = sorted((Path(args.frames_root) / v / "images").glob("*.jpg"))[: args.limit]
        jl = out / f"{v}.jsonl"
        done = set()
        if jl.exists():
            done = {json.loads(l)["file"] for l in jl.read_text().splitlines() if l.strip()}
        t0 = time.time()
        with open(jl, "a") as fo:
            for i, f in enumerate(files):
                if f.name in done:
                    continue
                r = ocr.predict(str(f))[0]
                items = [dict(text=t, score=round(float(s), 4), poly=[[int(x), int(y)] for x, y in p])
                         for t, s, p in zip(r["rec_texts"], r["rec_scores"], r["rec_polys"]) if s >= args.min_score]
                fo.write(json.dumps(dict(file=f.name, texts=items), ensure_ascii=False) + "\n")
                fo.flush()
                if i % args.save_vis_every == 0:
                    r.save_to_img(str(out / "vis" / f"{v}_{f.stem}"))
                if i % 20 == 0:
                    print(f"{v} {i}/{len(files)}  {(time.time() - t0) / (i + 1 - len(done) or 1):.1f}s/frame", flush=True)
        print(f"done {v}", flush=True)


if __name__ == "__main__":
    main()
