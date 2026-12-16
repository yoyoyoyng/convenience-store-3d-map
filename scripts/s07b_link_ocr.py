#!/usr/bin/env python3
"""Step 7b: link PaddleOCR text lines to YOLO product boxes and derive a product name per box.

Rules (no invented names - a box without a reliable text stays name=None):
  * a text line belongs to a box if >= 60 % of its polygon's bounding rect lies inside the box
  * discard promo / price / noise strings (2+1, 1+1, prices, %, very short tokens, stop words)
  * keep lines with score >= --min_score that contain >= 2 Hangul or >= 4 Latin letters
  * name = the kept line with the largest glyph height (brand/product names are printed largest);
    if a second kept line of similar height (>= 0.6x) sits directly next to it, append it
Outputs: outputs/s07_ocr/linked_<video>.json  {file: [{box, conf, name, name_score, texts:[...]}]}
         outputs/s07_ocr/vis_linked/*.jpg  (boxes + names drawn, for checking)
"""
import argparse
import json
import re
from pathlib import Path
import os
RUN = os.environ.get("STORE_RUN", "all")  # SfM / 3DGS run name (all = first 5 videos, all2 = + re-shoot videos)
DETAIL_VIDEOS = os.environ.get("STORE_VIDEOS", "IMG_1197 IMG_1198 IMG_1199_3 IMG_1199_4").split()

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

STOP = {"할인", "행사", "증정", "신상품", "신제품", "NEW", "HACCP", "원", "가격", "용량", "중량", "덤", "세트",
        "인기", "추천", "SALE", "BEST", "EVENT", "무료", "적립", "카드", "멤버십", "포인트", "1+1", "2+1",
        "세븐일레븐", "7-ELEVEN", "ELEVEN", "7ELEVEN", "편의점", "냉장", "냉동", "보관", "구매", "가격인하",
        "개당", "개입", "단가", "판매가", "행사가", "정상가", "특가", "초특가", "한정", "증정품", "Down", "DOWN",
        "7-SELECT", "T-SELECT", "SELECT", "7-SLECT", "ZERO", "WHITE", "COLD", "DAILY", "ORIGINAL", "MILK",
        "SUGAR", "FREE", "MINI", "SOFT", "MILD", "HOT", "ICE", "FRESH", "PREMIUM", "CLASSIC", "SMOOTH", "SWEET",
        "고단백", "저지방", "무가당", "오리지널", "제로", "대용량", "소화가", "잘되는", "소화", "그린", "레드", "블루",
        "화이트", "블랙", "미니", "프리미엄", "오리지날", "신선한", "맛있는", "국내산", "우리", "제조", "섭취", "주의", "유통기한", "원산지", "kcal", "Kcal", "KCAL", "ml", "ML", "g"}
PROMO = re.compile(r"^\s*[\d\s,.+\-#=₩W원%xX*/:~()]*\s*$|\d\s*\+\s*\d|₩|\d{1,3}(,\d{3})+|%|\d+\s*(원|g|ml|mL|ML|kg|L|개|입|kcal)\b")
HANGUL = re.compile(r"[가-힣]")
LATIN = re.compile(r"[A-Za-z]")


def clean(t):
    t = re.sub(r"\s+", " ", t).strip(" .,:;-_~*'\"|")
    return t


def valid_name(t):
    if len(t) < 2 or t.upper() in {s.upper() for s in STOP}:
        return False
    if PROMO.search(t):
        return False
    nh, nl = len(HANGUL.findall(t)), len(LATIN.findall(t))
    if nh >= 2:
        return True
    return nh == 0 and nl >= 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr_dir", default="outputs/s07_ocr")
    ap.add_argument("--det_dir", default="outputs/s06_detections")
    ap.add_argument("--frames_root", default="outputs/s03_frames")
    ap.add_argument("--videos", nargs="+", default=DETAIL_VIDEOS)
    ap.add_argument("--min_score", type=float, default=0.85)
    ap.add_argument("--inside", type=float, default=0.6)
    ap.add_argument("--vis_every", type=int, default=30)
    a = ap.parse_args()
    font = ImageFont.truetype(str(Path.home() / ".paddlex/fonts/korean.ttf"), 26) \
        if (Path.home() / ".paddlex/fonts/korean.ttf").exists() else ImageFont.load_default()
    vis_dir = Path(a.ocr_dir) / "vis_linked"; vis_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for v in a.videos:
        jl = Path(a.ocr_dir) / f"{v}.jsonl"
        if not jl.exists():
            continue
        ocr = {}
        for line in jl.read_text().splitlines():
            if line.strip():
                d = json.loads(line); ocr[d["file"]] = d["texts"]
        dets = json.loads((Path(a.det_dir) / f"{v}.json").read_text())
        out, nb, nn = {}, 0, 0
        for k, (fname, texts) in enumerate(sorted(ocr.items())):
            boxes = dets.get(fname, [])
            items = []
            tl = []
            for t in texts:
                p = np.array(t["poly"], float)
                x1, y1 = p.min(0); x2, y2 = p.max(0)
                tl.append(dict(text=clean(t["text"]), score=t["score"], rect=[x1, y1, x2, y2], h=float(y2 - y1)))
            for b in boxes:
                bx1, by1, bx2, by2, bc = b
                mine = []
                for t in tl:
                    x1, y1, x2, y2 = t["rect"]
                    iw = max(0, min(x2, bx2) - max(x1, bx1)); ih = max(0, min(y2, by2) - max(y1, by1))
                    if iw * ih >= a.inside * max((x2 - x1) * (y2 - y1), 1):
                        mine.append(t)
                cand = [t for t in mine if t["score"] >= a.min_score and valid_name(t["text"])]
                name, nscore = None, None
                if cand:
                    cand.sort(key=lambda t: -t["h"])
                    top = cand[0]; name, nscore = top["text"], top["score"]
                    for t2 in cand[1:]:  # same-size neighbour on the same line or directly below/above -> append
                        same_line = abs(t2["rect"][1] - top["rect"][1]) < 0.5 * top["h"]
                        hov = min(t2["rect"][2], top["rect"][2]) - max(t2["rect"][0], top["rect"][0])
                        vgap = max(t2["rect"][1] - top["rect"][3], top["rect"][1] - t2["rect"][3])
                        stacked = hov > 0.3 * min(t2["rect"][2] - t2["rect"][0], top["rect"][2] - top["rect"][0]) \
                            and vgap < 0.8 * top["h"]
                        if t2["h"] >= 0.6 * top["h"] and (same_line or stacked) \
                                and t2["text"] not in name and len(name) + len(t2["text"]) <= 20:
                            first_is_top = t2["rect"][1] > top["rect"][1] - 0.3 * top["h"] if stacked and not same_line \
                                else t2["rect"][0] > top["rect"][0]
                            name = f"{name} {t2['text']}" if first_is_top else f"{t2['text']} {name}"
                            nscore = min(nscore, t2["score"])
                            break
                items.append(dict(box=b[:4], conf=bc, name=name, name_score=nscore,
                                  texts=[(t["text"], round(t["score"], 3)) for t in mine]))
                nb += 1; nn += name is not None
            out[fname] = items
            if k % a.vis_every == 0:
                im = Image.open(Path(a.frames_root) / v / "images" / fname).convert("RGB")
                dr = ImageDraw.Draw(im)
                for t in tl:
                    dr.rectangle(t["rect"], outline=(0, 120, 255), width=2)
                for it in items:
                    col = (0, 220, 0) if it["name"] else (255, 60, 60)
                    dr.rectangle(it["box"], outline=col, width=4)
                    if it["name"]:
                        x, y = it["box"][0], max(0, it["box"][1] - 30)
                        dr.rectangle([x, y, x + 28 * len(it["name"]), y + 30], fill=(0, 0, 0))
                        dr.text((x + 2, y + 1), it["name"], font=font, fill=(255, 255, 0))
                im.resize((im.width // 2, im.height // 2)).save(vis_dir / f"{v}_{Path(fname).stem}.jpg", quality=85)
        (Path(a.ocr_dir) / f"linked_{v}.json").write_text(json.dumps(out, ensure_ascii=False))
        summary[v] = dict(frames=len(out), boxes=nb, named_boxes=nn, named_ratio=round(nn / max(nb, 1), 3))
        print(v, summary[v], flush=True)
    (Path(a.ocr_dir) / "linked_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
