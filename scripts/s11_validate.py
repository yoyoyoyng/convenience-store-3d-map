#!/usr/bin/env python3
"""Validation of the product-location mapping (no hand-labelled ground truth exists, so four
independent checks are reported):

 V1 registration     : share of detail frames registered to the SLAM3R map, by method.
 V2 multi-view 3-D   : for products seen in >= 3 registered frames, spread (median distance of the
                       observations to their median 3-D position, in metres of the aligned frame).
                       Small spread = the homography+pointmap lookup is repeatable.
 V3 OCR-keyword check: products whose OCR name contains an unambiguous category keyword
                       (e.g. 라면/컵밥 -> ramen, 우유/라떼 -> chilled) - this text signal is NOT used
                       to place products (placement uses CLIP on the image + SLAM geometry), so the
                       agreement rate estimates the fixture-assignment precision.
 V4 anchor LOO       : leave-one-out over the user-labelled zones (from mapping_report.json).
Also writes a contact sheet of random products with their assigned fixture for visual checking.
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

KW = {
    "ramen": r"라면|컵밥|덮밥|국밥|죽$|짬뽕|우동|국수|쌀국수|육개장|새우탕|짜파|비빔면|NOODLE|햇반|떡국",
    "drinks": r"콜라|사이다|COLA|FANTA|SPRITE|환타|주스|JUICE|아이스티|생수|WATER|보리차|옥수수수염|에너지|토레타|게토레이|포카리|비타500",
    "chilled_food": r"우유|라떼|LATTE|BARISTA|요거트|요구르트|YOGURT|커피|COFFEE|김밥|샌드위치|도시락|치즈|MILK",
    "bag_snacks": r"칩$|CHIP|깡$|스낵|SNACK|팝콘|POPCORN|프링글|PRINGLES|꼬깔콘|포카칩",
    "household": r"마스크|MASK|물티슈|티슈|칫솔|치약|가그린|LISTERINE|생리대|면도|양말|SOCKS|건전지|DURACELL|휴지|샴푸|밴드|NEXCARE",
    "sweets": r"초코|CHOCO|젤리|JELLY|GUMMY|구미|쿠키|COOKIE|캔디|CANDY|사탕|HARIBO|하리보|KITKAT|킷캣|마이쮸|껌$",
}

store = json.load(open("outputs/s10_store/store.json"))
P = store["products"]
fixtures = {f["id"]: f for f in store["fixtures"]}
zone_of_fixture = {}
ZONE_KO = {"ramen": "라면", "drinks": "음료수", "bag_snacks": "봉지과자", "household": "생활용품",
           "chilled_food": "냉장식품(우유·커피·도시락)", "sweets": "과자·초콜릿·젤리", "counter": "계산대 주변"}
rep = {}

# V1
reg = {}
for v in ["IMG_1197", "IMG_1198", "IMG_1199_3", "IMG_1199_4"]:
    r = json.load(open(f"outputs/s08_registration/{v}_reg.json"))
    reg[v] = r["summary"]
    reg[v]["registered"] = sum(bool(f["matches"]) for f in r["frames"])
    reg[v]["rate"] = round(reg[v]["registered"] / reg[v]["total"], 3)
rep["V1_registration"] = reg

# V2 multi-view consistency (needs per-observation 3-D: recompute from products3d + linked)
obs3d = defaultdict(list)
for v in reg:
    linked = json.load(open(f"outputs/s07_ocr/linked_{v}.json"))
    p3 = json.load(open(f"outputs/s08_registration/products3d_{v}.json"))
    for f, items in linked.items():
        pts = p3.get(f, [])
        for k, it in enumerate(items):
            if it["name"] and k < len(pts) and pts[k]["xyz"]:
                obs3d[(v, f, tuple(it["box"]))] = pts[k]["xyz"]
spreads = []
for p in P:
    xs = []
    for fr in p["frames"]:
        v, f = fr.split("/")
        xs += [xyz for (vv, ff, _), xyz in obs3d.items() if vv == v and ff == f]
    if len(xs) >= 3 and p["xyz_slam_aligned"]:
        X = np.array(xs)
        # only observations that belong to this instance: within 0.6 m of its median position
        d = np.linalg.norm(X - np.array(p["xyz_slam_aligned"]), axis=1)
        d = d[d < 0.6]
        if len(d) >= 3:
            spreads.append(float(np.median(d)))
rep["V2_multiview_spread_m"] = dict(products=len(spreads), median=round(float(np.median(spreads)), 3) if spreads else None,
                                    p90=round(float(np.percentile(spreads, 90)), 3) if spreads else None,
                                    note="aligned-frame metres (scale from assumed 2.6 m ceiling)")

# V3 keyword agreement
conf = defaultdict(Counter)
checked = []
for p in P:
    nm = " ".join([p["name"]] + p["name_variants"]).upper()
    hits = [z for z, rx in KW.items() if re.search(rx, nm)]
    if len(hits) != 1:
        continue
    kz = hits[0]
    pz = [z for z, ko in ZONE_KO.items() if ko == p["zone"]][0]
    conf[kz][pz] += 1
    checked.append((p, kz, pz))
tot = sum(sum(c.values()) for c in conf.values())
ok = sum(conf[z][z] for z in conf)
rep["V3_keyword_agreement"] = dict(products_with_keyword=tot, agree=ok, precision=round(ok / tot, 3) if tot else None,
                                   confusion={ZONE_KO[k]: {ZONE_KO[z]: n for z, n in c.items()} for k, c in conf.items()})
# V4
mr = store["mapping_report"]
rep["V4_anchor_leave_one_out"] = dict(accuracy=mr.get("loo_accuracy"), detail=mr.get("leave_one_out"),
                                      anchor_fit_mean_error_px=mr.get("anchor_fit_mean_error_px"))
rep["counts"] = dict(products=len(P), with_3d=sum(p["xyz_slam_aligned"] is not None for p in P),
                     with_level=sum(p["shelf_level"] is not None for p in P),
                     per_fixture=dict(Counter(p["fixture_name"] for p in P)),
                     unnamed_boxes_by_zone=store["meta"]["unnamed_boxes_by_zone"])
out = Path("outputs/s11_validation"); out.mkdir(parents=True, exist_ok=True)
(out / "validation_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
print(json.dumps(rep, ensure_ascii=False, indent=1))

# contact sheet: 30 random products with assigned fixture
font_p = Path.home() / ".paddlex/fonts/korean.ttf"
font = ImageFont.truetype(str(font_p), 16) if font_p.exists() else ImageFont.load_default()
random.seed(0)
sample = random.sample(P, min(30, len(P)))
W, H = 200, 250
sheet = Image.new("RGB", (W * 6, H * 5), "white")
d = ImageDraw.Draw(sheet)
for i, p in enumerate(sample):
    im = Image.open("web/" + p["image"]).convert("RGB"); im.thumbnail((W - 10, H - 70))
    x, y = (i % 6) * W, (i // 6) * H
    sheet.paste(im, (x + 5, y + 5))
    d.text((x + 5, y + H - 62), p["name"][:14], font=font, fill="black")
    d.text((x + 5, y + H - 42), f"{p['fixture_name'][:12]}", font=font, fill="green")
    d.text((x + 5, y + H - 22), f"{p['shelf_level'] or '-'}단  obs={p['n_observations']}", font=font, fill="gray")
sheet.save(out / "random_products_sheet.jpg", quality=85)
