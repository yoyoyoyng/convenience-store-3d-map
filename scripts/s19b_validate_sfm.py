#!/usr/bin/env python3
"""Validation of the photoreal (SfM + 3DGS) track. No hand-labelled ground truth exists; checks:

 V1 registration      : detail frames registered in the joint SfM (minus flagged outlier frames)
 V2 multi-view 3-D    : products with >= 3 observations having own 3-D: median distance of the observations to the
                        product position (metres, world frame).  Same metric as s11 V2 (SLAM3R track).
 V3 keyword agreement : OCR name keyword category (s11 KW table, not used for placement)
                          a) vs. the product's frame CLIP zone             (= s11 V3, comparable)
                          b) vs. the categories of the physical shelf it was assigned to (geometry + shelf label)
 V4 layout vs layout  : relative order of category centroids that the store layout states and that were NOT used
                        to fix the orientation (only 'ramen' was used for the yaw):
                          snacks gondola above (smaller z than) household gondola; drinks wall above both gondolas;
                          drinks to the right of (larger x than) ramen.
 V5 rendering         : 3DGS held-out PSNR / SSIM (s14 metrics)
Output: outputs/s19_store/validation.json
"""
import json, re
from collections import Counter, defaultdict
from pathlib import Path
import os
RUN = os.environ.get("STORE_RUN", "all")  # SfM / 3DGS run name (all = first 5 videos, all2 = + re-shoot videos)
DETAIL_VIDEOS = os.environ.get("STORE_VIDEOS", "IMG_1197 IMG_1198 IMG_1199_3 IMG_1199_4").split()

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KW = {
    "ramen": r"라면|컵밥|덮밥|국밥|죽$|짬뽕|우동|국수|쌀국수|육개장|새우탕|짜파|비빔면|NOODLE|햇반|떡국",
    "drinks": r"콜라|사이다|COLA|FANTA|SPRITE|환타|주스|JUICE|아이스티|생수|WATER|보리차|옥수수수염|에너지|토레타|게토레이|포카리|비타500",
    "chilled_food": r"우유|라떼|LATTE|BARISTA|요거트|요구르트|YOGURT|커피|COFFEE|김밥|샌드위치|도시락|치즈|MILK",
    "bag_snacks": r"칩$|CHIP|깡$|스낵|SNACK|팝콘|POPCORN|프링글|PRINGLES|꼬깔콘|포카칩",
    "household": r"마스크|MASK|물티슈|티슈|칫솔|치약|가그린|LISTERINE|생리대|면도|양말|SOCKS|건전지|DURACELL|휴지|샴푸|밴드|NEXCARE",
    "sweets": r"초코|CHOCO|젤리|JELLY|GUMMY|구미|쿠키|COOKIE|캔디|CANDY|사탕|HARIBO|하리보|KITKAT|킷캣|마이쮸|껌$",
}
ZONE_KO = {"ramen": "라면", "drinks": "음료수", "bag_snacks": "봉지과자", "household": "생활용품",
           "chilled_food": "냉장식품(우유·커피·도시락)", "sweets": "과자·초콜릿·젤리", "counter": "계산대 주변"}
KO2Z = {v: k for k, v in ZONE_KO.items()}
store = json.load(open(ROOT / "outputs/s19_store/store.json"))
P = store["products"]; FX = {f["id"]: f for f in store["fixtures"]}
W = json.load(open(ROOT / f"outputs/s16_world/{RUN}/world.json"))
rep = {}

# V1
summ = json.load(open(ROOT / f"outputs/s13_sfm/{RUN}/summary.json"))["models"]["0"]["per_video"]
tot = {v: len(list((ROOT / f"outputs/s03_frames/{v}/images").glob("*.jpg"))) for v in summ if v != "IMG_1195"}
tot["IMG_1195"] = len(list((ROOT / "outputs/s08_registration/overview_hr").glob("*.jpg")))
outl = Counter(n.split("/")[0] for n in W["outlier_images"])
rep["V1_sfm_registration"] = {v: dict(total=tot[v], registered=summ[v], outlier_flagged=outl.get(v, 0),
                                      usable_rate=round((summ[v] - outl.get(v, 0)) / tot[v], 3)) for v in summ}

# V2
obs = {}
for v in DETAIL_VIDEOS:
    linked = json.load(open(ROOT / f"outputs/s07_ocr/linked_{v}.json"))
    p3 = json.load(open(ROOT / f"outputs/s17_products/products3d_{v}.json"))
    for f, items in linked.items():
        for k, it in enumerate(items):
            if it["name"] and k < len(p3.get(f, [])) and p3[f][k]["xyz"]:
                obs.setdefault(f"{v}/{f}", []).append(p3[f][k]["xyz"])
spreads = []
for p in P:
    if not p["xyz"] or p["position_approx"]:
        continue
    X = np.array([x for fr in p["frames"] for x in obs.get(fr, [])])
    if len(X) < 3:
        continue
    d = np.linalg.norm(X - np.array(p["xyz"]), axis=1); d = d[d < 0.6]
    if len(d) >= 3:
        spreads.append(float(np.median(d)))
rep["V2_multiview_spread_m"] = dict(products=len(spreads), median=round(float(np.median(spreads)), 3),
                                    p90=round(float(np.percentile(spreads, 90)), 3),
                                    note="world metres (scale from 1.4 m camera-height assumption); s11 V2 (SLAM3R) was 0.256 / 0.384")

# V3
ca, cb = defaultdict(Counter), defaultdict(Counter)
for p in P:
    nm = " ".join([p["name"]] + p["name_variants"]).upper()
    hits = [z for z, rx in KW.items() if re.search(rx, nm)]
    if len(hits) != 1:
        continue
    kz = hits[0]
    ca[kz][KO2Z[p["frame_zone"]]] += 1
    f = FX.get(p["fixture_id"])
    cats = [KO2Z[c] for c in (f["categories"] if f else [])]
    cb[kz]["agree" if kz in cats else ("unassigned" if not f else "other")] += 1
na = sum(sum(c.values()) for c in ca.values()); oka = sum(ca[z][z] for z in ca)
nb = sum(sum(c.values()) for c in cb.values()); okb = sum(c["agree"] for c in cb.values())
rep["V3_keyword_agreement"] = dict(
    a_frame_clip_zone=dict(n=na, agree=oka, precision=round(oka / na, 3)),
    b_assigned_shelf_category=dict(n=nb, agree=okb, precision=round(okb / nb, 3),
                                   per_keyword={ZONE_KO[k]: dict(c) for k, c in cb.items()}),
    note="s11 V3 (SLAM3R track, = a) was 124/175 = 0.71")

# V4
cent = {}
for z in ["ramen", "drinks", "bag_snacks", "household"]:
    X = np.array([p["xyz"] for p in P if p["xyz"] and KO2Z[p["frame_zone"]] == z])
    cent[z] = np.median(X, 0) if len(X) else None
chk = {
    "snacks_above_household (z_snack < z_household)": bool(cent["bag_snacks"][2] < cent["household"][2]),
    "drinks_above_snacks (z_drink < z_snack)": bool(cent["drinks"][2] < cent["bag_snacks"][2]),
    "drinks_above_household": bool(cent["drinks"][2] < cent["household"][2]),
    "drinks_right_of_ramen (x_drink > x_ramen)": bool(cent["drinks"][0] > cent["ramen"][0]),
}
rep["V4_layout_vs_layout"] = dict(checks=chk, passed=f"{sum(chk.values())}/{len(chk)}",
                                  centroids_xz={z: [round(float(c[0]), 2), round(float(c[2]), 2)] for z, c in cent.items()},
                                  note="only 'ramen' (top-left) was used to pick the yaw; these relations are independent")
# V5
m = json.load(open(ROOT / f"outputs/s14_3dgs/{RUN}/metrics.json"))
rep["V5_3dgs_heldout"] = {k: m[k] for k in ("test", "test_psnr", "test_ssim", "test_psnr_per_video", "gaussians")}
rep["counts"] = dict(products=len(P), with_3d=sum(p["xyz"] is not None for p in P),
                     own_3d=sum(p["xyz"] is not None and not p["position_approx"] for p in P),
                     with_shelf=sum(p["fixture_id"] is not None for p in P),
                     with_level=sum(p["shelf_level"] is not None for p in P),
                     fixtures_with_products=sum(1 for f in FX.values() if f.get("n_products")))
json.dump(rep, open(ROOT / "outputs/s19_store/validation.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(rep, ensure_ascii=False, indent=1))
