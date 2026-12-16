#!/usr/bin/env python3
"""Steps 9-10: de-duplicate product observations, assign fixture + shelf level, export JSON.

observation = one YOLO box with an OCR name (s07b) in one detail frame, with optional 3-D
position (s08d) and the frame's CLIP zone (s08c).

1. name key  : NFKC, upper-case, no spaces/punctuation; keys merged when one contains the other
               (len >= 3) or difflib ratio >= 0.8  (OCR variants such as BARISTA / ARISTA)
2. instances : observations with the same key are clustered by 3-D distance (< --merge_dist m,
               single linkage); observations without 3-D join the instance of the same key seen
               in the same video within +-4 frames, else form their own instance.
   -> one physical product location per instance; the same product on different fixtures stays
      as separate instances (requirement 9).
3. zone      : majority CLIP zone of the instance's frames.
4. fixture   : user-labelled zones map to the user's fixtures (라면, 음료수, 봉지과자, 생활용품).
               Other zones (냉장식품, 과자·초콜릿·젤리, 계산대) are placed on the unlabelled walls with
               a similarity transform SLAM-xy -> plan fitted on the 4 labelled zone centroids
               (estimated=True). Leave-one-out over the 4 anchors measures mapping accuracy.
5. level     : product height z (floor = 0) relative to the fixture's product-height range
               (5th-95th pct) split into 5 levels, 1 = bottom.
6. image     : crop of the best observation (det. conf x area) from the detail frame.
Instances observed only once with OCR score < 0.9 are dropped (single noisy reads).
"""
import argparse
import difflib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ZONE_KO = {"ramen": "라면", "drinks": "음료수", "bag_snacks": "봉지과자", "household": "생활용품",
           "chilled_food": "냉장식품(우유·커피·도시락)", "sweets": "과자·초콜릿·젤리", "counter": "계산대 주변"}
USER_ZONE_FIXTURE = {"ramen": "W_RAMEN", "drinks": "W_DRINK", "bag_snacks": "G_SNACK", "household": "G_HOUSEHOLD"}


def plan_fixtures(fp, depth=45):
    """fixtures in plan pixels: wall shelves as rectangles inset from the wall, gondolas as drawn"""
    o = fp["outline"]
    walls = {
        "W_RAMEN": (o[0], o[1], "라면", True),
        "W_WING": (o[1], o[2], None, False),
        "W_DRINK": (o[2], o[3], "음료수", True),
        "W_RIGHT": (o[3], o[4], None, False),
        "W_BOTTOM": (o[4], o[5], None, False),
        "W_LEFT": (o[7], o[0], None, False),
    }
    poly = np.array(o, float)
    cen = poly.mean(0)
    fx = {}
    for fid, (p, q, label, user) in walls.items():
        p, q = np.array(p, float), np.array(q, float)
        d = (q - p) / np.linalg.norm(q - p)
        n = np.array([-d[1], d[0]])
        mid = (p + q) / 2
        if cv2.pointPolygonTest(poly.astype(np.float32), tuple((mid + n * 10).astype(float)), False) < 0:
            n = -n
        a, b = p + d * 15, q - d * 15  # leave corners free
        rect = [a.tolist(), b.tolist(), (b + n * depth).tolist(), (a + n * depth).tolist()]
        fx[fid] = dict(id=fid, kind="wall", label=label, user_labeled=user, polygon=rect,
                       axis=[a.tolist(), b.tolist()], normal=n.tolist())
    for g in fp["gondolas"]:
        x1, y1, x2, y2 = g["rect"]
        ym = (y1 + y2) / 2
        fx[g["id"]] = dict(id=g["id"], kind="gondola", label=g["label"], user_labeled=True,
                           polygon=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]], axis=[[x1, ym], [x2, ym]], normal=[0, 1])
    return fx


def key_of(name):
    t = unicodedata.normalize("NFKC", name).upper()
    return re.sub(r"[^0-9A-Z가-힣]", "", t)


def umeyama2d(X, Y, allow_reflection=True):
    """similarity Y ~ s R X + t (R may include a reflection). returns (A, t) with Y = X @ A.T + t"""
    best = None
    for refl in ([False, True] if allow_reflection else [False]):
        Xr = X * np.array([-1, 1]) if refl else X
        mx, my = Xr.mean(0), Y.mean(0)
        U, S, Vt = np.linalg.svd((Y - my).T @ (Xr - mx) / len(X))
        Dm = np.eye(2); Dm[1, 1] = np.sign(np.linalg.det(U @ Vt))
        R = U @ Dm @ Vt
        s = np.trace(np.diag(S) @ Dm) / max(((Xr - mx) ** 2).sum(1).mean(), 1e-9)
        A = s * R @ (np.diag([-1, 1]) if refl else np.eye(2))
        t = my - A @ X.mean(0)
        err = np.linalg.norm(X @ A.T + t - Y, axis=1).mean()
        if best is None or err < best[2]:
            best = (A, t, err)
    return best


def nearest_fixture(pt, fixtures, allowed):
    best, bd = None, 1e18
    for fid in allowed:
        poly = np.array(fixtures[fid]["polygon"], np.float32)
        d = -cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), True)
        d = max(d, 0)
        if d < bd:
            best, bd = fid, d
    return best, bd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=["IMG_1197", "IMG_1198", "IMG_1199_3", "IMG_1199_4"])
    ap.add_argument("--merge_dist", type=float, default=0.6)
    ap.add_argument("--out", default="outputs/s10_store")
    ap.add_argument("--web", default="web")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    img_dir = Path(a.web) / "data" / "img"; img_dir.mkdir(parents=True, exist_ok=True)
    for f in img_dir.glob("*.jpg"):
        f.unlink()

    # ---------------- observations
    obs, unnamed_by_zone = [], Counter()
    for v in a.videos:
        lp = Path(f"outputs/s07_ocr/linked_{v}.json")
        if not lp.exists():
            continue
        linked = json.load(open(lp))
        p3 = json.load(open(f"outputs/s08_registration/products3d_{v}.json")) \
            if Path(f"outputs/s08_registration/products3d_{v}.json").exists() else {}
        zones = json.load(open(f"outputs/s08_registration/zones_{v}.json"))["frames"]
        files = sorted(linked)
        for fi, f in enumerate(files):
            pts = p3.get(f, [])
            for k, it in enumerate(linked[f]):
                xyz = pts[k]["xyz"] if k < len(pts) and pts[k]["box"] == it["box"] else None
                if not it["name"]:
                    unnamed_by_zone[zones[f]["zone"]] += 1
                    continue
                obs.append(dict(video=v, file=f, fidx=int(f.split("_f")[1][:6]), box=it["box"], conf=it["conf"],
                                name=it["name"], score=it["name_score"], key=key_of(it["name"]), xyz=xyz,
                                zone=zones[f]["zone"]))
    print("named observations", len(obs))

    # ---------------- merge name variants
    keys = Counter(o["key"] for o in obs if len(o["key"]) >= 2)
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]; k = parent[k]
        return k
    kl = sorted(keys, key=lambda k: -keys[k])
    for i, k1 in enumerate(kl):
        for k2 in kl[i + 1:]:
            short, long_ = sorted((k1, k2), key=len)
            if (len(short) >= 3 and short in long_ and len(short) >= 0.6 * len(long_)) or \
                    difflib.SequenceMatcher(None, k1, k2).ratio() >= 0.8:
                r1, r2 = find(k1), find(k2)
                if r1 != r2:
                    parent[r2 if keys[r2] < keys[r1] else r1] = r1 if keys[r2] < keys[r1] else r2
    for o in obs:
        o["gkey"] = find(o["key"]) if o["key"] in parent else o["key"]

    # ---------------- instances
    by_key = defaultdict(list)
    for o in obs:
        by_key[o["gkey"]].append(o)
    instances = []
    for gk, lst in by_key.items():
        with3 = [o for o in lst if o["xyz"]]
        no3 = [o for o in lst if not o["xyz"]]
        groups = []
        if with3:
            X = np.array([o["xyz"] for o in with3])
            lab = -np.ones(len(X), int); g = 0
            for i in range(len(X)):
                if lab[i] >= 0:
                    continue
                stack = [i]; lab[i] = g
                while stack:
                    j = stack.pop()
                    nb = np.nonzero((lab < 0) & (np.linalg.norm(X - X[j], axis=1) < a.merge_dist))[0]
                    lab[nb] = g; stack += nb.tolist()
                g += 1
            groups = [[with3[i] for i in np.nonzero(lab == gi)[0]] for gi in range(g)]
        for o in no3:
            tgt = None
            for gr in groups:
                if any(p["video"] == o["video"] and abs(p["fidx"] - o["fidx"]) <= 4 * 15 for p in gr):
                    tgt = gr; break
            if tgt is None:
                groups.append([o])
            else:
                tgt.append(o)
        instances += groups
    instances = [g for g in instances if len(g) >= 2 or g[0]["score"] >= 0.9]
    print("instances", len(instances))

    # ---------------- zone centroids (SLAM xy) and anchor transform to the plan
    fp = json.load(open("data/floorplan_layout.json"))
    fixtures = plan_fixtures(fp)
    zone_pts = defaultdict(list)
    for g in instances:
        for o in g:
            if o["xyz"]:
                zone_pts[o["zone"]].append(o["xyz"][:2])
    zc = {z: np.median(np.array(p), 0) for z, p in zone_pts.items() if len(p) >= 20}
    anchors = [z for z in USER_ZONE_FIXTURE if z in zc]
    fx_cent = {fid: np.array(f["polygon"]).mean(0) for fid, f in fixtures.items()}
    X = np.array([zc[z] for z in anchors]); Y = np.array([fx_cent[USER_ZONE_FIXTURE[z]] for z in anchors])
    A, t, err = umeyama2d(X, Y)
    loo = []
    for i, z in enumerate(anchors):  # leave-one-out
        m = np.arange(len(anchors)) != i
        A2, t2, _ = umeyama2d(X[m], Y[m])
        pred, d = nearest_fixture(X[i] @ A2.T + t2, fixtures, list(fixtures))
        loo.append(dict(zone=z, true_fixture=USER_ZONE_FIXTURE[z], predicted_fixture=pred,
                        correct=pred == USER_ZONE_FIXTURE[z], error_px=float(np.linalg.norm(X[i] @ A2.T + t2 - Y[i]))))
    unl = [fid for fid, f in fixtures.items() if not f["user_labeled"]]
    zone_fixture = dict(USER_ZONE_FIXTURE)
    est = {}
    for z in zc:
        if z in zone_fixture:
            continue
        p = zc[z] @ A.T + t
        fid, d = nearest_fixture(p, fixtures, [u for u in unl if u not in zone_fixture.values()] or unl)
        zone_fixture[z] = fid; est[z] = dict(fixture=fid, plan_xy=p.tolist(), dist_px=float(d))
    mapping_report = dict(anchors=anchors, anchor_fit_mean_error_px=float(err), leave_one_out=loo,
                          loo_accuracy=float(np.mean([r["correct"] for r in loo])) if loo else None,
                          estimated_zones=est, zone_centroids_slam={z: c.tolist() for z, c in zc.items()})
    print(json.dumps({k: v for k, v in mapping_report.items() if k != "zone_centroids_slam"}, indent=1, ensure_ascii=False))

    for fid, f in fixtures.items():
        cats = [z for z, ff in zone_fixture.items() if ff == fid]
        f["categories"] = [ZONE_KO[c] for c in cats]
        f["estimated"] = (not f["user_labeled"]) and bool(cats)
        if not f["label"]:
            f["label"] = " / ".join(ZONE_KO[c] for c in cats) if cats else "기타 진열대"

    # ---------------- products
    frames_cache = {}
    products = []
    zs_by_fixture = defaultdict(list)
    for g in instances:
        zone = Counter(o["zone"] for o in g).most_common(1)[0][0]
        fid = zone_fixture.get(zone)
        X3 = np.array([o["xyz"] for o in g if o["xyz"]])
        xyz = np.median(X3, 0).tolist() if len(X3) else None
        if xyz and fid:
            zs_by_fixture[fid].append(xyz[2])
        products.append(dict(g=g, zone=zone, fixture=fid, xyz=xyz))

    # shelf levels per fixture: the fixture's product-height range (5th-95th pct) split into N_LEVELS
    N_LEVELS = 5
    rows = {}
    for fid, zs in zs_by_fixture.items():
        if len(zs) >= 5:
            rows[fid] = (float(np.percentile(zs, 5)), float(np.percentile(zs, 95)))

    final = []
    for i, p in enumerate(products):
        g = p["g"]
        names = Counter(o["name"] for o in g)
        top_n = names.most_common(3)
        disp = max([n for n, c in top_n if c >= top_n[0][1] * 0.5], key=len)
        level = None
        if p["xyz"] and p["fixture"] in rows:
            lo, hi = rows[p["fixture"]]
            level = int(np.clip((p["xyz"][2] - lo) / max(hi - lo, 1e-6) * N_LEVELS, 0, N_LEVELS - 1)) + 1
        # plan position: anchor transform of SLAM xy, projected onto the fixture axis
        f = fixtures.get(p["fixture"])
        plan_xy, along = None, None
        if f:
            a0, a1 = np.array(f["axis"])
            if p["xyz"]:
                q = np.array(p["xyz"][:2]) @ A.T + t
                along = float(np.clip((q - a0) @ (a1 - a0) / np.dot(a1 - a0, a1 - a0), 0.03, 0.97))
            else:
                along = 0.5
            plan_xy = (a0 + along * (a1 - a0)).tolist()
        best = max(g, key=lambda o: o["conf"] * (o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))
        fpth = f"outputs/s03_frames/{best['video']}/images/{best['file']}"
        if fpth not in frames_cache:
            frames_cache.clear(); frames_cache[fpth] = cv2.imread(fpth)
        im = frames_cache[fpth]
        x1, y1, x2, y2 = map(int, best["box"])
        pad = 10
        crop = im[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        s = 320 / max(crop.shape[:2])
        if s < 1:
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        pid = f"P{i + 1:04d}"
        cv2.imwrite(str(img_dir / f"{pid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        final.append(dict(
            id=pid, name=disp, name_variants=[n for n, _ in names.most_common(5)],
            ocr_score=round(float(np.mean([o["score"] for o in g])), 3), n_observations=len(g),
            zone=ZONE_KO[p["zone"]], fixture_id=p["fixture"],
            fixture_name=fixtures[p["fixture"]]["label"] if p["fixture"] else None,
            fixture_estimated=bool(fixtures[p["fixture"]]["estimated"]) if p["fixture"] else None,
            shelf_level=level, shelf_levels_total=N_LEVELS if level else None,
            xyz_slam_aligned=[round(c, 3) for c in p["xyz"]] if p["xyz"] else None,
            plan_xy=[round(c, 1) for c in plan_xy] if plan_xy else None, along=along,
            image=f"data/img/{pid}.jpg",
            source=dict(video=best["video"], frame=best["file"], box=best["box"]),
            frames=sorted({f"{o['video']}/{o['file']}" for o in g})[:20]))

    store = dict(meta=dict(title="세븐일레븐 매장 디지털 트윈", units="plan pixels (1 px ~ 1 cm, relative)",
                           floorplan_outline=fp["outline"], entrance=fp["entrance"],
                           n_products=len(final), unnamed_boxes_by_zone={ZONE_KO[k]: v for k, v in unnamed_by_zone.items()},
                           note="상품명은 OCR로 읽힌 텍스트만 사용 (인식 실패 상품은 등록하지 않음). "
                                "estimated=true 진열대는 영상 기반 자동 추정."),
                 fixtures=list(fixtures.values()), products=final, mapping_report=mapping_report)
    for o in (out / "store.json", Path(a.web) / "data" / "store.json"):
        o.write_text(json.dumps(store, ensure_ascii=False, indent=1))
    (out / "mapping_report.json").write_text(json.dumps(mapping_report, ensure_ascii=False, indent=2))
    cnt = Counter(p["fixture_id"] for p in final)
    print("products per fixture", dict(cnt))
    print("with 3D", sum(p["xyz_slam_aligned"] is not None for p in final), "/", len(final))


if __name__ == "__main__":
    main()
