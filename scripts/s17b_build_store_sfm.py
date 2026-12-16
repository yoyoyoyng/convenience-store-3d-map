#!/usr/bin/env python3
"""Step 17b (photoreal track): de-duplicate products, assign real fixtures + shelf levels, export store JSON.

Differences from s09b (SLAM3R track):
  * 3-D comes from the joint SfM (s17, world metres) for ~95 % of named boxes; a named box without own 3-D gets
    the median 3-D of the other boxes in the same frame (position_approx=True) - that is the shelf being filmed.
  * fixtures are the physical shelves found in the 3DGS (s18), not the layout; every product is assigned to the
    nearest fixture footprint (x/z) within --max_fixture_dist.
  * fixture label = majority CLIP zone of its products (independent of product position); OCR keywords are not used
    here, so V3 (keyword vs fixture) stays an independent check.
  * shelf level = peaks of the fixture's product-height histogram (real shelf boards), 1 = bottom.
Name merging / instance clustering / single-read filter are the same as s09b (imported).
Unreadable products are never given invented names (only OCR text is used).
"""
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path
import os
RUN = os.environ.get("STORE_RUN", "all")  # SfM / 3DGS run name (all = first 5 videos, all2 = + re-shoot videos)
DETAIL_VIDEOS = os.environ.get("STORE_VIDEOS", "IMG_1197 IMG_1198 IMG_1199_3 IMG_1199_4").split()

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s09b_build_store_json import key_of, ZONE_KO  # noqa: E402
import difflib  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def merge_keys(obs):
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


def poly_dist(pt, poly):
    return max(0.0, -cv2.pointPolygonTest(np.array(poly, np.float32), (float(pt[0]), float(pt[1])), True))


def shelf_levels(ys, min_sep=0.22):
    """board heights from product centre heights; returns sorted peak heights."""
    ys = np.asarray(ys)
    if len(ys) < 6:
        return None
    lo, hi = ys.min() - 0.1, ys.max() + 0.1
    bins = np.arange(lo, hi + 0.02, 0.02)
    h, _ = np.histogram(ys, bins)
    hs = gaussian_filter1d(h.astype(float), 2)
    pk, _ = find_peaks(hs, distance=int(min_sep / 0.02), height=max(1.0, hs.max() * 0.2))
    return sorted((bins[pk] + 0.01).tolist()) if len(pk) else None


def camera_centres():
    """world-frame camera centre of every SfM image (for in-distribution viewpoints in the web viewer)."""
    import pycolmap
    W = json.load(open(ROOT / f"outputs/s16_world/{RUN}/world.json"))
    R, t, sc = np.array(W["R"]), np.array(W["t"]), W["s"]
    rec = pycolmap.Reconstruction(str(ROOT / f"outputs/s13_sfm/{RUN}/sparse/0"))
    out = {}
    for im in rec.images.values():
        if im.name in set(W["outlier_images"]):
            continue
        cf = im.cam_from_world; cf = cf() if callable(cf) else cf; M = np.asarray(cf.matrix())
        out[im.name] = sc * R @ (-M[:, :3].T @ M[:, 3]) + t
    return out


def view_of(p, best, cams):
    """viewpoint = where the best photo of the product was taken (the splat is sharpest from training views)."""
    c = cams.get(f"{best['video']}/{best['file']}")
    if c is None or p["xyz"] is None:
        return None
    return dict(pos=[round(float(v), 3) for v in c], target=[round(float(v), 3) for v in p["xyz"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=DETAIL_VIDEOS)
    ap.add_argument("--merge_dist", type=float, default=0.5)
    ap.add_argument("--max_fixture_dist", type=float, default=0.8)
    ap.add_argument("--extra_fixtures", default=f"outputs/s18_fixtures/{RUN}/fixtures_world.json")
    ap.add_argument("--extra_min_gap", type=float, default=0.3, help="m; extra fixture must be this far from layout fixtures")
    ap.add_argument("--extra_min_products", type=int, default=3, help="extras with fewer products are treated as noise")
    ap.add_argument("--fixtures", default="outputs/s20_layout_fixtures/fixtures_world.json",
                    help="s20 = store layout + answers (default); s18 = purely geometric")
    ap.add_argument("--out", default="outputs/s19_store")
    ap.add_argument("--web", default="web3d")
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    img_dir = ROOT / a.web / "data" / "img"; img_dir.mkdir(parents=True, exist_ok=True)
    for f in img_dir.glob("*.jpg"):
        f.unlink()

    obs, unnamed = [], Counter()
    for v in a.videos:
        linked = json.load(open(ROOT / f"outputs/s07_ocr/linked_{v}.json"))
        p3 = json.load(open(ROOT / f"outputs/s17_products/products3d_{v}.json"))
        zones = json.load(open(ROOT / f"outputs/s08_registration/zones_{v}.json"))["frames"]
        for f in sorted(linked):
            pts = p3.get(f, [])
            frame3d = [p["xyz"] for p in pts if p["xyz"]]
            fmed = np.median(np.array(frame3d), 0).tolist() if len(frame3d) >= 3 else None
            for k, it in enumerate(linked[f]):
                xyz = pts[k]["xyz"] if k < len(pts) and pts[k]["box"] == it["box"] else None
                if not it["name"]:
                    unnamed[zones[f]["zone"]] += 1
                    continue
                obs.append(dict(video=v, file=f, fidx=int(f.split("_f")[1][:6]), box=it["box"], conf=it["conf"],
                                name=it["name"], score=it["name_score"], key=key_of(it["name"]),
                                xyz=xyz, xyz_frame=fmed, zone=zones[f]["zone"]))
    print("named observations", len(obs), "with own 3-D", sum(o["xyz"] is not None for o in obs))
    merge_keys(obs)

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
            (groups.append([o]) if tgt is None else tgt.append(o))
        instances += groups
    instances = [g for g in instances if len(g) >= 2 or g[0]["score"] >= 0.9]
    print("instances", len(instances))

    FX = json.load(open(ROOT / a.fixtures))["fixtures"]
    EXTRA = json.load(open(ROOT / "data/floorplan_labels.json")).get("extra_fixtures", {})
    fixtures = {f["id"]: f for f in FX}
    if a.extra_fixtures:
        # small displays that the layout plan does not show: geometric fixtures (s18) not overlapping any layout
        # fixture are added as estimated extras (kept only if products land on them)
        for f in json.load(open(ROOT / a.extra_fixtures))["fixtures"]:
            corners = np.array(f["polygon"])
            if f["id"] in EXTRA.get("force_include", []) or \
                    min(min(poly_dist(c, g["polygon"]) for c in np.r_[corners, [f["center"]]]) for g in FX) > a.extra_min_gap:
                xid = "X" + f["id"][1:]
                lb = EXTRA.get("labels", {}).get(xid)
                # snap to the store axes (world x/z are aligned with the walls in s16): geometric rectangles of
                # small displays come out tilted because their points are sparse
                yaw = round(f["yaw"] / (np.pi / 2)) * (np.pi / 2)
                uu, nn = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
                ctr = np.array(f["center"]); L_, D_ = f["length"] / 2, f["depth"] / 2
                f = dict(f, yaw=float(yaw), polygon=[(ctr + uu * L_ + nn * D_).round(3).tolist(), (ctr - uu * L_ + nn * D_).round(3).tolist(),
                                                     (ctr - uu * L_ - nn * D_).round(3).tolist(), (ctr + uu * L_ - nn * D_).round(3).tolist()],
                         axis=[(ctr + uu * L_).round(3).tolist(), (ctr - uu * L_).round(3).tolist()])
                fixtures[xid] = dict(f, id=xid, kind="extra", source="s18 geometric",
                                     user_label=lb["label"] if lb else None, user_categories=lb["categories"] if lb else None,
                                     label_source=lb["source"] if lb else "CLIP majority")
    prods = []
    for g in instances:
        X3 = np.array([o["xyz"] for o in g if o["xyz"]])
        approx = False
        if len(X3):
            xyz = np.median(X3, 0)
        else:
            Xf = np.array([o["xyz_frame"] for o in g if o["xyz_frame"]])
            xyz = np.median(Xf, 0) if len(Xf) else None
            approx = True
        fid, fd = None, None
        if xyz is not None:
            ds = {k: poly_dist((xyz[0], xyz[2]), f["polygon"]) for k, f in fixtures.items()}
            k = min(ds, key=ds.get)
            if ds[k] <= a.max_fixture_dist:
                fid, fd = k, ds[k]
        prods.append(dict(g=g, xyz=xyz, approx=approx, fixture=fid, fdist=fd))

    # gondola faces: decide the face from WHERE THE CAMERA STOOD (a face can only be filmed from its own aisle);
    # product depth alone is not precise enough to separate the two sides of a gondola
    cams_all = camera_centres()
    faces = defaultdict(dict)
    for fid, f in fixtures.items():
        if f.get("parent"):
            faces[f["parent"]][fid.rsplit("_", 1)[1]] = f
    n_switched = 0
    for p in prods:
        f = fixtures.get(p["fixture"]) if p["fixture"] else None
        if not f or not f.get("parent") or p["xyz"] is None:
            continue
        fc = faces[f["parent"]]
        cN, cS = np.mean(fc["N"]["polygon"], 0), np.mean(fc["S"]["polygon"], 0)
        cW, cE = np.mean(fc["W"]["polygon"], 0), np.mean(fc["E"]["polygon"], 0)
        c = (cN + cS) / 2; n = (cN - cS) / np.linalg.norm(cN - cS); u = (cE - cW) / np.linalg.norm(cE - cW)
        half_mid = fc["N"]["length"] / 2
        votes = Counter()
        for o in p["g"]:
            cam = cams_all.get(f"{o['video']}/{o['file']}")
            if cam is None:
                continue
            rc = np.array([cam[0], cam[2]]) - c
            pa = (np.array([p["xyz"][0], p["xyz"][2]]) - c) @ u
            if abs(pa) > half_mid:          # product lies on an end cap: position decides
                votes["E" if pa > 0 else "W"] += 1
            else:
                votes["N" if rc @ n > 0 else "S"] += 1
        if votes:
            side = votes.most_common(1)[0][0]
            new = fc[side]["id"]
            if new != p["fixture"]:
                n_switched += 1; p["fixture"] = new
    print("gondola products re-assigned by camera side:", n_switched)

    # fixture labels from the CLIP zones of their products' frames
    zc = defaultdict(Counter)
    for p in prods:
        if p["fixture"]:
            for o in p["g"]:
                zc[p["fixture"]][o["zone"]] += 1
    for fid, f in fixtures.items():
        c = zc.get(fid, Counter()); tot = sum(c.values())
        cats = [z for z, n in c.most_common() if n >= 0.25 * tot] if tot else []
        f["zone_counts"] = {ZONE_KO[z]: n for z, n in c.items()}
        if f.get("user_label"):          # the user told us what is on this shelf (data/floorplan_labels.json)
            f["label"] = f["user_label"]
            f["categories"] = [ZONE_KO[z] for z in f["user_categories"]]
            f["estimated"] = False
        else:                            # otherwise: majority CLIP zone of its products' frames
            f["categories"] = [ZONE_KO[z] for z in cats]
            f["label"] = " / ".join(ZONE_KO[z].split("(")[0] for z in cats[:2]) if cats else "진열대"
            f["estimated"] = True
        f["n_products"] = 0

    # shelf levels
    ys_by_f = defaultdict(list)
    for p in prods:
        if p["fixture"] and not p["approx"]:
            ys_by_f[p["fixture"]].append(p["xyz"][1])
    boards = {fid: shelf_levels(ys) for fid, ys in ys_by_f.items()}
    for fid, b in boards.items():
        fixtures[fid]["level_heights"] = [round(x, 3) for x in b] if b else None

    cams = camera_centres()
    final, cache = [], {}
    for p in sorted(prods, key=lambda p: (p["fixture"] or "~", -len(p["g"]))):
        g = p["g"]
        names = Counter(o["name"] for o in g)
        top = names.most_common(3)
        disp = max([n for n, c in top if c >= top[0][1] * 0.5], key=len)
        level = nlev = None
        b = boards.get(p["fixture"])
        if b and p["xyz"] is not None:
            level = int(np.argmin([abs(p["xyz"][1] - h) for h in b])) + 1; nlev = len(b)
        best = max(g, key=lambda o: o["conf"] * (o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))
        fp_ = ROOT / f"outputs/s03_frames/{best['video']}/images/{best['file']}"
        if fp_ not in cache:
            cache.clear(); cache[fp_] = cv2.imread(str(fp_))
        im = cache[fp_]
        x1, y1, x2, y2 = map(int, best["box"])
        crop = im[max(0, y1 - 10):y2 + 10, max(0, x1 - 10):x2 + 10]
        s = 320 / max(crop.shape[:2])
        if s < 1:
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        pid = f"P{len(final) + 1:04d}"
        cv2.imwrite(str(img_dir / f"{pid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if p["fixture"]:
            fixtures[p["fixture"]]["n_products"] += 1
        zone = Counter(o["zone"] for o in g).most_common(1)[0][0]
        final.append(dict(
            id=pid, name=disp, name_variants=[n for n, _ in names.most_common(5)],
            ocr_score=round(float(np.mean([o["score"] for o in g])), 3), n_observations=len(g),
            frame_zone=ZONE_KO[zone], fixture_id=p["fixture"],
            fixture_name=fixtures[p["fixture"]]["label"] if p["fixture"] else None,
            fixture_dist_m=round(p["fdist"], 3) if p["fdist"] is not None else None,
            shelf_level=level, shelf_levels_total=nlev,
            xyz=[round(float(c), 3) for c in p["xyz"]] if p["xyz"] is not None else None,
            position_approx=p["approx"], image=f"data/img/{pid}.jpg",
            source=dict(video=best["video"], frame=best["file"], box=best["box"]),
            frames=sorted({f"{o['video']}/{o['file']}" for o in g})[:20],
            view=view_of(p, best, cams)))
    # fixture viewpoint: median capture position of its products, looking at the fixture centre at product height
    for fid, f in fixtures.items():
        vs = [q["view"] for q in final if q["fixture_id"] == fid and q["view"]]
        if vs:
            pos = np.median(np.array([v["pos"] for v in vs]), 0); tg = np.median(np.array([v["target"] for v in vs]), 0)
            back = pos - tg; back[1] = 0; n = np.linalg.norm(back)
            if n > 1e-6:   # step back to see the shelf, but stop before entering another fixture (occluder)
                want = float(np.clip(f["length"] * 0.4, 0.8, 3.0)); d_ = 0.0
                while d_ + 0.1 <= want:
                    q = pos + (back / n) * (d_ + 0.1)
                    if any(poly_dist((q[0], q[2]), g["polygon"]) < 0.35 for k, g in fixtures.items() if k != fid):
                        break
                    d_ += 0.1
                pos = pos + (back / n) * d_
            pos[1] = max(pos[1], 1.4)                                   # eye height
            f["view"] = dict(pos=[round(float(v), 3) for v in pos], target=[round(float(f["center"][0]), 3), round(float(tg[1]), 3), round(float(f["center"][1]), 3)])
    W = json.load(open(ROOT / f"outputs/s16_world/{RUN}/world.json"))
    for fid in [k for k, f in fixtures.items() if f.get("kind") == "extra" and f["n_products"] < a.extra_min_products]:
        for q in final:
            if q["fixture_id"] == fid:
                q.update(fixture_id=None, fixture_name=None, fixture_dist_m=None, shelf_level=None, shelf_levels_total=None)
        del fixtures[fid]
    store = dict(meta=dict(title="세븐일레븐 매장 디지털 트윈 (실사 3D)", units="metres (world frame, y up; scale from 1.4 m camera-height assumption)",
                           splat="data/scene.splat", world=dict(s=W["s"], yaw_deg=W["yaw_deg"]),
                           n_products=len(final), unnamed_boxes_by_zone={ZONE_KO[k]: v for k, v in unnamed.items()},
                           note="상품명은 OCR로 읽힌 텍스트만 사용 (인식 실패 상품은 등록하지 않음). 진열대는 3D 재구성에서 자동 검출, "
                                "진열대 이름은 그 진열대 상품 프레임의 CLIP 분류 다수결."),
                 fixtures=list(fixtures.values()), products=final)
    for o in (out / "store.json", ROOT / a.web / "data" / "store.json"):
        o.write_text(json.dumps(store, ensure_ascii=False, indent=1))
    cnt = Counter(p["fixture_id"] for p in final)
    print("products", len(final), "with 3D", sum(p["xyz"] is not None for p in final),
          "approx", sum(p["position_approx"] for p in final), "with level", sum(p["shelf_level"] is not None for p in final),
          "unassigned", cnt.get(None, 0))
    for fid, f in fixtures.items():
        print(fid, f["label"], f["n_products"], "levels", len(f.get("level_heights") or []), f"len {f['length']:.2f}")


if __name__ == "__main__":
    main()
