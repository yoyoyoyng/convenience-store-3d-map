#!/usr/bin/env python3
"""Step 13c (photoreal track): add the re-shoot videos to the EXISTING map instead of re-solving everything.

Why: a joint global SfM of all 19 videos (run all2) merged repetitive gondola faces wrongly - the gondola
re-shoot videos collapsed onto one spot and a ramen shelf landed diagonally across the store
(outputs/_all2_failed/per_video_products.png). The first map (run all, 5 videos) is consistent, so it is kept
FIXED and the new frames are only registered into it (+ new points triangulated):

 * database = run all2 (same DISK keypoints, same image/camera ids for the old 1497 frames - checked),
   which already holds the LightGlue matches + geometric verification of the new frames
 * pycolmap incremental mapper started from run all's model with fix_existing_frames=True and the old
   cameras constant, so the old poses / world frame (s16 world.json of run all) stay valid
 * stricter absolute-pose acceptance than the default to avoid wrong registrations on look-alike shelves

Output: outputs/s13_sfm/<out>/{sparse/0, summary.json}; world.json of run all copied to outputs/s16_world/<out>/
"""
import argparse, json, shutil, time
from pathlib import Path

import pycolmap

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--base", default="all", help="fixed SfM run")
ap.add_argument("--db_run", default="all2", help="run whose database holds features+matches of all frames")
ap.add_argument("--out", default="all3")
ap.add_argument("--min_inliers", type=int, default=60)
ap.add_argument("--min_inlier_ratio", type=float, default=0.35)
a = ap.parse_args()

base = pycolmap.Reconstruction(str(ROOT / "outputs/s13_sfm" / a.base / "sparse/0"))
db_path = ROOT / "outputs/s13_sfm" / a.db_run / "database.db"
img_root = ROOT / "outputs/s13_sfm" / a.db_run / "images"
db = pycolmap.Database.open(db_path)
ids = {im.name: im.image_id for im in db.read_all_images()}
db.close()
for im in base.images.values():  # the ids must agree, otherwise the fixed model would be attached to wrong images
    assert ids[im.name] == im.image_id, im.name

out = ROOT / "outputs/s13_sfm" / a.out
(out / "sparse").mkdir(parents=True, exist_ok=True)
opts = pycolmap.IncrementalPipelineOptions()
opts.fix_existing_frames = True
opts.constant_cameras = set(base.cameras.keys()) if isinstance(opts.constant_cameras, set) else list(base.cameras.keys())
opts.multiple_models = False
opts.mapper.abs_pose_min_num_inliers = a.min_inliers
opts.mapper.abs_pose_min_inlier_ratio = a.min_inlier_ratio
t0 = time.time()
recs = pycolmap.incremental_mapping(db_path, img_root, out / "sparse", opts,
                                    input_path=ROOT / "outputs/s13_sfm" / a.base / "sparse/0")
r = recs[max(recs, key=lambda k: recs[k].num_reg_images())]
if not (out / "sparse/0/images.bin").exists():
    (out / "sparse/0").mkdir(parents=True, exist_ok=True); r.write(out / "sparse/0")

# how far did the fixed frames move (should be ~0)
moved = []
for im in base.images.values():
    j = r.images.get(im.image_id)
    if j is not None and j.has_pose:
        moved.append(float(((im.projection_center() - j.projection_center()) ** 2).sum() ** 0.5))
regs = [im.name for im in r.images.values() if im.has_pose]
vids = sorted({n.split("/")[0] for n in ids})
summ = dict(base=a.base, db_run=a.db_run, mapping_s=round(time.time() - t0),
            registered=len(regs), images=len(ids), points3D=r.num_points3D(),
            mean_reproj_error=r.compute_mean_reprojection_error(),
            fixed_frames_max_move_sfm_units=max(moved) if moved else None,
            per_video={v: [sum(n.startswith(v + "/") for n in regs), sum(n.startswith(v + "/") for n in ids)] for v in vids},
            params=vars(a))
(out / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
# same SfM frame as the base run -> same world transform
w_out = ROOT / "outputs/s16_world" / a.out; w_out.mkdir(parents=True, exist_ok=True)
shutil.copy(ROOT / "outputs/s16_world" / a.base / "world.json", w_out / "world.json")
