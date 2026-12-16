#!/bin/bash
# Full pipeline: videos -> frames -> SLAM3R -> layout -> YOLO/OCR -> registration -> store.json -> web + QR
# Usage: bash run_all.sh            (each step skips nothing; outputs are overwritten)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/store3d/bin/python}
export HF_HOME="$PWD/hf_cache"

echo "== 3. frames"
$PY scripts/s03_extract_frames.py --video data/videos/IMG_1195.MOV --out outputs/s03_frames/IMG_1195 --fps 6 --long_side 960
for v in IMG_1197 IMG_1198 IMG_1199_3 IMG_1199_4; do
  $PY scripts/s03_extract_frames.py --video data/videos/$v.MOV --out outputs/s03_frames/$v --fps 2 --long_side 1920 --dup_thresh 6
done

echo "== 4. SLAM3R + alignment"
bash scripts/s04_run_slam3r.sh outputs/s03_frames/IMG_1195/images IMG_1195 -1 20 5
$PY semantic3d/pipelines/prepare_pointcloud.py --input outputs/s04_slam3r/IMG_1195/IMG_1195_images_recon.ply \
    --output outputs/s04_slam3r/aligned/IMG_1195_aligned.ply
$PY scripts/s04b_alignment_transform.py
$PY scripts/render_pcd.py outputs/s04_slam3r/aligned/IMG_1195_aligned.ply outputs/s04_slam3r/aligned/views.png --zmax 2.2

echo "== 5. SpatialLM + geometric fallback"
$PY scripts/s05_run_spatiallm.py -p outputs/s04_slam3r/aligned/spatiallm_input.ply -o outputs/s05_spatiallm/layout_all.txt \
    -m manycore-research/SpatialLM1.1-Qwen-0.5B -d all --seed 0
$PY scripts/s05_run_spatiallm.py -p outputs/s04_slam3r/aligned/spatiallm_input.ply -o outputs/s05_spatiallm/layout_object_seed0.txt \
    -m manycore-research/SpatialLM1.1-Qwen-0.5B -d object -c refrigerator bookcase wine_cabinet cupboard sideboard shoe_cabinet desk bar --seed 0
$PY scripts/s05b_extract_shelves.py

echo "== 6. YOLO (comparison + detection)"
$PY scripts/s06_compare_yolo.py
$PY scripts/s06b_detect_products.py

echo "== 7. OCR + linking"
$PY scripts/s07a_ocr_frames.py
$PY scripts/s07b_link_ocr.py

echo "== 8. registration detail -> overview, zones, 3-D positions"
$PY scripts/s08a_overview_hr.py
$PY scripts/s08b_register_frames.py
$PY scripts/s08c_zone_classify.py
$PY scripts/s08d_product_3d.py

echo "== 9-10. floor-plan fit attempt, de-dup, store.json"
$PY scripts/s09b_build_store_json.py

echo "== 11. validation"
$PY scripts/s11_validate.py

echo "== 13-19. photoreal track: joint SfM -> world frame -> 3DGS -> fixtures/products -> web3d"
export TORCH_HOME=~/.cache/torch
$PY scripts/s13_sfm.py --run all                       # joint global SfM of all 5 videos (CPU mapping, ~40 min)
$PY scripts/s13b_topview.py all                       # gravity + outlier-camera flags
$PY scripts/s15a_zone_targets.py all                  # CLIP zone at each frame's observed shelf
$PY scripts/s16_world_frame.py --run all              # world frame (y up, metres, ramen top-left)
CT=~/miniconda3/envs/cudatk                           # nvcc 13.0 for gsplat JIT (sm_120)
env CUDA_HOME=$CT PATH=$CT/bin:$HOME/miniconda3/envs/store3d/bin:$PATH TORCH_CUDA_ARCH_LIST=12.0 \
    $PY scripts/s14_train_3dgs.py --out all --long 960 --iters 30000
$PY scripts/s18_fixtures_from_splat.py --min_pts 8    # shelves from gaussian centres
$PY scripts/s17_products_sfm.py                       # product 3-D from SfM keypoints in YOLO boxes
$PY scripts/s17b_build_store_sfm.py --fixtures outputs/s18_fixtures/all/fixtures_world.json --extra_fixtures ""  # geometric-only pass (for category centroids)
# (진열대 배치 단계는 이 저장소에서 제외함. README 참고)
$PY scripts/s17b_build_store_sfm.py                   # -> outputs/s19_store/store.json, web3d/data
$PY scripts/s22_fix_names.py                          # photo-reviewed names (2026-12-15 backup + names_reviewed.txt) -> web3d/data/store.json
$PY scripts/s19_export_web_splat.py                   # -> web3d/data/scene.splat
$PY scripts/s19b_validate_sfm.py

echo "== 12. serve + QR (box version on 8765, photoreal on 8766)"
$PY scripts/s12_serve_qr.py --dir web3d --port 8766 --no-serve
(cd web3d && python3 -m http.server 8766 --bind 0.0.0.0 &)
$PY scripts/s12_serve_qr.py
