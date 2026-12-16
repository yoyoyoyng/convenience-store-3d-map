#!/bin/bash
# Step 4: SLAM3R reconstruction of the store-overview frames, then compact the per-frame
# predictions (float16 / uint8) so they fit on disk.
# usage: bash scripts/s04_run_slam3r.sh <frames_dir> <run_name> [keyframe_stride] [num_scene_frame] [win_r]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${PY:-$HOME/miniconda3/envs/store3d/bin/python}
FRAMES="$(realpath "$1")"; NAME="$2"; KF="${3:--1}"; NSF="${4:-20}"; WINR="${5:-5}"
OUT="$ROOT/outputs/s04_slam3r"
mkdir -p "$OUT"
export HF_HOME="$ROOT/hf_cache"
cd "$ROOT/semantic3d/third_party/SLAM3R"
"$PY" recon.py --test_name "$NAME" --dataset "$FRAMES" --gpu_id 0 \
  --keyframe_stride "$KF" --win_r "$WINR" --num_scene_frame "$NSF" --initial_winsize 7 \
  --conf_thres_l2w 12 --conf_thres_i2p 1.5 --num_points_save 3000000 --max_num_register 10 \
  --update_buffer_intv 1 --buffer_size 100 --buffer_strategy reservoir --retrieve_freq 1 \
  --keyframe_adapt_min 1 --keyframe_adapt_max 20 --keyframe_adapt_stride 1 \
  --save_preds --save_dir "$OUT" > "$OUT/${NAME}_log.txt" 2>&1
cd "$OUT/$NAME"
"$PY" - "$FRAMES" <<'EOF'
import numpy as np, json, os, sys
p = 'preds/'
pc = np.load(p + 'registered_pcds.npy'); cf = np.load(p + 'registered_confs.npy')
lp = np.load(p + 'local_pcds.npy'); im = np.load(p + 'input_imgs.npy')
np.savez('preds_compact.npz', registered_pcds=pc.astype(np.float16), registered_confs=cf.astype(np.float16),
         local_pcds=lp.astype(np.float16), input_imgs=np.clip(im, 0, 255).astype(np.uint8))
frames = sorted(f for f in os.listdir(sys.argv[1]) if f.lower().endswith('.jpg'))
meta = json.load(open(p + 'metadata.json'))
meta.update(frames=frames, crop='resize short side to 224 then center-crop 224x224')
json.dump(meta, open('preds_compact_meta.json', 'w'), indent=1)
print('mean registered conf per frame:', float(cf.mean()))
EOF
rm -f preds/*.npy
tr '\r' '\n' < "$OUT/${NAME}_log.txt" | grep -E "mean confidence for whole|views with low|filered" | cut -c1-200
