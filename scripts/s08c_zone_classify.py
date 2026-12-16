#!/usr/bin/env python3
"""Step 8c: zero-shot zone category of every detail frame with CLIP (openai/clip-vit-base-patch32).
Probabilities are smoothed over time (the videos sweep continuously along shelves).
Output: outputs/s08_registration/zones_<video>.json {file: {"probs": [...], "zone": name}}
"""
import argparse
import json
from pathlib import Path
import os
RUN = os.environ.get("STORE_RUN", "all")  # SfM / 3DGS run name (all = first 5 videos, all2 = + re-shoot videos)
DETAIL_VIDEOS = os.environ.get("STORE_VIDEOS", "IMG_1197 IMG_1198 IMG_1199_3 IMG_1199_4").split()

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import uniform_filter1d
from transformers import CLIPModel, CLIPProcessor

ZONES = {
    "ramen": ["a convenience store shelf full of instant ramen noodle cups and noodle packs",
              "shelves of cup noodles, instant rice bowls and porridge cups"],
    "drinks": ["a glass door refrigerator in a convenience store full of bottled drinks and cans",
               "rows of soda cans, juice bottles and water bottles in a cooler"],
    "bag_snacks": ["a convenience store shelf of bagged potato chips and crispy snacks",
                   "rows of colorful snack bags hanging on a store shelf"],
    "household": ["a convenience store shelf of toiletries, tissues, face masks, toothbrushes and household goods",
                  "shelves with wet wipes, sanitary pads, socks, batteries and cosmetics"],
    "chilled_food": ["an open refrigerator in a convenience store with milk cartons, yogurt, coffee cups, kimbap and sandwiches",
                     "a refrigerated shelf of milk cartons, bottled coffee and iced coffee cups",
                     "a refrigerated shelf of triangle kimbap, lunch boxes and sandwiches"],
    "sweets": ["a convenience store shelf of chocolate bars, candy, gummy jelly and cookies",
               "boxes of cookies, chocolate and biscuits on a store shelf"],
    "counter": ["a convenience store checkout counter with a cash register",
                "a self checkout kiosk near the store entrance"],
}

ap = argparse.ArgumentParser()
ap.add_argument("--frames_root", default="outputs/s03_frames")
ap.add_argument("--videos", nargs="+", default=DETAIL_VIDEOS)
ap.add_argument("--out", default="outputs/s08_registration")
ap.add_argument("--smooth", type=int, default=5)
a = ap.parse_args()

dev = "cuda"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
names = list(ZONES)
with torch.no_grad():
    ti = proc(text=[p for n in names for p in ZONES[n]], return_tensors="pt", padding=True).to(dev)
    tf = torch.nn.functional.normalize(model.get_text_features(**ti), dim=-1)
    sizes = [len(ZONES[n]) for n in names]  # average the prompt embeddings of each zone
    tf = torch.stack([t_.mean(0) for t_ in torch.split(tf, sizes)])
    tf = torch.nn.functional.normalize(tf, dim=-1)
summary = {}
for v in a.videos:
    files = sorted((Path(a.frames_root) / v / "images").glob("*.jpg"))
    P = []
    for i in range(0, len(files), 16):
        ims = [Image.open(f).convert("RGB") for f in files[i:i + 16]]
        with torch.no_grad():
            x = proc(images=ims, return_tensors="pt").to(dev)
            f = torch.nn.functional.normalize(model.get_image_features(**x), dim=-1)
            P.append((100 * f @ tf.T).softmax(-1).cpu().numpy())
    P = uniform_filter1d(np.concatenate(P), a.smooth, axis=0)
    res = {f.name: dict(probs=[round(float(p), 4) for p in pr], zone=names[int(pr.argmax())]) for f, pr in zip(files, P)}
    (Path(a.out) / f"zones_{v}.json").write_text(json.dumps(dict(zones=names, frames=res)))
    cnt = {n: int(sum(r["zone"] == n for r in res.values())) for n in names}
    summary[v] = cnt
    print(v, cnt, flush=True)
(Path(a.out) / "zones_summary.json").write_text(json.dumps(summary, indent=2))
