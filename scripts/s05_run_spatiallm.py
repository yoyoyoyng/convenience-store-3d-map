#!/usr/bin/env python3
"""Step 5: run SpatialLM (third_party/SpatialLM/inference.py) unchanged, with two runtime shims
for this machine (RTX 5060 / sm_120, torch 2.13+cu130, no nvcc):

  * torch_scatter has no wheel for torch 2.13 -> provide segment_csr in pure PyTorch.
  * flash_attn cannot be built without nvcc -> provide flash_attn_varlen_qkvpacked_func
    implemented with torch.nn.functional.scaled_dot_product_attention (same math as
    flash attention: softmax(QK^T*scale)V inside each variable-length segment).
    Sonata's own non-flash path materialises the full (N,H,1024,1024) matrix and OOMs on 8 GB.

All CLI arguments are passed straight to SpatialLM's inference.py.
example:
  python scripts/s05_run_spatiallm.py -p outputs/s04_slam3r/aligned/spatiallm_input.ply \
      -o outputs/s05_spatiallm/layout_all.txt -m manycore-research/SpatialLM1.1-Qwen-0.5B -d all
"""
import os
import runpy
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SPATIALLM = ROOT / "semantic3d" / "third_party" / "SpatialLM"


def segment_csr(src, indptr, reduce="sum"):
    counts = indptr[1:] - indptr[:-1]
    seg = torch.repeat_interleave(torch.arange(len(counts), device=src.device), counts)
    out = torch.zeros((len(counts),) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device)
    if reduce in ("sum", "add", "mean"):
        out.index_add_(0, seg, src)
        if reduce == "mean":
            out = out / counts.clamp(min=1).to(src.dtype).view(-1, *([1] * (src.dim() - 1)))
    elif reduce in ("max", "min"):
        out = out.index_reduce_(0, seg, src, "amax" if reduce == "max" else "amin", include_self=False)
    else:
        raise ValueError(reduce)
    return out


shim = types.ModuleType("torch_scatter")
shim.segment_csr = segment_csr
sys.modules["torch_scatter"] = shim



def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen=None, dropout_p=0.0, softmax_scale=None,
                                     chunk=64, **_):
    """qkv: (total, 3, H, D); cu_seqlens: (B+1,) int32. Returns (total, H, D)."""
    import torch.nn.functional as F
    out = torch.empty(qkv.shape[0], qkv.shape[2], qkv.shape[3], dtype=qkv.dtype, device=qkv.device)
    cu = cu_seqlens.tolist()
    lens = [b - a for a, b in zip(cu[:-1], cu[1:])]
    i = 0
    while i < len(lens):  # group consecutive equal-length segments -> batched SDPA
        j = i
        while j < len(lens) and lens[j] == lens[i] and j - i < chunk:
            j += 1
        L, s, e = lens[i], cu[i], cu[j]
        x = qkv[s:e].reshape(j - i, L, 3, qkv.shape[2], qkv.shape[3]).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(x[0], x[1], x[2], dropout_p=dropout_p, scale=softmax_scale)
        out[s:e] = o.permute(0, 2, 1, 3).reshape(e - s, qkv.shape[2], qkv.shape[3])
        i = j
    return out


import importlib.machinery  # noqa: E402

fa = types.ModuleType("flash_attn")
# a spec is needed because transformers calls importlib.util.find_spec("flash_attn");
# transformers still reports FlashAttention-2 as unavailable (no package metadata), so the
# Qwen LLM keeps its default attention - only Sonata uses this function.
fa.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
fa.flash_attn_varlen_qkvpacked_func = flash_attn_varlen_qkvpacked_func
sys.modules["flash_attn"] = fa

sys.path.insert(0, str(SPATIALLM))
os.chdir(SPATIALLM)

# resolve relative paths given on the CLI against the caller's cwd
argv = sys.argv[1:]
for flag in ("-p", "--point_cloud", "-o", "--output"):
    if flag in argv:
        i = argv.index(flag) + 1
        argv[i] = str(Path(os.environ.get("CALLER_CWD", ROOT)) / argv[i]) if not os.path.isabs(argv[i]) else argv[i]
sys.argv = ["inference.py"] + argv
runpy.run_path(str(SPATIALLM / "inference.py"), run_name="__main__")
