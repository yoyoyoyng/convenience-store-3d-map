"""Step 14 (photoreal track): train a 3D Gaussian Splatting model on the joint SfM (s13).

Inputs : outputs/s13_sfm/<run>/sparse/<k>  (pycolmap reconstruction, OPENCV cameras)
         outputs/s13_sfm/<run>/images/<video>/<frame>.jpg
Output : outputs/s14_3dgs/<out>/
           point_cloud.ply   standard 3DGS ply (SH degree a.sh)
           scene.splat       compact 32 B/gaussian file for web viewers (DC colour only)
           metrics.json      PSNR/SSIM on held-out views (every --holdout-th registered image)
           renders/          held-out GT | render pairs
Uses gsplat (CUDA kernels JIT compiled with nvcc from conda env cudatk, sm_120).
"""
import argparse, json, math, time, random
from pathlib import Path
import os
RUN = os.environ.get("STORE_RUN", "all")  # SfM / 3DGS run name (all = first 5 videos, all2 = + re-shoot videos)
DETAIL_VIDEOS = os.environ.get("STORE_VIDEOS", "IMG_1197 IMG_1198 IMG_1199_3 IMG_1199_4").split()

import cv2
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import rasterization, DefaultStrategy

ROOT = Path(__file__).resolve().parents[1]
C0 = 0.28209479177387814


def cam_from_world(im):
    c = im.cam_from_world
    c = c() if callable(c) else c
    m = np.asarray(c.matrix())
    T = np.eye(4); T[:3] = m
    return T


def load_views(rec, img_root, long_side, holdout, world=None, skip=(), limit=0):
    views, maps = [], {}
    ims = sorted([im for im in rec.images.values() if im.has_pose and im.name not in skip], key=lambda i: i.name)
    if limit:
        ims = ims[::max(1, len(ims) // limit)]
    for k, im in enumerate(ims):
        cam = rec.cameras[im.camera_id]
        w, h = cam.width, cam.height
        p = list(cam.params)
        if cam.model.name in ("OPENCV",):
            fx, fy, cx, cy = p[:4]; dist = np.array(p[4:8])
        elif cam.model.name in ("PINHOLE",):
            fx, fy, cx, cy = p[:4]; dist = np.zeros(4)
        elif cam.model.name in ("SIMPLE_RADIAL",):
            fx = fy = p[0]; cx, cy = p[1:3]; dist = np.array([p[3], 0, 0, 0])
        else:
            raise ValueError(cam.model.name)
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
        if im.camera_id not in maps:
            maps[im.camera_id] = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_32FC1)
        img = cv2.imread(str(img_root / im.name))
        if img.shape[1] != w or img.shape[0] != h:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        img = cv2.remap(img, *maps[im.camera_id], cv2.INTER_LINEAR)
        s = long_side / max(w, h)
        nw, nh = round(w * s), round(h * s)
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
        Ks = K.copy(); Ks[0] *= nw / w; Ks[1] *= nh / h
        vm = cam_from_world(im)
        if world is not None:   # X_w = s R X + t  ->  [Rc R^T | s tc - Rc R^T t]  (camera coords scaled by s)
            ws, wR, wt = world
            Rc = vm[:3, :3] @ wR.T
            vm = np.eye(4); vm[:3, :3] = Rc; vm[:3, 3] = ws * cam_from_world(im)[:3, 3] - Rc @ wt
        views.append(dict(name=im.name, img=torch.from_numpy(img), K=torch.tensor(Ks, dtype=torch.float32),
                          viewmat=torch.tensor(vm, dtype=torch.float32),
                          test=(holdout > 0 and k % holdout == holdout // 2)))
    return views


def ssim(x, y, ws=11):
    # x,y: [B,3,H,W] in [0,1]
    g = torch.exp(-((torch.arange(ws, device=x.device) - ws // 2) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None]).expand(3, 1, ws, ws)
    mu_x = F.conv2d(x, w, padding=ws // 2, groups=3); mu_y = F.conv2d(y, w, padding=ws // 2, groups=3)
    sxx = F.conv2d(x * x, w, padding=ws // 2, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=ws // 2, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=ws // 2, groups=3) - mu_x * mu_y
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
    return m.mean()


def knn_scale(xyz):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(xyz).query(xyz, k=4)
    return np.sqrt((d[:, 1:] ** 2).mean(1)).clip(1e-4, None)


def save_ply(path, p, sh):
    xyz = p["means"].detach().cpu().numpy()
    n = len(xyz)
    f_dc = p["sh0"].detach().cpu().numpy().reshape(n, -1)
    f_rest = p["shN"].detach().cpu().numpy().transpose(0, 2, 1).reshape(n, -1)
    op = p["opacities"].detach().cpu().numpy()[:, None]
    sc = p["scales"].detach().cpu().numpy(); q = p["quats"].detach().cpu().numpy()
    attrs = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + \
            [f"f_rest_{i}" for i in range(f_rest.shape[1])] + ["opacity"] + \
            [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    data = np.concatenate([xyz, np.zeros_like(xyz), f_dc, f_rest, op, sc, q], 1).astype(np.float32)
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n).encode())
        for a in attrs:
            f.write(f"property float {a}\n".encode())
        f.write(b"end_header\n")
        f.write(data.tobytes())


def save_splat(path, p, min_opacity=0.02):
    """antimatter15 .splat: xyz f32x3, scale f32x3, rgba u8x4, rot u8x4 (sorted by importance)."""
    xyz = p["means"].detach().cpu().numpy().astype(np.float32)
    sc = torch.exp(p["scales"]).detach().cpu().numpy().astype(np.float32)
    op = torch.sigmoid(p["opacities"]).detach().cpu().numpy()
    rgb = (0.5 + C0 * p["sh0"][:, 0]).clamp(0, 1).detach().cpu().numpy()
    q = F.normalize(p["quats"], dim=-1).detach().cpu().numpy()
    keep = op > min_opacity
    order = np.argsort(-(sc.prod(1) * op)[keep])
    xyz, sc, op, rgb, q = [a[keep][order] for a in (xyz, sc, op, rgb, q)]
    rgba = np.concatenate([rgb, op[:, None]], 1)
    buf = np.zeros(len(xyz), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    buf["p"] = xyz; buf["s"] = sc
    buf["c"] = (rgba * 255).round().clip(0, 255)
    buf["r"] = (q * 128 + 128).round().clip(0, 255)
    buf.tofile(path)
    return len(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sfm", default=f"outputs/s13_sfm/{RUN}")
    ap.add_argument("--model", default="", help="sparse sub-dir (default: largest)")
    ap.add_argument("--out", default=RUN)
    ap.add_argument("--long", type=int, default=640, help="training image long side")
    ap.add_argument("--iters", type=int, default=15000)
    ap.add_argument("--sh", type=int, default=1)
    ap.add_argument("--holdout", type=int, default=20)
    ap.add_argument("--max_gs", type=int, default=1_500_000,
                    help="soft cap: above it the growth threshold is raised (pruning / opacity reset keep running)")
    ap.add_argument("--grow_grad2d", type=float, default=0.0002)
    ap.add_argument("--appearance", action="store_true",
                    help="per-training-image affine colour (handles iPhone auto-exposure / white balance changes)")
    ap.add_argument("--absgrad", action="store_true", help="absolute-gradient densification (finer detail)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--world", default=f"outputs/s16_world/{RUN}/world.json", help="'' = keep SfM frame")
    ap.add_argument("--limit", type=int, default=0, help="use ~N evenly spaced views (tests)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    sfm = ROOT / a.sfm
    if a.model:
        mdir = sfm / "sparse" / a.model
    else:
        cands = [d for d in (sfm / "sparse").iterdir() if (d / "images.bin").exists()]
        mdir = max(cands, key=lambda d: pycolmap.Reconstruction(str(d)).num_reg_images())
    rec = pycolmap.Reconstruction(str(mdir))
    out = ROOT / "outputs/s14_3dgs" / a.out
    (out / "renders").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    world, skip = None, ()
    if a.world:
        W = json.load(open(ROOT / a.world))
        world = (W["s"], np.array(W["R"]), np.array(W["t"])); skip = set(W["outlier_images"])
    views = load_views(rec, sfm / "images", a.long, a.holdout, world, skip, a.limit)
    train = [v for v in views if not v["test"]]; test = [v for v in views if v["test"]]
    print(f"model {mdir.name}: {len(views)} views ({len(train)} train / {len(test)} test), "
          f"{rec.num_points3D()} pts, load {time.time()-t0:.0f}s", flush=True)

    pts = rec.points3D
    xyz = np.array([p.xyz for p in pts.values()], np.float32)
    col = np.array([p.color for p in pts.values()], np.float32) / 255.0
    if world is not None:
        xyz = (world[0] * xyz @ world[1].T + world[2]).astype(np.float32)
    centers = np.stack([np.linalg.inv(v["viewmat"].numpy())[:3, 3] for v in views])
    scene_scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)
    # drop SfM points far outside the camera region (badly triangulated / outlier segments)
    lo_, hi_ = centers.min(0) - 3, centers.max(0) + 3
    m_ = np.all((xyz > lo_) & (xyz < hi_), 1); xyz, col = xyz[m_], col[m_]
    n = len(xyz)
    sh_n = (a.sh + 1) ** 2 - 1
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(xyz)),
        "scales": torch.nn.Parameter(torch.log(torch.tensor(knn_scale(xyz), dtype=torch.float32))[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(F.normalize(torch.rand(n, 4), dim=-1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), 0.1))),
        "sh0": torch.nn.Parameter(((torch.tensor(col) - 0.5) / C0)[:, None]),
        "shN": torch.nn.Parameter(torch.zeros(n, sh_n, 3)),
    }).to(dev)
    lrs = dict(means=1.6e-4 * scene_scale, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=2.5e-3 / 20)
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / a.iters))
    strat = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(a.iters * 0.6), reset_every=3000,
                            grow_grad2d=a.grow_grad2d, absgrad=a.absgrad,
                            refine_every=100, verbose=False)
    strat.check_sanity(params, opts)
    for i, v in enumerate(train):
        v["idx"] = i
    app = torch.zeros(len(train), 3, 4, device=dev); app[:, :, :3] = torch.eye(3, device=dev)
    app = torch.nn.Parameter(app)
    app_opt = torch.optim.Adam([app], lr=1e-3)
    state = strat.initialize_state(scene_scale=scene_scale)

    def render(v, sh_deg):
        H, W = v["img"].shape[:2]
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        img, alpha, info = rasterization(params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
                                         torch.sigmoid(params["opacities"]), colors,
                                         v["viewmat"][None].to(dev), v["K"][None].to(dev), W, H,
                                         sh_degree=sh_deg, packed=False, absgrad=a.absgrad)
        return img[0].clamp(0, 1), info

    log = []
    t1 = time.time()
    for step in range(a.iters):
        v = random.choice(train)
        sh_deg = min(a.sh, step // 1000)
        gt = v["img"].to(dev).float() / 255
        pred, info = render(v, sh_deg)
        if a.appearance:
            A = app[v["idx"]]
            pred = (pred @ A[:, :3].T + A[:, 3]).clamp(0, 1)
        strat.step_pre_backward(params, opts, state, step, info)
        l1 = (pred - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        if a.appearance:
            app_opt.step(); app_opt.zero_grad(set_to_none=True)
        sched.step()
        # soft cap: keep pruning + opacity reset, only make growing harder when over budget
        strat.grow_grad2d = a.grow_grad2d * (4.0 if len(params["means"]) >= a.max_gs else 1.0)
        strat.step_post_backward(params, opts, state, step, info, packed=False)
        if step % 500 == 0 or step == a.iters - 1:
            msg = dict(step=step, loss=round(loss.item(), 4), n=len(params["means"]),
                       mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), t=round(time.time() - t1))
            log.append(msg); print(msg, flush=True)

    # evaluation on held-out views
    ps, ss, pa = [], [], []
    with torch.no_grad():
        for i, v in enumerate(test):
            gt = v["img"].to(dev).float() / 255
            pred, _ = render(v, a.sh)
            mse = ((pred - gt) ** 2).mean().item()
            ps.append(-10 * math.log10(max(mse, 1e-10)))
            # colour-aligned PSNR: least-squares affine colour pred->gt (held-out exposure is unknown)
            X = torch.cat([pred.reshape(-1, 3), torch.ones_like(pred.reshape(-1, 3)[:, :1])], 1)
            Ms = torch.linalg.lstsq(X, gt.reshape(-1, 3)).solution
            pa.append(-10 * math.log10(max(((X @ Ms).clamp(0, 1) - gt.reshape(-1, 3)).pow(2).mean().item(), 1e-10)))
            ss.append(ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]).item())
            if i % max(1, len(test) // 12) == 0:
                pair = torch.cat([gt, pred], 1).cpu().numpy()
                cv2.imwrite(str(out / "renders" / (v["name"].replace("/", "__"))),
                            (pair[:, :, ::-1] * 255).astype(np.uint8))
    save_ply(out / "point_cloud.ply", params, a.sh)
    n_splat = save_splat(out / "scene.splat", params)
    per_video = {}
    for v, p in zip(test, ps):
        per_video.setdefault(v["name"].split("/")[0], []).append(p)
    m = dict(world=a.world, sfm_model=str(mdir.relative_to(ROOT)), views=len(views), train=len(train), test=len(test),
             iters=a.iters, long_side=a.long, sh=a.sh, gaussians=len(params["means"]), splat_gaussians=n_splat,
             test_psnr=round(float(np.mean(ps)), 2) if ps else None,
             test_ssim=round(float(np.mean(ss)), 4) if ss else None,
             test_psnr_color_aligned=round(float(np.mean(pa)), 2) if pa else None,
             appearance=a.appearance, absgrad=a.absgrad,
             test_psnr_per_video={k: round(float(np.mean(x)), 2) for k, x in per_video.items()},
             scene_scale=scene_scale, train_s=round(time.time() - t1), log=log)
    json.dump(m, open(out / "metrics.json", "w"), indent=1)
    print({k: m[k] for k in ("gaussians", "test_psnr", "test_psnr_color_aligned", "test_ssim", "test_psnr_per_video", "train_s")}, flush=True)


if __name__ == "__main__":
    main()
