#!/usr/bin/env python3
"""Train a small lane head on frozen DINOv2 patch features, then predict with it.

Training signal: the label-free pseudo-masks from dino_lines.py (0 other, 1 yellow, 2 white,
one value per 14x14 patch). The head is a few convolutions on top of the frozen backbone, so
it sees neighbouring patches (context closes gaps, removes stray patches).

Lighting and speed robustness come from augmentation. Every step the same frame is shown in
two differently degraded versions (exposure, gamma, contrast, colour cast, uneven shadows,
noise, motion blur). Both must match the pseudo-mask, and their predictions must agree with
each other (consistency loss). Frames are also mirrored left-right (the inverse sessions are
mirror images of the normal ones).

Hand labels (data/gt) are used only to report scores, never for training. The last epoch is
kept, so the score is not tuned on those frames.

  python src/train_head.py train   --frames dataset/train --masks data/dino_lines/masks \
        --kmeans data/dino --out data/head
  python src/train_head.py predict --head data/head/head.pt --frames dataset/test \
        --out data/head_test/masks
  python src/eval_masks.py --gt data/gt --pred data/head_test/masks --pred-kind patch --roi-top 0.4
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

import eval_masks as em
import lane_common as lc

NUM_CLASSES = 3


def list_sessions(root):
    return sorted(d for d in Path(root).iterdir() if d.is_dir())


# ---------------------------------------------------------------- model
def build_head(in_ch, hidden=128):
    import torch.nn as nn

    def block(i, o, d):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d, bias=False),
                             nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    return nn.Sequential(
        nn.Conv2d(in_ch, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
        block(hidden, hidden, 1), block(hidden, hidden, 2),
        nn.Conv2d(hidden, NUM_CLASSES, 1))


# ---------------------------------------------------------------- augmentation
def photometric(img, rng):
    """Random lighting / sensor / motion degradation of a BGR uint8 image."""
    x = img.astype(np.float32) / 255.0
    x = x ** float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))        # gamma
    x = x * rng.uniform(0.35, 1.5)                                        # exposure
    m = x.mean()
    x = (x - m) * rng.uniform(0.7, 1.3) + m                               # contrast
    x = x * rng.uniform(0.88, 1.12, size=3).astype(np.float32)            # colour cast
    if rng.random() < 0.5:                                                # uneven light / shadow
        h, w = x.shape[:2]
        ang = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = (xx / w - 0.5) * np.cos(ang) + (yy / h - 0.5) * np.sin(ang)
        t = (t - t.min()) / (t.max() - t.min() + 1e-6)
        x = x * (1.0 - rng.uniform(0.2, 0.7) * t)[..., None]
    if rng.random() < 0.3:                                                # motion blur
        k = int(rng.integers(3, 12))
        kern = np.zeros((k, k), np.float32)
        kern[k // 2, :] = 1.0 / k
        x = cv2.filter2D(x, -1, kern if rng.random() < 0.5 else kern.T)
    x = x + rng.normal(0, rng.uniform(0, 0.03), x.shape).astype(np.float32)   # sensor noise
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------- data
def load_training_set(frames, masks, roi_top, width, per_session):
    crops, grids, names = [], [], []
    for sd in list_sessions(masks):
        files = sorted((masks / sd.name).glob("*.png"))
        if per_session > 0 and len(files) > per_session:
            files = [files[i] for i in np.linspace(0, len(files) - 1, per_session).round().astype(int)]
        for mp in files:
            fp = frames / sd.name / mp.name
            img = cv2.imread(str(fp))
            grid = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if img is None or grid is None:
                continue
            crop = lc.crop_resize(img, roi_top, width)
            if grid.shape != (crop.shape[0] // lc.PATCH, crop.shape[1] // lc.PATCH):
                raise SystemExit(f"{mp}: mask grid {grid.shape} does not match the frame at this --width "
                                 f"({crop.shape[0] // lc.PATCH}x{crop.shape[1] // lc.PATCH}). "
                                 "Use the same width as the dino_lines.py run.")
            crops.append(crop)
            grids.append(grid)
            names.append(f"{sd.name}/{mp.name}")
    if not crops:
        raise SystemExit(f"No (frame, mask) pairs found for {frames} and {masks}")
    return crops, grids, names


def class_weights(grids):
    counts = np.bincount(np.concatenate([g.ravel() for g in grids]), minlength=NUM_CLASSES).astype(np.float64)
    w = (counts.sum() / (NUM_CLASSES * np.maximum(counts, 1))) ** 0.5
    return w / w[0]


@np.errstate(all="ignore")
def predict_grids(extractor, head, crops, batch=16, gate=None):
    """Patch masks (gh, gw) uint8 for a list of preprocessed crops, in input order.

    gate = (centers (K, C) float32 array, cluster id): predictions are kept only on patches that the
    DINOv2 k-means (dino_cluster.py) assigns to that line cluster; everything else becomes 0."""
    import torch
    out = [None] * len(crops)
    groups = {}
    for i, c in enumerate(crops):
        groups.setdefault(c.shape[:2], []).append(i)
    head.eval()
    for idxs in groups.values():
        for b in range(0, len(idxs), batch):
            sel = idxs[b:b + batch]
            feats = extractor.torch_features(lc.to_model_input([crops[i] for i in sel]))
            with torch.no_grad():
                pred = head(feats).argmax(1)
                if gate is not None:
                    n_, c_, h_, w_ = feats.shape
                    x = feats.permute(0, 2, 3, 1).reshape(-1, c_)
                    x = x / (x.norm(dim=1, keepdim=True) + 1e-6)
                    cen = torch.as_tensor(gate[0], dtype=x.dtype, device=x.device)
                    d = (x ** 2).sum(1, keepdim=True) - 2 * x @ cen.T + (cen ** 2).sum(1)[None]
                    pred = pred * (d.argmin(1).reshape(n_, h_, w_) == gate[1])
                pred = pred.cpu().numpy().astype(np.uint8)
            for j, i in enumerate(sel):
                out[i] = pred[j]
    return out


def score_on_gt(extractor, head, gt_dir, frames_dir, roi_top, width, tol_frac=0.025):
    """Pooled tolerant (precision, recall, F1) for yellow and white on the hand-labelled frames."""
    items = []
    for gp in sorted(gt_dir.glob("*/*.png")):
        img = cv2.imread(str(frames_dir / gp.parent.name / gp.name))
        gt = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
        if img is not None and gt is not None:
            items.append((gt, lc.crop_resize(img, roi_top, width)))
    if not items:
        return None
    grids = predict_grids(extractor, head, [c for _, c in items])
    res = {}
    for cls in (1, 2):
        tot = [0, 0, 0, 0]
        for (gt, _), grid in zip(items, grids):
            full = em.to_full(grid, gt.shape, "patch", roi_top)
            c = em.tolerant_counts(full == cls, gt == cls, tol_frac * gt.shape[1])
            tot = [a + b for a, b in zip(tot, c)]
        res[cls] = em.prf(tot)
    return res


# ---------------------------------------------------------------- train
def cmd_train(args):
    import torch
    import torch.nn.functional as F

    run = json.loads((args.kmeans / "run.json").read_text())
    roi_top = run["roi_top"]
    width = args.width or run["width"]
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    crops, grids, names = load_training_set(args.frames, args.masks, roi_top, width, args.per_session)
    print(f"{len(crops)} training frames, mask grid {grids[0].shape}")
    cw = class_weights(grids)
    print("class weights (other, yellow, white):", np.round(cw, 2))

    extractor = lc.Dinov2Extractor(run["model"])
    dev = extractor.device
    in_ch = extractor.torch_features(lc.to_model_input(crops[:1])).shape[1]
    head = build_head(in_ch, args.hidden).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(crops) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)
    w_t = torch.tensor(cw, dtype=torch.float32, device=dev)
    log = []

    def kl(p_target, logit):
        """KL(p_target || softmax(logit)), averaged over patches."""
        logp = F.log_softmax(logit, 1)
        return (p_target * (torch.log(p_target + 1e-8) - logp)).sum(1).mean()

    for epoch in range(1, args.epochs + 1):
        head.train()
        order = rng.permutation(len(crops))
        t0, tot_ce, tot_cons = time.time(), 0.0, 0.0
        for s in range(steps_per_epoch):
            idx = order[s * args.batch:(s + 1) * args.batch]
            imgs, labs = [], []
            for i in idx:
                im, g = crops[i], grids[i]
                if rng.random() < 0.5:
                    im, g = im[:, ::-1], g[:, ::-1]
                imgs.append(np.ascontiguousarray(im))
                labs.append(np.ascontiguousarray(g))
            va = lc.to_model_input([photometric(im, rng) for im in imgs])
            vb = lc.to_model_input([photometric(im, rng) for im in imgs])
            la = head(extractor.torch_features(va))
            lb = head(extractor.torch_features(vb))
            y = torch.from_numpy(np.stack(labs)).long().to(dev)
            ce = 0.5 * (F.cross_entropy(la, y, weight=w_t, label_smoothing=0.1) +
                        F.cross_entropy(lb, y, weight=w_t, label_smoothing=0.1))
            cons = 0.5 * (kl(F.softmax(la, 1).detach(), lb) + kl(F.softmax(lb, 1).detach(), la))
            loss = ce + args.consistency * cons
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_ce += ce.item()
            tot_cons += cons.item()
        row = {"epoch": epoch, "ce": tot_ce / steps_per_epoch, "consistency": tot_cons / steps_per_epoch,
               "seconds": time.time() - t0}
        msg = f"epoch {epoch:>3}/{args.epochs}  ce {row['ce']:.4f}  cons {row['consistency']:.4f}  {row['seconds']:.0f}s"
        if args.gt and args.eval_frames and (epoch % args.eval_every == 0 or epoch == args.epochs):
            sc = score_on_gt(extractor, head, args.gt, args.eval_frames, roi_top, width)
            if sc:
                row.update({"f1_yellow": sc[1][2], "f1_white": sc[2][2]})
                msg += f"  | hand-label F1 yellow {sc[1][2]:.3f} white {sc[2][2]:.3f}"
        print(msg)
        log.append(row)

    torch.save({"state": head.state_dict(),
                "cfg": {"model": run["model"], "roi_top": roi_top, "width": width,
                        "in_ch": in_ch, "hidden": args.hidden}}, args.out / "head.pt")
    (args.out / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"Saved {args.out / 'head.pt'} (last epoch). Now run: predict, then eval_masks.py")


# ---------------------------------------------------------------- predict
def load_head(path):
    import torch
    ck = torch.load(path, map_location="cpu")
    cfg = ck["cfg"]
    extractor = lc.Dinov2Extractor(cfg["model"])
    head = build_head(cfg["in_ch"], cfg["hidden"]).to(extractor.device)
    head.load_state_dict(ck["state"])
    head.eval()
    return extractor, head, cfg


def cmd_predict(args):
    extractor, head, cfg = load_head(args.head)
    gate = None
    if args.gate_kmeans is not None:
        gate = (np.load(args.gate_kmeans / "kmeans.npz")["centers"].astype(np.float32), args.gate_cluster)
        print(f"gating: keep predictions only where DINOv2 cluster {args.gate_cluster} says line")
    n, t_total = 0, 0.0
    for sd in list_sessions(args.frames):
        files = sorted(sd.glob("*.png"))
        out_dir = args.out / sd.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for b in range(0, len(files), args.batch):
            chunk = files[b:b + args.batch]
            loaded = [(f, cv2.imread(str(f))) for f in chunk]
            loaded = [(f, im) for f, im in loaded if im is not None]
            if not loaded:
                continue
            crops = [lc.crop_resize(im, cfg["roi_top"], cfg["width"]) for _, im in loaded]
            t0 = time.time()
            grids = predict_grids(extractor, head, crops, args.batch, gate)
            t_total += time.time() - t0
            n += len(grids)
            for (f, _), g in zip(loaded, grids):
                if args.layout:
                    g = lc.apply_layout(g, "right" if "inverse" in sd.name else "left")
                cv2.imwrite(str(out_dir / f.name), g)
        print(f"[{sd.name}] done")
    print(f"{n} frames, {1000 * t_total / max(n, 1):.1f} ms/frame (batched, includes backbone). Masks in {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--frames", type=Path, default=Path("dataset/train"))
    t.add_argument("--masks", type=Path, default=Path("data/dino_lines/masks"))
    t.add_argument("--kmeans", type=Path, default=Path("data/dino"), help="folder with run.json from dino_cluster.py")
    t.add_argument("--out", type=Path, default=Path("data/head"))
    t.add_argument("--width", type=int, default=0, help="0 = same as the dino_lines run")
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--consistency", type=float, default=1.0)
    t.add_argument("--per-session", type=int, default=0, help="limit frames per session (0 = all)")
    t.add_argument("--gt", type=Path, default=Path("data/gt"), help="hand labels, used only for the printed score")
    t.add_argument("--eval-frames", type=Path, default=Path("dataset/test"))
    t.add_argument("--eval-every", type=int, default=3)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(fn=cmd_train)

    q = sub.add_parser("predict")
    q.add_argument("--head", type=Path, default=Path("data/head/head.pt"))
    q.add_argument("--frames", type=Path, default=Path("dataset/test"))
    q.add_argument("--out", type=Path, default=Path("data/head_test/masks"))
    q.add_argument("--batch", type=int, default=16)
    q.add_argument("--gate-kmeans", type=Path, default=None,
                   help="folder with kmeans.npz from dino_cluster.py: keep predictions only on DINOv2 line-cluster patches")
    q.add_argument("--gate-cluster", type=int, default=4, help="line cluster id for --gate-kmeans")
    q.add_argument("--layout", action="store_true",
                   help="apply the track-layout rule; the side comes from the session name (inverse = yellow right)")
    q.set_defaults(fn=cmd_predict)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
