#!/usr/bin/env python3
"""Turn the DINOv2 "line" cluster into coarse yellow / white lane masks, without labels.

Reads kmeans.npz and run.json written by dino_cluster.py. Patches assigned to the line
cluster are split into sub-clusters by a second k-means on their DINOv2 features. With
two sub-clusters, the more saturated one is named "yellow" and the other "white"; the
colour statistics only name the clusters, they never label pixels. Each connected blob is
then given one colour by majority vote, small gaps are bridged and small blobs removed.

Masks are saved at patch resolution (0 = other, 1 = yellow, 2 = white), ready for
training a small head on frozen DINOv2 features.

Outputs (in --out):
  masks/<session>/<frame>.png   patch-resolution masks
  preview/<session>.png         image | yellow/white patches | overlay
  overview.png                  first frame of every session
  lines_by_session.csv          share of frames where both lines were found

Example:
    python src/dino_lines.py --frames dataset/train --kmeans data/dino \
        --line-cluster 4 --out data/dino_lines
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

import lane_common as lc
from dino_cluster import l2, list_sessions, sample_files

YELLOW_BGR, WHITE_BGR = (0, 255, 255), (255, 255, 255)


def assign(feat, centers):
    """Nearest k-means centre for every patch. feat: (gh, gw, C) -> (gh, gw)."""
    gh, gw, C = feat.shape
    x = feat.reshape(-1, C).astype(np.float32)
    d = (x ** 2).sum(1, keepdims=True) - 2 * x @ centers.T + (centers ** 2).sum(1)[None]
    return d.argmin(1).reshape(gh, gw)


def patch_sv(crop, gh, gw):
    """Per 14x14 patch: mean saturation, mean value and the colour shares of blue, green, red
    (each share minus 1/3, so a grey patch is 0) -> (gh, gw, 5)."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[: gh * lc.PATCH, : gw * lc.PATCH].astype(np.float32)
    sv = hsv.reshape(gh, lc.PATCH, gw, lc.PATCH, 3).mean(axis=(1, 3))[..., 1:]
    bgr = crop[: gh * lc.PATCH, : gw * lc.PATCH].astype(np.float32)
    mean = bgr.reshape(gh, lc.PATCH, gw, lc.PATCH, 3).mean(axis=(1, 3))
    share = mean / (mean.sum(axis=-1, keepdims=True) + 1e-6) - 1.0 / 3.0
    return np.concatenate([sv, share], axis=-1)


def drop_small(mask, min_patches):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_patches]
    return np.isin(lab, keep)


def clean_grid(grid, purity, close, min_patches):
    """Clean a patch mask (0 other, 1 yellow, 2 white).

    1. Blob vote: every connected blob takes the colour of its majority, unless the
       two colours are too evenly mixed (two lines touching), in which case it is kept.
    2. Gap bridging: a closing of size `close` joins dashes of the same colour.
    3. Blobs smaller than `min_patches` are removed.
    """
    out = grid.copy()
    n, lab = cv2.connectedComponents((grid > 0).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        m = lab == i
        ny, nw = int((grid[m] == 1).sum()), int((grid[m] == 2).sum())
        if max(ny, nw) / (ny + nw) >= purity:
            out[m] = 1 if ny >= nw else 2
    if close > 1:
        k = np.ones((close, close), np.uint8)
        for cls in (1, 2):
            closed = cv2.morphologyEx((out == cls).astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
            out[closed & (out == 0)] = cls
    for cls in (1, 2):
        keep = drop_small(out == cls, min_patches)
        out[(out == cls) & ~keep] = 0
    return out


def session_sides(recs, band=6):
    """Per session: is the yellow line on the left or the right of the white one?

    Decided from the masks themselves: in the lowest rows, the side where most frames have the
    yellow patches. No session names, no labels."""
    votes = {}
    for r in recs:
        g = r["grid"]
        low = g[max(0, g.shape[0] - band):]
        y, w = np.nonzero(low == 1)[1], np.nonzero(low == 2)[1]
        if y.size >= 2 and w.size >= 2:
            votes.setdefault(r["session"], []).append(y.mean() < w.mean())
    return {s: ("left" if np.mean(v) >= 0.5 else "right") for s, v in votes.items()}


def render(crop, grid):
    h, w = crop.shape[:2]
    cmap = np.full(grid.shape + (3,), 40, np.uint8)
    cmap[grid == 1] = YELLOW_BGR
    cmap[grid == 2] = WHITE_BGR
    cmap = cv2.resize(cmap, (w, h), interpolation=cv2.INTER_NEAREST)
    return np.hstack([crop, cmap, cv2.addWeighted(crop, 0.5, cmap, 0.5, 0)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=Path, default=Path("dataset/train"))
    p.add_argument("--kmeans", type=Path, default=Path("data/dino"), help="folder written by dino_cluster.py")
    p.add_argument("--out", type=Path, default=Path("data/dino_lines"))
    p.add_argument("--line-cluster", type=int, required=True, help="cluster id that follows the lane lines")
    p.add_argument("--sub-k", type=int, default=2, help="sub-clusters inside the line cluster")
    p.add_argument("--colour-weight", type=float, default=0.0,
                   help="weight of the patch colour shares next to the DINOv2 features in the yellow/white "
                        "split (0 = features only; try 3 to 6)")
    p.add_argument("--yellow-sub", type=int, default=None, help="override: sub-cluster id that is yellow")
    p.add_argument("--white-sub", type=int, default=None, help="override: sub-cluster id that is white")
    p.add_argument("--layout-fix", action="store_true",
                   help="correct yellow/white swaps with the track layout (yellow on one side of the lane, "
                        "found per session from the masks)")
    p.add_argument("--min-patches", type=int, default=3, help="drop blobs smaller than this many patches")
    p.add_argument("--vote-purity", type=float, default=0.65,
                   help="a blob takes its majority colour when at least this share of its patches agree")
    p.add_argument("--close", type=int, default=3, help="gap-bridging size in patches (1 = off)")
    p.add_argument("--per-session", type=int, default=0, help="frames per session (0 = all)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--preview", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run = json.loads((args.kmeans / "run.json").read_text())
    centers = np.load(args.kmeans / "kmeans.npz")["centers"].astype(np.float32)
    roi_top, width = run["roi_top"], run["width"]
    sessions = list_sessions(args.frames)
    if not sessions:
        raise SystemExit(f"No session folders in {args.frames}")
    for d in ("masks", "preview"):
        (args.out / d).mkdir(parents=True, exist_ok=True)

    extractor = lc.Dinov2Extractor(run["model"])

    # 1. line patches of every frame
    recs = []
    for sd in sessions:
        all_files = sorted(sd.glob("*.png"))
        files = sample_files(all_files, args.per_session) if args.per_session > 0 else all_files
        n0 = len(recs)
        for b in range(0, len(files), args.batch):
            chunk = files[b:b + args.batch]
            loaded = [(f, cv2.imread(str(f))) for f in chunk]
            loaded = [(f, im) for f, im in loaded if im is not None]
            if not loaded:
                continue
            crops = [lc.crop_resize(im, roi_top, width) for _, im in loaded]
            for (f, _), crop, ft in zip(loaded, crops, lc.featurize(extractor, crops)):
                ft = l2(ft)
                gh, gw = ft.shape[:2]
                ys, xs = np.nonzero(assign(ft, centers) == args.line_cluster)
                recs.append({"session": sd.name, "path": f, "shape": (gh, gw), "ys": ys, "xs": xs,
                             "feat": ft[ys, xs].astype(np.float16), "sv": patch_sv(crop, gh, gw)[ys, xs]})  # (n, 5): sat, val, 3 colour shares
        print(f"[{sd.name}] {len(recs) - n0} frames")

    # 2. split the line patches into yellow / white sub-clusters
    X = np.concatenate([r["feat"] for r in recs]).astype(np.float32)
    SV = np.concatenate([r["sv"] for r in recs])
    if args.colour_weight > 0:
        X = np.concatenate([X, args.colour_weight * SV[:, 2:]], axis=1)
    if len(X) < max(args.sub_k, 2):
        raise SystemExit("Too few line patches. Check --line-cluster against dino_cluster's overview.png")
    sub = KMeans(n_clusters=args.sub_k, n_init=5, random_state=args.seed).fit(X)
    print(f"\n{len(X)} line patches, split into {args.sub_k} sub-clusters")
    mean_s = []
    for s in range(args.sub_k):
        m = sub.labels_ == s
        mean_s.append(float(SV[m, 0].mean()))
        print(f"  sub {s}: {100 * m.mean():5.1f}% of line patches | mean saturation {SV[m, 0].mean():6.1f} | "
              f"mean value {SV[m, 1].mean():6.1f}")
    if args.yellow_sub is not None and args.white_sub is not None:
        yellow, white = args.yellow_sub, args.white_sub
    elif args.sub_k == 2:
        yellow = int(np.argmax(mean_s))
        white = 1 - yellow
    else:
        raise SystemExit("With --sub-k other than 2, pass --yellow-sub and --white-sub (see the statistics above)")
    print(f"  -> yellow = sub {yellow} (higher saturation), white = sub {white}")

    # 3. masks
    stats = {sd.name: {"frames": 0, "both": 0, "yellow": 0, "white": 0} for sd in sessions}
    off = 0
    for r in recs:
        n = len(r["xs"])
        lab = sub.labels_[off:off + n]
        off += n
        grid = np.zeros(r["shape"], np.uint8)
        grid[r["ys"], r["xs"]] = np.where(lab == yellow, 1, np.where(lab == white, 2, 0))
        grid = clean_grid(grid, args.vote_purity, args.close, args.min_patches)
        r["grid"] = grid

    if args.layout_fix:
        sides = session_sides(recs)
        print("\nyellow side found per session:", {k.replace("tb3_autorace_", ""): v for k, v in sides.items()})
        for r in recs:
            if r["session"] in sides:
                r["grid"] = lc.apply_layout(r["grid"], sides[r["session"]], reach=6)

    for r in recs:
        grid = r["grid"]
        out_dir = args.out / "masks" / r["session"]
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / (r["path"].stem + ".png")), grid)
        st = stats[r["session"]]
        st["frames"] += 1
        st["yellow"] += int((grid == 1).sum())
        st["white"] += int((grid == 2).sum())
        st["both"] += int((grid == 1).any() and (grid == 2).any())

    with open(args.out / "lines_by_session.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "frames", "both_lines_pct", "yellow_patches_per_frame", "white_patches_per_frame"])
        print(f"\n{'session':<48}{'frames':>7}{'both lines':>12}{'yellow/frame':>14}{'white/frame':>13}")
        for name, st in stats.items():
            if not st["frames"]:
                continue
            nf = st["frames"]
            row = [name, nf, 100 * st["both"] / nf, st["yellow"] / nf, st["white"] / nf]
            w.writerow([row[0], row[1]] + [f"{v:.1f}" for v in row[2:]])
            print(f"{name:<48}{nf:>7}{row[2]:>11.0f}%{row[3]:>14.1f}{row[4]:>13.1f}")

    # 4. previews
    tiles = []
    for sd in sessions:
        srecs = [r for r in recs if r["session"] == sd.name]
        if not srecs:
            continue
        pick = [srecs[i] for i in np.linspace(0, len(srecs) - 1, min(args.preview, len(srecs))).round().astype(int)]
        rows = [render(lc.crop_resize(cv2.imread(str(r["path"])), roi_top, width), r["grid"]) for r in pick]
        cv2.imwrite(str(args.out / "preview" / f"{sd.name}.png"), np.vstack(rows))
        tile = rows[0][:, : rows[0].shape[1] * 2 // 3]
        cv2.putText(tile, sd.name[-34:], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(tile, sd.name[-34:], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    th, tw = max(t.shape[0] for t in tiles), max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, tw - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(args.out / "overview.png"),
                np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
    print(f"\nMasks in {args.out / 'masks'}. Check {args.out / 'overview.png'}: "
          "yellow patches should sit on the yellow line and white on the white line.")


if __name__ == "__main__":
    main()