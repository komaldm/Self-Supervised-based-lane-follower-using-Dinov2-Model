#!/usr/bin/env python3
"""Label-free look at frozen DINOv2 patch features across lighting conditions.

Patch features from all sessions are clustered together with k-means. If DINOv2 is
robust to lighting, the same clusters (floor, yellow line, white line, ...) appear in
the bright and the dark sessions alike. Nothing is annotated.

Outputs (in --out):
  overview.png            one frame per session: image | cluster map
  preview/<session>.png   a few frames per session: image | clusters | overlay
  cluster_by_session.csv  share of patches per cluster in every session
  kmeans.npz, run.json    centroids and settings for the next stage

Example:
    python src/dino_cluster.py --frames dataset/train --out data/dino --k 8
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

import lane_common as lc


def list_sessions(root):
    return sorted(d for d in Path(root).iterdir() if d.is_dir())


def sample_files(files, n):
    """n files spread evenly over the sequence."""
    if len(files) <= n:
        return files
    idx = np.linspace(0, len(files) - 1, n).round().astype(int)
    return [files[i] for i in idx]


def l2(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)


def make_palette(k):
    hsv = np.zeros((k, 1, 3), np.uint8)
    hsv[:, 0, 0] = (np.arange(k) * 180 // k)
    hsv[:, 0, 1] = 220
    hsv[:, 0, 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[:, 0, :]


def cluster_map(labels, palette, size):
    cmap = palette[labels].astype(np.uint8)
    return cv2.resize(cmap, size, interpolation=cv2.INTER_NEAREST)


def legend(width, palette, height=28):
    strip = np.full((height, width, 3), 255, np.uint8)
    box = width // len(palette)
    for i, c in enumerate(palette):
        cv2.rectangle(strip, (i * box, 0), ((i + 1) * box - 1, height - 1), tuple(int(v) for v in c), -1)
        cv2.putText(strip, str(i), (i * box + 4, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
    return strip


def render_row(crop, labels, palette):
    h, w = crop.shape[:2]
    cmap = cluster_map(labels, palette, (w, h))
    blend = cv2.addWeighted(crop, 0.5, cmap, 0.5, 0)
    return np.hstack([crop, cmap, blend])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=Path, default=Path("dataset/train"), help="folder with one subfolder per session")
    p.add_argument("--out", type=Path, default=Path("data/dino"))
    p.add_argument("--model", default="facebook/dinov2-small")
    p.add_argument("--roi-top", type=float, default=0.4, help="fraction of the frame height cropped at the top")
    p.add_argument("--width", type=int, default=560, help="input width, multiple of 14 (larger = finer lines)")
    p.add_argument("--k", type=int, default=8, help="number of clusters")
    p.add_argument("--per-session", type=int, default=40, help="frames per session used for clustering")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--preview", type=int, default=3, help="preview frames per session")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    sessions = list_sessions(args.frames)
    if not sessions:
        raise SystemExit(f"No session folders in {args.frames}")
    (args.out / "preview").mkdir(parents=True, exist_ok=True)

    extractor = lc.Dinov2Extractor(args.model)
    rng = np.random.default_rng(args.seed)

    # 1. patch features
    recs = []
    for sd in sessions:
        files = sample_files(sorted(sd.glob("*.png")), args.per_session)
        n0 = len(recs)
        for b in range(0, len(files), args.batch):
            chunk = files[b:b + args.batch]
            loaded = [(f, cv2.imread(str(f))) for f in chunk]
            loaded = [(f, im) for f, im in loaded if im is not None]
            if not loaded:
                continue
            imgs = [lc.crop_resize(im, args.roi_top, args.width) for _, im in loaded]
            for (f, _), ft in zip(loaded, lc.featurize(extractor, imgs)):
                recs.append({"session": sd.name, "path": f, "feat": l2(ft).astype(np.float16)})
        print(f"[{sd.name}] {len(recs) - n0} frames featurised")
    if not recs:
        raise SystemExit("No frames could be read")
    C = recs[0]["feat"].shape[-1]

    # 2. k-means on the patches of all sessions together
    km = MiniBatchKMeans(n_clusters=args.k, batch_size=4096, random_state=args.seed)
    for _ in range(args.epochs):
        order = rng.permutation(len(recs))
        for s in range(0, len(order), 8):
            batch = np.concatenate([recs[i]["feat"].reshape(-1, C) for i in order[s:s + 8]]).astype(np.float32)
            km.partial_fit(batch)
    for r in recs:
        gh, gw = r["feat"].shape[:2]
        r["lab"] = km.predict(r["feat"].reshape(-1, C).astype(np.float32)).reshape(gh, gw)

    # 3. share of every cluster per session
    names = [sd.name for sd in sessions]
    share = np.zeros((len(names), args.k))
    for r in recs:
        share[names.index(r["session"])] += np.bincount(r["lab"].ravel(), minlength=args.k)
    share /= np.maximum(share.sum(axis=1, keepdims=True), 1)
    with open(args.out / "cluster_by_session.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session"] + [f"c{i}" for i in range(args.k)])
        for n, row in zip(names, share):
            w.writerow([n] + [f"{v:.4f}" for v in row])
    print("\nShare of patches per cluster (%) across sessions")
    print(f"{'cluster':>8} {'mean':>7} {'min':>7} {'max':>7}")
    for c in range(args.k):
        print(f"{c:>8} {100 * share[:, c].mean():7.1f} {100 * share[:, c].min():7.1f} {100 * share[:, c].max():7.1f}")
    print("A cluster whose share is similar in every session is stable under lighting changes.")

    # 4. previews
    palette = make_palette(args.k)
    tiles = []
    for sd in sessions:
        srecs = [r for r in recs if r["session"] == sd.name]
        if not srecs:
            continue
        pick = [srecs[i] for i in np.linspace(0, len(srecs) - 1, min(args.preview, len(srecs))).round().astype(int)]
        rows = []
        for r in pick:
            crop = lc.crop_resize(cv2.imread(str(r["path"])), args.roi_top, args.width)
            rows.append(render_row(crop, r["lab"], palette))
        sheet = np.vstack(rows + [legend(rows[0].shape[1], palette)])
        cv2.imwrite(str(args.out / "preview" / f"{sd.name}.png"), sheet)

        crop = lc.crop_resize(cv2.imread(str(pick[0]["path"])), args.roi_top, args.width)
        tile = np.hstack([crop, cluster_map(pick[0]["lab"], palette, crop.shape[1::-1])])
        cv2.putText(tile, sd.name[-34:], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(tile, sd.name[-34:], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    th, tw = max(t.shape[0] for t in tiles), max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, tw - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(str(args.out / "overview.png"), np.vstack([grid, legend(grid.shape[1], palette)]))

    np.savez(args.out / "kmeans.npz", centers=km.cluster_centers_)
    (args.out / "run.json").write_text(json.dumps(
        {"model": args.model, "roi_top": args.roi_top, "width": args.width, "k": args.k,
         "frames": str(args.frames)}, indent=2))
    print(f"\nLook at {args.out / 'overview.png'} first, then {args.out / 'preview'}")


if __name__ == "__main__":
    main()
