#!/usr/bin/env python3
"""Teacher masks: DINOv2 says WHERE the lines are, colour says WHICH colour, per pixel.

1. DINOv2 line cluster (from dino_cluster.py) -> region where the lane lines are (robust to light).
2. Inside that region only, per frame and per pixel, in Lab colour after CLAHE:
   yellow = pixels whose b* is clearly above the rest (adaptive Otsu threshold, so it follows the light),
   white  = bright thin structures (top-hat of L) that are not yellow.
   A colour is only accepted if its group is clearly separated from the rest of the region,
   so a frame without a yellow line does not produce one.
No hand labels. The masks are at the resolution of the resized crop (not 14 px blocks) and are meant
as TRAINING targets for the DINOv2 head; the colour rules are not part of the final detector.

Example:
    python src/teacher_masks.py --frames dataset/test --kmeans data/dino --line-cluster 4 --out data/teacher_test
    python src/eval_masks.py --gt data/gt --pred data/teacher_test/masks --pred-kind patch --roi-top 0.4
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import lane_common as lc

YELLOW_BGR, WHITE_BGR = (0, 255, 255), (255, 255, 255)


def list_sessions(root):
    return sorted(d for d in Path(root).iterdir() if d.is_dir())


def otsu(values):
    """Otsu threshold of a 1-D uint8 array -> (threshold, mean below, mean above)."""
    thr, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lo, hi = values[values <= thr], values[values > thr]
    if lo.size == 0 or hi.size == 0:
        return thr, 0.0, 0.0
    return thr, float(lo.mean()), float(hi.mean())


def drop_small(mask, min_pixels):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_pixels]
    return np.isin(lab, keep)


def teacher(crop, line_grid, dilate=1, yellow_gap=18, white_gap=25, min_pixels=12, yellow_frac=0.4):
    """crop: BGR image; line_grid: (gh, gw) bool, DINOv2 line cluster. Returns uint8 mask (0, 1, 2).

    yellow_frac: yellow threshold as a fraction of the distance between the "rest" and the "yellow"
    group of b* values (0.5 = Otsu-like; lower keeps more of the line edges and the thin far part).
    A bright blob is white only if it is also clearly colourless, so yellow the first step missed
    is not turned into white."""
    h, w = crop.shape[:2]
    region = cv2.resize(line_grid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if dilate > 0:
        k = np.ones((2 * dilate * lc.PATCH + 1,) * 2, np.uint8)
        region = cv2.dilate(region, k)
    region = region.astype(bool)
    out = np.zeros((h, w), np.uint8)
    if region.sum() < 100:
        return out

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    L = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[..., 0])
    b = lab[..., 2].astype(np.float32)
    tophat = cv2.subtract(L, cv2.morphologyEx(L, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))))

    _, lo, hi = otsu(lab[..., 2][region])
    yellow_found = hi - lo >= yellow_gap
    yellow = np.zeros((h, w), bool)
    if yellow_found:
        yellow = drop_small(region & (b > lo + yellow_frac * (hi - lo)), min_pixels)

    near_yellow = cv2.dilate(yellow.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    rest = region & ~near_yellow
    white = np.zeros((h, w), bool)
    if rest.sum() >= 100:
        thr_w, lo_w, hi_w = otsu(tophat[rest])
        if hi_w - lo_w >= white_gap:
            cand = drop_small(rest & (tophat > thr_w), min_pixels)
            n, lab_cc = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                comp = lab_cc == i
                if yellow_found and b[comp].mean() > lo + 0.5 * yellow_frac * (hi - lo):
                    yellow |= comp                      # bright but yellowish: it is the yellow line
                else:
                    white |= comp
    out[white] = 2
    out[yellow] = 1
    return out


def render(crop, mask):
    cmap = np.full(crop.shape, 40, np.uint8)
    cmap[mask == 1] = YELLOW_BGR
    cmap[mask == 2] = WHITE_BGR
    return np.hstack([crop, cmap, cv2.addWeighted(crop, 0.5, cmap, 0.5, 0)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=Path, default=Path("dataset/test"))
    p.add_argument("--kmeans", type=Path, default=Path("data/dino"))
    p.add_argument("--line-cluster", type=int, required=True)
    p.add_argument("--out", type=Path, default=Path("data/teacher"))
    p.add_argument("--dilate", type=int, default=1, help="grow the DINOv2 line region by this many patches")
    p.add_argument("--yellow-gap", type=float, default=18, help="min b* difference between yellow and the rest")
    p.add_argument("--white-gap", type=float, default=25, help="min top-hat brightness difference for white")
    p.add_argument("--yellow-frac", type=float, default=0.4,
                   help="yellow threshold, fraction of the b* distance rest->yellow (lower = more yellow)")
    p.add_argument("--min-pixels", type=int, default=12)
    p.add_argument("--per-session", type=int, default=0, help="frames per session (0 = all)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--preview", type=int, default=3)
    args = p.parse_args()

    run = json.loads((args.kmeans / "run.json").read_text())
    centers = np.load(args.kmeans / "kmeans.npz")["centers"].astype(np.float32)
    roi_top, width = run["roi_top"], run["width"]
    extractor = lc.Dinov2Extractor(run["model"])
    (args.out / "masks").mkdir(parents=True, exist_ok=True)
    (args.out / "preview").mkdir(parents=True, exist_ok=True)

    stats, tiles = [], []
    for sd in list_sessions(args.frames):
        files = sorted(sd.glob("*.png"))
        if args.per_session > 0 and len(files) > args.per_session:
            files = [files[i] for i in np.linspace(0, len(files) - 1, args.per_session).round().astype(int)]
        out_dir = args.out / "masks" / sd.name
        out_dir.mkdir(parents=True, exist_ok=True)
        n = ny = nw = both = 0
        shown = []
        for b0 in range(0, len(files), args.batch):
            loaded = [(f, cv2.imread(str(f))) for f in files[b0:b0 + args.batch]]
            loaded = [(f, im) for f, im in loaded if im is not None]
            if not loaded:
                continue
            crops = [lc.crop_resize(im, roi_top, width) for _, im in loaded]
            for (f, _), crop, ft in zip(loaded, crops, lc.featurize(extractor, crops)):
                ft = ft / (np.linalg.norm(ft, axis=-1, keepdims=True) + 1e-6)
                gh, gw, C = ft.shape
                x = ft.reshape(-1, C)
                d = (x ** 2).sum(1, keepdims=True) - 2 * x @ centers.T + (centers ** 2).sum(1)[None]
                line = d.argmin(1).reshape(gh, gw) == args.line_cluster
                m = teacher(crop, line, args.dilate, args.yellow_gap, args.white_gap, args.min_pixels, args.yellow_frac)
                cv2.imwrite(str(out_dir / f.name), m)
                n += 1
                hy, hw = (m == 1).any(), (m == 2).any()
                ny += hy
                nw += hw
                both += hy and hw
                shown.append((crop, m))
        if not n:
            continue
        stats.append([sd.name, n, 100 * ny / n, 100 * nw / n, 100 * both / n])
        pick = [shown[i] for i in np.linspace(0, len(shown) - 1, min(args.preview, len(shown))).round().astype(int)]
        rows = [render(c, m) for c, m in pick]
        cv2.imwrite(str(args.out / "preview" / f"{sd.name}.png"), np.vstack(rows))
        tiles.append(rows[0][:, : rows[0].shape[1] * 2 // 3])
        print(f"[{sd.name}] {n} frames")

    with open(args.out / "teacher_by_session.csv", "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["session", "frames", "yellow_found_pct", "white_found_pct", "both_pct"])
        print(f"\n{'session':<48}{'frames':>7}{'yellow':>8}{'white':>8}{'both':>7}")
        for s in stats:
            w.writerow([s[0], s[1]] + [f"{v:.1f}" for v in s[2:]])
            print(f"{s[0]:<48}{s[1]:>7}{s[2]:>7.0f}%{s[3]:>7.0f}%{s[4]:>6.0f}%")
    if tiles:
        th, tw = max(t.shape[0] for t in tiles), max(t.shape[1] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, tw - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
        if len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(args.out / "overview.png"), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
    print(f"\nMasks in {args.out / 'masks'}. Look at {args.out / 'overview.png'}.")


if __name__ == "__main__":
    main()