#!/usr/bin/env python3
"""Score predicted lane masks against the hand-labelled ones.

Lines are thin, so a pixel counts as correct when it lies within a small distance of
the other mask (tolerant precision / recall / F1, computed per colour).

Predictions are PNGs with the same session/frame layout as the labels:
  --pred-kind patch  patch-resolution masks from dino_lines.py (needs --roi-top from
                     data/dino/run.json, so the crop is mapped back onto the frame)
  --pred-kind full   masks at full frame size, e.g. from your AutoRace detector
                     (0 = other, 1 = yellow, 2 = white)
Frames without a prediction count as "nothing found".
The "swapped" column is the share of a colour's labelled pixels that the prediction shows as
the other colour (yellow line predicted white, or the reverse).

Examples:
    python src/eval_masks.py --gt data/gt --pred data/dino_lines/masks --pred-kind patch --roi-top 0.4
    python src/eval_masks.py --gt data/gt --pred data/autorace_masks --pred-kind full
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def to_full(pred, shape, kind, roi_top):
    """Bring a prediction to the ground-truth frame size."""
    h, w = shape[:2]
    if kind == "full":
        return pred if pred.shape == (h, w) else cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
    y0 = int(roi_top * h)
    full = np.zeros((h, w), np.uint8)
    full[y0:] = cv2.resize(pred, (w, h - y0), interpolation=cv2.INTER_NEAREST)
    return full


def tolerant_counts(pred, gt, tol):
    """(pred pixels near gt, pred pixels, gt pixels near pred, gt pixels)."""
    p, g = pred.astype(bool), gt.astype(bool)
    big = 1e9
    d_to_g = cv2.distanceTransform((~g).astype(np.uint8), cv2.DIST_L2, 3) if g.any() else np.full(g.shape, big)
    d_to_p = cv2.distanceTransform((~p).astype(np.uint8), cv2.DIST_L2, 3) if p.any() else np.full(p.shape, big)
    return int((d_to_g[p] <= tol).sum()), int(p.sum()), int((d_to_p[g] <= tol).sum()), int(g.sum())


def swap_counts(pred, gt, cls, other, tol):
    """(gt pixels of `cls` that the prediction labels as `other` nearby and not as `cls`, gt pixels of `cls`)."""
    g = gt == cls
    if not g.any():
        return 0, 0
    big = np.full(g.shape, 1e9, np.float32)
    d_cls = cv2.distanceTransform((pred != cls).astype(np.uint8), cv2.DIST_L2, 3) if (pred == cls).any() else big
    d_oth = cv2.distanceTransform((pred != other).astype(np.uint8), cv2.DIST_L2, 3) if (pred == other).any() else big
    return int(((d_oth[g] <= tol) & (d_cls[g] > tol)).sum()), int(g.sum())


def prf(c):
    tp_p, n_p, tp_r, n_g = c
    prec = tp_p / n_p if n_p else float("nan")
    rec = tp_r / n_g if n_g else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and (prec + rec) > 0 else float("nan")
    return prec, rec, f1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", type=Path, default=Path("data/gt"))
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--pred-kind", choices=["patch", "full"], required=True)
    p.add_argument("--roi-top", type=float, default=0.4, help="needed for --pred-kind patch")
    p.add_argument("--tol-frac", type=float, default=0.025, help="tolerance as a fraction of the image width")
    p.add_argument("--csv", type=Path, default=None, help="optional CSV with the per-session table")
    args = p.parse_args()

    totals = {}  # (session, cls) -> running counts
    swaps = {}   # (session, cls) -> [gt pixels shown as the other colour, gt pixels]
    missing = n = 0
    for gt_path in sorted(args.gt.glob("*/*.png")):
        session = gt_path.parent.name
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        pred_path = args.pred / session / gt_path.name
        pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE) if pred_path.exists() else None
        if pred is None:
            missing += 1
            pred_full = np.zeros_like(gt)
        else:
            pred_full = to_full(pred, gt.shape, args.pred_kind, args.roi_top)
        tol = args.tol_frac * gt.shape[1]
        for cls in (1, 2):
            c = tolerant_counts(pred_full == cls, gt == cls, tol)
            acc = totals.setdefault((session, cls), [0, 0, 0, 0])
            for i in range(4):
                acc[i] += c[i]
            sw = swaps.setdefault((session, cls), [0, 0])
            a, b = swap_counts(pred_full, gt, cls, 3 - cls, tol)
            sw[0] += a
            sw[1] += b
        n += 1
    if not n:
        raise SystemExit(f"No ground-truth masks found in {args.gt}")

    names = {1: "yellow", 2: "white"}
    rows = []
    print(f"{n} labelled frames ({missing} without a prediction)\n")
    print(f"{'session':<48}{'colour':<8}{'prec':>7}{'recall':>8}{'F1':>7}{'swapped':>9}")
    for session in sorted({s for s, _ in totals}):
        for cls in (1, 2):
            pr, rc, f1 = prf(totals[(session, cls)])
            rows.append([session, names[cls], pr, rc, f1])
            sw = swaps[(session, cls)]
            print(f"{session:<48}{names[cls]:<8}{pr:7.2f}{rc:8.2f}{f1:7.2f}{sw[0] / max(sw[1], 1):9.2f}")
    print()
    for cls in (1, 2):
        agg = [sum(totals[(s, cls)][i] for s, c in totals if c == cls) for i in range(4)]
        pr, rc, f1 = prf(agg)
        rows.append(["ALL", names[cls], pr, rc, f1])
        sa = [sum(swaps[(s_, c_)][i] for s_, c_ in swaps if c_ == cls) for i in range(2)]
        print(f"{'ALL':<48}{names[cls]:<8}{pr:7.2f}{rc:8.2f}{f1:7.2f}{sa[0] / max(sa[1], 1):9.2f}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["session", "colour", "precision", "recall", "f1"])
            w.writerows([[r[0], r[1]] + [f"{v:.4f}" for v in r[2:]] for r in rows])


if __name__ == "__main__":
    main()