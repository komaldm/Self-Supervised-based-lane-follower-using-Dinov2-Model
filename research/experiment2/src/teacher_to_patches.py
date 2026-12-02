#!/usr/bin/env python3
"""Turn pixel-level teacher masks into patch masks (one value per 14x14 patch) for train_head.py.

A patch becomes yellow (white) when at least --min-frac of its pixels are yellow (white) and that colour
has more pixels than the other one; otherwise it is 0. Thin far lines cover only a small part of a patch,
hence the low default.

Example:
    python src/teacher_to_patches.py --masks data/teacher_train/masks --out data/teacher_train_patch
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

PATCH = 14


def to_patches(mask, min_frac=0.10):
    h, w = mask.shape
    gh, gw = h // PATCH, w // PATCH
    blocks = mask[: gh * PATCH, : gw * PATCH].reshape(gh, PATCH, gw, PATCH)
    ny = (blocks == 1).sum(axis=(1, 3))
    nw = (blocks == 2).sum(axis=(1, 3))
    need = min_frac * PATCH * PATCH
    out = np.zeros((gh, gw), np.uint8)
    out[(ny >= need) & (ny >= nw)] = 1
    out[(nw >= need) & (nw > ny)] = 2
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--masks", type=Path, required=True, help="folder with <session>/<frame>.png teacher masks")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-frac", type=float, default=0.10)
    args = p.parse_args()
    n = 0
    for f in sorted(args.masks.glob("*/*.png")):
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        d = args.out / f.parent.name
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f.name), to_patches(m, args.min_frac))
        n += 1
    print(f"{n} patch masks in {args.out}")


if __name__ == "__main__":
    main()
