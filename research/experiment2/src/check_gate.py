#!/usr/bin/env python3
"""Show one frame with the gate off and with each DINOv2 cluster used as the gate.
The tile whose mask follows the real lines and nothing else tells you the right gate_cluster.

Example:
    python src/check_gate.py --head data/head_teacher/head.pt --kmeans data/dino --frames dataset/test --session lights_off
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from lane_detector_gate import LaneDetector


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--kmeans", type=Path, default=Path("data/dino"))
    p.add_argument("--frames", type=Path, default=Path("dataset/test"))
    p.add_argument("--session", default="", help="part of a session folder name")
    p.add_argument("--index", type=int, default=20, help="frame number inside the session")
    p.add_argument("--out", type=Path, default=Path("data/check_gate.png"))
    args = p.parse_args()

    sessions = [d for d in sorted(args.frames.iterdir()) if d.is_dir() and args.session in d.name]
    files = sorted(sessions[0].glob("*.png"))
    f = files[min(args.index, len(files) - 1)]
    print("session", sessions[0].name, "frame", f.name)
    img = cv2.imread(str(f))

    tiles = []
    k = np.load(args.kmeans / "kmeans.npz")["centers"].shape[0]
    for gate in [None] + list(range(k)):
        det = LaneDetector(str(args.head), temporal=0.0, close=1, min_patches=1, purity=1.1,
                           gate_kmeans=str(args.kmeans) if gate is not None else None,
                           gate_cluster=gate if gate is not None else 4)
        t = det.overlay(det.process(img))
        t = cv2.resize(t, (t.shape[1] // 2, t.shape[0] // 2))
        cv2.putText(t, "no gate" if gate is None else f"gate {gate}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        tiles.append(t)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(args.out), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
    print("saved", args.out)


if __name__ == "__main__":
    main()