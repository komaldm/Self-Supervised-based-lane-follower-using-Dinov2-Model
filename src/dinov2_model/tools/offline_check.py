#!/usr/bin/env python3
"""Run either supplied head on an image and save the five debug views; no ROS graph."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import yaml

from dinov2_model.lane_detector import LaneDetector
from dinov2_model.compatibility import GEOMETRY_DEFAULTS
from dinov2_model.visualization import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=("teacher", "baseline"), default="teacher")
    parser.add_argument("--yellow-side", choices=("left", "right"), default=None)
    parser.add_argument("--mask-interpolation", choices=("nearest", "bilinear"), default=None)
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[1]
    settings = yaml.safe_load((package / "config/dinov2_model.yaml").read_text())["/**/dinov2_model"]["ros__parameters"]
    if args.profile == "baseline":
        settings.update(yaml.safe_load((package / "config/baseline.yaml").read_text())["/**/dinov2_model"]["ros__parameters"])
    if args.yellow_side is not None:
        settings["yellow_side"] = args.yellow_side
    if args.mask_interpolation is not None:
        settings["mask_interpolation"] = args.mask_interpolation
    manifest = json.loads((package / "models/provenance.json").read_text())
    for filename, expected in manifest["sha256"].items():
        if hashlib.sha256((package / "models" / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Bundled asset mismatch: {filename}")
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"Cannot read {args.image}")
    torch.set_num_threads(settings["cpu_threads"])
    detector = LaneDetector(
        package / settings["head"], backbone_path=str(package / settings["backbone_path"]),
        gate_kmeans=str(package / settings["gate_kmeans"]), gate_cluster=settings["gate_cluster"],
        temporal=settings["temporal"], close=settings["close"], min_patches=settings["min_patches"],
        purity=settings["purity"], top_cut=settings["top_cut"],
        white_refine=settings["white_refine"], white_min_probability=settings["white_min_probability"],
        white_min_margin=settings["white_min_margin"], white_close=settings["white_close"],
        mask_interpolation=settings["mask_interpolation"],
        preserve_mask_connectivity=settings["preserve_mask_connectivity"],
        geometry_settings={key: settings[key] for key in GEOMETRY_DEFAULTS})
    timings = []
    for _ in range(4):
        started = time.perf_counter()
        result = detector.process(image)
        timings.append(time.perf_counter() - started)
    images = render(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), result["gated"], result["geometry"],
                    1 / np.mean(timings[1:]), settings["roi_y_start"],
                    roi_x_start=settings["roi_x_start"], roi_x_end=settings["roi_x_end"],
                    model_label=settings["model_label"])
    args.out.mkdir(parents=True, exist_ok=True)
    for name, pixels in images.items():
        if not cv2.imwrite(str(args.out / (name + ".png")), pixels):
            raise RuntimeError("Cannot write debug image")
    geometry = result["geometry"]
    report = {"profile": args.profile, "model": settings["model_label"],
              "input": str(args.image), "native_shape": list(image.shape[:2]),
              "training": detector.cfg, "gate_cluster": settings["gate_cluster"],
              "postprocessing": detector.white_settings, "segmentation": result["segmentation"],
              "geometry": {key: settings[key] for key in GEOMETRY_DEFAULTS},
              "checkpoint_sha256": settings["head_sha256"],
              "lane_state": geometry.state, "lane_center": geometry.center,
              "yellow_reliability": geometry.yellow_reliability,
              "white_reliability": geometry.white_reliability,
              "reason": geometry.reason, "timings_seconds": timings,
              "scope": "offline software check on one unlabelled recorded frame; not an accuracy evaluation"}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
