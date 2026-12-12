#!/usr/bin/env python3
"""Score the FULL deployed lane pipeline on the hand-labelled frames.

eval_masks.py scores the raw head output (patch masks). This script runs the same code as the ROS
node (LaneDetector: head -> cluster gate -> clean-up -> white refinement -> bilinear native-resolution
masks -> lane geometry) on every hand-labelled frame and reports three things:

  1. Mask quality inside the geometry ROI: tolerant precision / recall / F1 (same definition as
     eval_masks.py) and IoU, per colour.
  2. Lane-centre error: the centre the controller would use at the lookahead row, compared with the
     centre computed from the hand labels by the same geometry code. This is the number that matters
     for driving.
  3. Lane-state agreement (both lines / yellow only / white only) between prediction and labels.

Put this file in research/experiment2/src next to eval_masks.py. The deployed package
(dinov2_model, with its models/ folder) must be reachable: pass --package-src.

Example:
    python src/eval_pipeline.py \
        --gt data/gt --frames dataset/test \
        --package-src ~/turtlebot3_ws/src/dinov2_model \
        --csv pipeline_scores.csv

Notes
  * Direction: sessions whose name contains "inverse" use yellow_side=right, the others left.
  * Masks are scored only inside the ROI the controller uses (lower part of the image,
    roi_y_start in dinov2_model/config/dinov2_model.yaml); labels above it are ignored.
  * Hand labels are thick strokes (about width/70 px), so strict IoU against them is low even for a
    good prediction. "IoU (dilated)" dilates both masks by the tolerance first and is the fairer number.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

import eval_masks as em  # same tolerant precision / recall as the head-only evaluation

NAMES = {1: "yellow", 2: "white"}
STATE_NAMES = {0: "none", 1: "yellow only", 2: "both", 3: "white only"}


def iou_counts(pred, gt):
    """(intersection, union) of two boolean masks."""
    p, g = pred.astype(bool), gt.astype(bool)
    return int((p & g).sum()), int((p | g).sum())


def dilate(mask, radius):
    r = max(1, int(round(radius)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def ratio(a, b):
    return a / b if b else float("nan")


def centre_stats(errors, width):
    e = np.abs(np.asarray(errors, float))
    if not e.size:
        return {}
    return {"n": int(e.size), "mae_px": float(e.mean()), "median_px": float(np.median(e)),
            "p95_px": float(np.percentile(e, 95)), "max_px": float(e.max()),
            "mae_pct_width": float(100 * e.mean() / width)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", type=Path, default=Path("data/gt"))
    p.add_argument("--frames", type=Path, default=Path("dataset/test"))
    p.add_argument("--package-src", type=Path, required=True,
                   help="folder that contains the dinov2_model package (e.g. ~/turtlebot3_ws/src/dinov2_model)")
    p.add_argument("--head", type=Path, default=None, help="default: <package-src>/models/head_teacher/head.pt")
    p.add_argument("--backbone", type=Path, default=None, help="default: <package-src>/models/dinov2-small")
    p.add_argument("--kmeans", type=Path, default=None, help="default: <package-src>/models/dino")
    p.add_argument("--gate-cluster", type=int, default=4)
    p.add_argument("--no-gate", action="store_true", help="switch the cluster gate off")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--tol-frac", type=float, default=0.025, help="tolerance as a fraction of the image width")
    p.add_argument("--csv", type=Path, default=None, help="per-session table")
    p.add_argument("--frames-csv", type=Path, default=None, help="per-frame lane-centre errors")
    p.add_argument("--save-masks", type=Path, default=None, help="optional folder for the predicted native masks")
    args = p.parse_args()

    src = args.package_src.expanduser()
    sys.path.insert(0, str(src))
    from dinov2_model.compatibility import GEOMETRY_DEFAULTS, native_geometry
    from dinov2_model.lane_detector import LaneDetector
    from dinov2_model.lane_geometry import road_roi

    head = (args.head or src / "models/head_teacher/head.pt").expanduser()
    backbone = (args.backbone or src / "models/dinov2-small").expanduser()
    kmeans = None if args.no_gate else str((args.kmeans or src / "models/dino").expanduser())
    # Same defaults as the ROS node (config/dinov2_model.yaml); geometry settings are the node's too.
    det = LaneDetector(str(head), gate_kmeans=kmeans, gate_cluster=args.gate_cluster,
                       backbone_path=str(backbone), device=args.device,
                       geometry_settings=dict(GEOMETRY_DEFAULTS))
    print(f"head {head}\ngate {'off' if kmeans is None else kmeans + ' cluster ' + str(args.gate_cluster)}")

    totals, swaps, ious = {}, {}, {}
    centre_err, centre_rows, missing = [], [], 0
    states = {}
    width_seen = None
    n = 0
    for gt_path in sorted(args.gt.glob("*/*.png")):
        session = gt_path.parent.name
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        img = cv2.imread(str(args.frames / session / gt_path.name))
        if gt is None or img is None or img.shape[:2] != gt.shape:
            print(f"skip {session}/{gt_path.name}: missing frame or size mismatch")
            missing += 1
            continue
        h, w = gt.shape
        width_seen = w
        side = "right" if "inverse" in session else "left"
        settings = {**GEOMETRY_DEFAULTS, "yellow_side": side}
        det.geometry_settings = settings
        det.reset()
        result = det.process(img)
        pred = result["gated"].copy()
        pred[pred == 255] = 0  # 255 marks pixels outside the ROI
        roi = road_roi(gt.shape, settings["roi_y_start"], settings["roi_x_start"], settings["roi_x_end"])
        pred_roi, gt_roi = np.where(roi, pred, 0), np.where(roi, gt, 0)
        if args.save_masks:
            out_dir = args.save_masks / session
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / gt_path.name), pred)

        tol = args.tol_frac * w
        for cls in (1, 2):
            c = em.tolerant_counts(pred_roi == cls, gt_roi == cls, tol)
            acc = totals.setdefault((session, cls), [0, 0, 0, 0])
            for i in range(4):
                acc[i] += c[i]
            sw = swaps.setdefault((session, cls), [0, 0])
            a, b = em.swap_counts(pred_roi, gt_roi, cls, 3 - cls, tol)
            sw[0] += a
            sw[1] += b
            inter, union = iou_counts(pred_roi == cls, gt_roi == cls)
            inter_d, union_d = iou_counts(dilate(pred_roi == cls, tol), dilate(gt_roi == cls, tol))
            iu = ious.setdefault((session, cls), [0, 0, 0, 0])
            for i, v in enumerate((inter, union, inter_d, union_d)):
                iu[i] += v

        # Lane centre from the labels, using the same geometry code as the deployed node.
        _, gt_geom = native_geometry(gt, **settings)
        est = result["geometry"]
        states[(gt_geom.state, est.state)] = states.get((gt_geom.state, est.state), 0) + 1
        if gt_geom.center is None or est.center is None:
            row = [session, gt_path.name, gt_geom.state, est.state, "", ""]
        else:
            err_px = (est.center - gt_geom.center) * w / 1000.0
            centre_err.append(err_px)
            row = [session, gt_path.name, gt_geom.state, est.state, f"{err_px:.2f}", f"{abs(err_px):.2f}"]
        centre_rows.append(row)
        n += 1

    if not n:
        raise SystemExit(f"No usable labelled frames in {args.gt} / {args.frames}")

    print(f"\n{n} labelled frames scored ({missing} skipped)\n")
    print("Masks inside the controller ROI (tolerance = {:.1f}% of width)".format(100 * args.tol_frac))
    print(f"{'session':<48}{'colour':<8}{'prec':>6}{'recall':>8}{'F1':>6}{'IoU':>6}{'IoUdil':>8}{'swapped':>9}")
    rows = []

    def line(label, cls, tot, sw, iu):
        pr, rc, f1 = em.prf(tot)
        iou, iou_d = ratio(iu[0], iu[1]), ratio(iu[2], iu[3])
        print(f"{label:<48}{NAMES[cls]:<8}{pr:6.2f}{rc:8.2f}{f1:6.2f}{iou:6.2f}{iou_d:8.2f}{ratio(sw[0], sw[1]):9.2f}")
        rows.append([label, NAMES[cls], pr, rc, f1, iou, iou_d, ratio(sw[0], sw[1])])

    for session in sorted({s for s, _ in totals}):
        for cls in (1, 2):
            line(session, cls, totals[(session, cls)], swaps[(session, cls)], ious[(session, cls)])
    print()
    for cls in (1, 2):
        tot = [sum(totals[k][i] for k in totals if k[1] == cls) for i in range(4)]
        sw = [sum(swaps[k][i] for k in swaps if k[1] == cls) for i in range(2)]
        iu = [sum(ious[k][i] for k in ious if k[1] == cls) for i in range(4)]
        line("ALL", cls, tot, sw, iu)

    stats = centre_stats(centre_err, width_seen)
    print("\nLane-centre error at the lookahead row (prediction minus label-derived centre)")
    if stats:
        print(f"  frames with a centre in both: {stats['n']} of {n}")
        print(f"  mean |error| {stats['mae_px']:.1f} px ({stats['mae_pct_width']:.1f}% of width), "
              f"median {stats['median_px']:.1f} px, 95th percentile {stats['p95_px']:.1f} px, "
              f"max {stats['max_px']:.1f} px")
    else:
        print("  no frame had a centre in both")
    agree = sum(v for (a, b), v in states.items() if a == b)
    print(f"\nLane-state agreement: {agree} of {n} frames")
    print(f"  {'label state':<14}{'predicted state':<18}{'frames':>6}")
    for (a, b), v in sorted(states.items()):
        print(f"  {STATE_NAMES[a]:<14}{STATE_NAMES[b]:<18}{v:>6}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["session", "colour", "precision", "recall", "f1", "iou", "iou_dilated", "swapped"])
            wr.writerows([[r[0], r[1]] + [f"{v:.4f}" for v in r[2:]] for r in rows])
    if args.frames_csv:
        with open(args.frames_csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["session", "frame", "label_state", "pred_state", "centre_error_px", "abs_error_px"])
            wr.writerows(centre_rows)


if __name__ == "__main__":
    main()
