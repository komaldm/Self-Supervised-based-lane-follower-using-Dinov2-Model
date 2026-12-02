# SPDX-License-Identifier: Apache-2.0
# Adapted from the first experiment; this copy is independent.
"""Mask-only geometry; native perspective coordinates mapped to legacy 1000 units.

AutoRace's boundary / midpoint / one-boundary offset philosophy is retained.
Robust local quadratics follow tight turns and bridge bounded current-frame
holes. Pixel tests and coverage scale with native image size. No stored curve
is reused when evidence disappears; zero maximum gap restores the global fit.
"""
from dataclasses import dataclass, field
import cv2
import numpy as np


def road_roi(shape, y_start=.48, x_start=0., x_end=1.):
    if not (0 <= y_start <= 1 and 0 <= x_start < x_end <= 1):
        raise ValueError('Require 0 <= ROI y start <= 1 and 0 <= ROI x start < x end <= 1')
    h, w = shape[:2]
    points = np.rint(np.array([(x_start, y_start), (x_end, y_start),
                              (x_end, 1), (x_start, 1)])
                     * [w - 1, h - 1]).astype(np.int32)
    roi = np.zeros((h, w), np.uint8)
    cv2.fillPoly(roi, [points], 1)
    return roi.astype(bool)


@dataclass
class LaneGeometry:
    state: int
    center: float | None
    yellow_reliability: int
    white_reliability: int
    yellow_points: list
    white_points: list
    center_points: list
    reference_row: int
    reason: str
    yellow_gap_rows: list = field(default_factory=list)
    white_gap_rows: list = field(default_factory=list)
    single_boundary_width: dict = field(default_factory=dict)


def local_boundary_curve(ys, xs, height, minimum_rows, fit_error):
    """Robust local quadratics follow bends without treating them as outliers."""
    radius = max(2 * minimum_rows, round(32 * height / 480))
    stride = max(1, round(12 * height / 480))
    anchors = np.unique(np.append(np.arange(0, len(ys), stride), len(ys) - 1))
    values = []
    for index in anchors:
        selected = np.flatnonzero(np.abs(ys - ys[index]) <= radius)
        if len(selected) < 3:
            values.append(xs[index])
            continue
        local_y, local_x = ys[selected], xs[selected]
        # Centering the row coordinates keeps small local fits well conditioned.
        fit = np.polyfit(local_y - ys[index], local_x, 2)
        for _ in range(2):
            residual = np.abs(local_x - np.polyval(fit, local_y - ys[index]))
            good = residual <= max(fit_error, 3 * np.median(residual))
            if good.all() or good.sum() < 3:
                break
            local_y, local_x = local_y[good], local_x[good]
            fit = np.polyfit(local_y - ys[index], local_x, 2)
        values.append(float(fit[-1]))
    fitted = np.interp(ys, ys[anchors], values)
    residual = np.abs(xs - fitted)
    good = residual <= max(fit_error, 3 * np.median(residual))
    return ys[good], xs[good], fitted[good]


def interpolate_short_gaps(ys, xs, fitted, maximum_gap, fit_error, minimum_rows, roi_rows, width,
                           blocked=None):
    """Infer only bracketed rows supported by a good fit on both sides.

    These are curve samples, never additional semantic-mask pixels. Limit total
    inferred coverage so scattered detections cannot become a complete boundary.
    """
    if maximum_gap <= 0:
        return [], []
    budget = int(.15 * roi_rows)
    support = max(4, int(np.ceil(minimum_rows / 2)))
    window = max(maximum_gap, 2 * minimum_rows)
    candidates = []
    for index in np.flatnonzero(np.diff(ys) > 1):
        low, high = int(ys[index]), int(ys[index + 1])
        missing = high - low - 1
        if missing > maximum_gap:
            continue
        left = np.flatnonzero((ys >= low - window) & (ys <= low))
        right = np.flatnonzero((ys >= high) & (ys <= high + window))
        if len(left) < support or len(right) < support:
            continue
        local = np.concatenate((left, right))
        origin = (low + high) / 2
        fit = np.polyfit(ys[local] - origin, xs[local], 2)
        residual = np.abs(xs[local] - np.polyval(fit, ys[local] - origin))
        if np.quantile(residual, .9) > fit_error:
            continue
        rows = np.arange(low + 1, high)
        endpoint_correction = fitted[index:index + 2] - np.polyval(fit, np.array([low, high]) - origin)
        if np.max(np.abs(endpoint_correction)) > 2 * fit_error:
            continue
        values = (np.polyval(fit, rows - origin)
                  + np.interp(rows, [low, high], endpoint_correction))
        if not np.isfinite(values).all() or not ((values >= 0) & (values < width)).all():
            continue
        columns = np.clip(np.rint(values).astype(int), 0, width - 1)
        if blocked is not None and blocked[rows, columns].any():
            continue
        candidates.append((missing, rows.tolist(), values.tolist()))
    # Repair the smallest supported holes first; never fill an endpoint or a
    # long missing section merely because a quadratic can be evaluated there.
    repaired, repaired_values = [], []
    for missing, rows, values in sorted(candidates, key=lambda item: item[0]):
        if len(repaired) + missing <= budget:
            repaired.extend(rows)
            repaired_values.extend(values)
    return repaired, repaired_values


def boundary(mask, minimum_area, minimum_rows, row_pixels, roi_rows, reference,
             maximum_gap=0, fit_error=4., blocked=None):
    binary = mask.astype(np.uint8)
    if minimum_area > 0:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= minimum_area)
        keep = keep[keep != 0]
        binary = np.isin(labels, keep).astype(np.uint8)
    counts = np.count_nonzero(binary, axis=1)
    ys = np.flatnonzero(counts >= row_pixels)
    if len(ys) < max(3, minimum_rows):
        return [], 0, []
    # np.nonzero orders columns by row. Index both middle pixels directly to
    # compute exact row medians without a Python scan/sort for every image row.
    columns = np.nonzero(binary)[1]
    starts = np.cumsum(counts) - counts
    lower = starts[ys] + (counts[ys] - 1) // 2
    upper = starts[ys] + counts[ys] // 2
    xs = (columns[lower].astype(float) + columns[upper]) / 2
    # Row medians prevent broad components gaining extra weight from width.
    if maximum_gap > 0:
        ys, xs, fitted = local_boundary_curve(ys, xs, mask.shape[0], minimum_rows, fit_error)
        if len(ys) < max(3, minimum_rows):
            return [], 0, []
    else:
        # Zero restores the previous global-fit and strict row-support behavior.
        for _ in range(2):
            fit = np.polyfit(ys, xs, 2)
            residual = np.abs(xs - np.polyval(fit, ys))
            good = residual <= max(3.0, 3 * np.median(residual))
            if good.all() or good.sum() < max(3, minimum_rows):
                break
            ys, xs = ys[good], xs[good]
        fitted = np.polyval(np.polyfit(ys, xs, 2), ys)
    repaired, values = interpolate_short_gaps(ys, xs, fitted, maximum_gap, fit_error,
                                              minimum_rows, roi_rows, mask.shape[1], blocked)
    supported = np.sort(np.concatenate((ys, repaired))).astype(int)
    points = sorted([(int(y), float(x)) for y, x in zip(ys, fitted)] + list(zip(repaired, values)))
    # Inferred rows contribute half the weight of observed segmentation rows.
    reliability = min(100, round(100 * (len(ys) + .5 * len(repaired)) / max(1, roi_rows)))
    if reference < ys.min() or reference > ys.max() or np.min(np.abs(supported - reference)) > 5:
        reliability = min(50, reliability)
    return points, reliability, repaired


def estimate(prediction, roi_y_start=.48, minimum_lane_component_size=0,
             minimum_reliable_rows=8, minimum_row_pixels=3,
             lookahead_y_fraction=.80, single_boundary_offset=280.,
             roi_x_start=0., roi_x_end=1., yellow_side='left',
             maximum_boundary_gap=24., boundary_gap_fit_error=8.):
    if yellow_side not in ('left', 'right'):
        raise ValueError('yellow_side must be left or right')
    # Direction is chosen by the operator; class IDs and controller coordinates stay fixed.
    direction = 1 if yellow_side == 'left' else -1
    h, w = prediction.shape
    roi = road_roi(prediction.shape, roi_y_start, roi_x_start, roi_x_end)
    gated = np.where(roi, prediction, 255).astype(np.uint8)
    reference = round(lookahead_y_fraction * (h - 1))
    scale = h / 480
    arguments = (minimum_lane_component_size * scale ** 2,
                 max(3, round(minimum_reliable_rows * scale)),
                 max(1, round(minimum_row_pixels * scale)), int(roi.any(1).sum()), reference)
    gap = round(maximum_boundary_gap * scale)
    fit_error = boundary_gap_fit_error * w / 640
    yellow, yr, yellow_gaps = boundary(gated == 1, *arguments, gap, fit_error,
                                      blocked=(gated == 2) | (gated == 255))
    white, wr, white_gaps = boundary(gated == 2, *arguments, gap, fit_error,
                                    blocked=(gated == 1) | (gated == 255))
    center, points, state, reason = None, [], 0, 'insufficient current boundary evidence'
    yd, wd = dict(yellow), dict(white)
    if yr > 50 and wr > 50:
        common = sorted(yd.keys() & wd.keys())
        # A wide-angle perspective camera can legitimately see a corridor spanning
        # almost the entire frame. Retain the left/right ordering check; do not
        # import the offline diagnostic's <90%-width filter as a control gate.
        ordered = [y for y in common if 10 * scale < direction * (wd[y] - yd[y])]
        if len(ordered) >= arguments[1] and len(ordered) >= .8 * len(common):
            points = [(y, (yd[y] + wd[y]) / 2) for y in ordered]
            state, reason = 2, 'both boundaries'
        else:
            yr, wr = min(50, yr), min(50, wr)
            reason = 'contradictory or insufficient common-row geometry'
    elif yr > 50:
        points = [(y, x + direction * single_boundary_offset * w / 1000) for y, x in yellow]
        state, reason = 1, f'yellow only: original {direction * single_boundary_offset:+g}-unit center offset'
    elif wr > 50:
        points = [(y, x - direction * single_boundary_offset * w / 1000) for y, x in white]
        state, reason = 3, f'white only: original {-direction * single_boundary_offset:+g}-unit center offset'
    near = [x for y, x in points if abs(y - reference) <= 5]
    if near:
        candidate = float(np.median(near))
        if 0 <= candidate < w:
            # Controller subtracts exactly 500. Keep a native optical midpoint at 500.
            center = candidate * 1000 / w
    if center is None:
        if state:
            reason = 'no supported in-frame center at lookahead'
        state, points = 0, []
    return gated, LaneGeometry(state, center, yr, wr, yellow, white, points, reference, reason,
                               yellow_gaps, white_gaps)
