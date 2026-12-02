"""Use a recent observed lane width with a currently detected single boundary.

Only width is remembered. No missing boundary or old lane center is published as
a current detection, and invalid geometry always remains invalid.
"""
from dataclasses import replace
import math

import numpy as np


class LaneWidthMemory:
    def __init__(self, offset=280., yellow_side='left'):
        self.offset = offset
        self.direction = 1 if yellow_side == 'left' else -1
        self.reset()

    def reset(self):
        self.stamp = 0
        self.last_stamp = 0
        self.identity = None
        self.rows = np.empty(0)
        self.half_widths = np.empty(0)

    def apply(self, geometry, width, height, stamp, frame_id='', fresh=True, unique=True):
        identity = (width, height, frame_id)
        if self.identity != identity:
            self.reset()
            self.identity = identity
        if not fresh or not unique or type(stamp) is not int or stamp <= 0:
            self.reset()
            return geometry
        if stamp <= self.last_stamp:
            return geometry
        self.last_stamp = stamp
        if geometry.center is None or geometry.state not in (1, 2, 3):
            return geometry
        if geometry.state == 2:
            yd, wd = dict(geometry.yellow_points), dict(geometry.white_points)
            gaps = set(geometry.yellow_gap_rows) | set(geometry.white_gap_rows)
            rows = sorted(y for y, _ in geometry.center_points if y in yd and y in wd and y not in gaps)
            values = [self.direction * (wd[y] - yd[y]) * 500 / width for y in rows]
            accepted = [(y, v) for y, v in zip(rows, values) if math.isfinite(v) and 80 <= v <= 450]
            if len(accepted) >= max(8, round(height / 60)):
                self.rows = np.array([y for y, _ in accepted])
                self.half_widths = np.array([v for _, v in accepted])
                self.stamp = stamp
            return geometry
        age = (stamp - self.stamp) / 1e9 if self.stamp else math.inf
        # Keep for 1 second, then fade to the original offset by 2 seconds.
        weight = min(1., max(0., 2. - age))
        if not weight or len(self.rows) < 2 or abs(geometry.center - 500) >= 400:
            return geometry
        sign = self.direction if geometry.state == 1 else -self.direction
        if not geometry.center_points:
            return geometry
        rows = np.array([row for row, _ in geometry.center_points])
        centers = np.array([center for _, center in geometry.center_points])
        indices = np.searchsorted(self.rows, rows)
        safe = np.clip(indices, 1, len(self.rows) - 1)
        supported = ((indices > 0) & (indices < len(self.rows))
                     & (self.rows[safe] - self.rows[safe - 1] <= round(24 * height / 480)))
        # Taper at the ends of supported width evidence; do not extrapolate.
        edge = np.clip(np.minimum((rows - self.rows[0]) / max(1., height / 30),
                                  (self.rows[-1] - rows) / max(1., height / 30)), 0., 1.)
        half_width = np.interp(rows, self.rows, self.half_widths)
        deltas = sign * np.clip(half_width - self.offset, -60., 60.) * weight * edge * supported
        values = centers + deltas * width / 1000
        nearby = np.abs(rows - geometry.reference_row) <= 5
        if not nearby.any():
            return geometry
        corrected = list(zip(rows.tolist(), values.tolist()))
        center = float(np.median(values[nearby])) * 1000 / width
        if not math.isfinite(center) or not 0 <= center < 1000:
            return geometry
        adjustment = float(np.median(deltas[nearby]))
        reason = geometry.reason
        if abs(adjustment) > .1:
            color = 'yellow' if geometry.state == 1 else 'white'
            reason = f'{color} only: recent width ({adjustment:+.1f} units; age {age:.2f}s)'
        return replace(geometry, center=center, center_points=corrected, reason=reason,
                       single_boundary_width={'source': 'recent_both_boundaries', 'age_seconds': age,
                           'weight': weight, 'correction_units': adjustment,
                           'raw_center_error': geometry.center - 500})
