# SPDX-License-Identifier: Apache-2.0
"""Image-space observations, not calibrated robot cross-track measurements."""
import math
import statistics


def sample_row(geometry, width, height, fraction):
    row = round(fraction * (height - 1))
    def median(points):
        xs = [float(x) for y, x in points if abs(y - row) <= 5
              and math.isfinite(x) and 0 <= x < width]
        return statistics.median(xs) if len(xs) >= 3 else None
    center = median(geometry.center_points)
    yellow = median(geometry.yellow_points)
    white = median(geometry.white_points)
    lane_width = abs(white-yellow) if yellow is not None and white is not None else None
    if geometry.state != 2 or lane_width is None or lane_width <= 0:
        lane_width = None
    error_px = None if center is None else center-width/2
    return {'row': row, 'center_px': center,
            'error_units': None if error_px is None else error_px*1000/width,
            'error_px': error_px, 'lane_width_px': lane_width,
            'offset_lane_fraction': None if error_px is None or lane_width is None else error_px/lane_width}


def observe(geometry, width, height, source_stamp_ns=0, frame_id='', fresh=True, unique=True):
    valid = bool(fresh and unique and geometry.center is not None
                 and math.isfinite(geometry.center) and geometry.state in (1, 2, 3))
    near = sample_row(geometry, width, height, .94)
    far = sample_row(geometry, width, height, .68)
    points = []
    if valid:
        for fraction in (.60, .65, .70, .75, .80, .85, .90, .94):
            sample = sample_row(geometry, width, height, fraction)
            if sample['center_px'] is not None:
                points.append(sample)
    else:
        for sample in (near, far):
            for key in sample:
                if key != 'row':
                    sample[key] = None
    yellow_gaps = getattr(geometry, 'yellow_gap_rows', [])
    white_gaps = getattr(geometry, 'white_gap_rows', [])
    used_gaps = ((yellow_gaps if geometry.state in (1, 2) else [])
                 + (white_gaps if geometry.state in (2, 3) else []))
    return {'schema_version': 1, 'measurement_space': 'uncalibrated_camera_image',
            'source_stamp_ns': source_stamp_ns, 'frame_id': frame_id,
            'image_width': width, 'image_height': height,
            'fresh': bool(fresh), 'unique_lane_publisher': bool(unique), 'valid': valid,
            'state': geometry.state if valid else 0, 'reason': geometry.reason,
            'lookahead_row': geometry.reference_row,
            'lookahead_error_units': geometry.center-500 if valid else None,
            'near': near, 'far': far, 'centerline_samples': points,
            'single_boundary_width': getattr(geometry, 'single_boundary_width', {}),
            'spatial_gap_repair': {'yellow_rows': len(yellow_gaps), 'white_rows': len(white_gaps),
                'lookahead_interpolated': bool(valid and any(abs(y - geometry.reference_row) <= 5
                                                           for y in used_gaps))}}


def invalid_observation(source_stamp_ns, reason):
    return {'schema_version': 1, 'measurement_space': 'uncalibrated_camera_image',
            'source_stamp_ns': source_stamp_ns, 'valid': False, 'fresh': False,
            'state': 0, 'reason': reason, 'lookahead_error_units': None,
            'near': None, 'far': None, 'centerline_samples': []}
