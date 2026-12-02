# SPDX-License-Identifier: Apache-2.0
# Adapted from the first experiment; this copy is independent.
"""OpenCV debug rendering/transport only; never supplies semantic predictions."""
import cv2
import numpy as np

from .lane_observation import sample_row

# BGR palette for OpenCV / compressed transport.
PALETTE = {0: (0, 0, 0), 1: (0, 210, 255), 2: (255, 220, 0), 255: (45, 0, 45)}


def decode_rgb(data):
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Cannot decode compressed camera image')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def encode(image, extension='.jpg'):
    ok, payload = cv2.imencode(extension, image)
    if not ok:
        raise ValueError('Cannot encode debug image')
    return payload.tobytes()


def draw_curve(image, points, color):
    previous = None
    for y, x in points:
        if not np.isfinite(x) or not 0 <= x < image.shape[1]:
            previous = None
            continue
        point = (round(x), y)
        cv2.circle(image, point, 1, color, -1)
        if previous is not None and 0 < y - previous[1] <= 5:
            cv2.line(image, previous, point, color, 2)
        previous = point


DEBUG_NAMES = frozenset(('image_segmentation', 'image_overlay', 'image_lane_center',
                         'yellow_mask', 'white_mask'))


def requested_publishers(publishers, lazy=True):
    """Controller/status publishers are intentionally outside this selection."""
    return {name: pub for name, pub in publishers.items()
            if not lazy or pub.get_subscription_count() > 0}


def center_error_annotation(geometry, width):
    """Use the exact 0..1000 center sent to AutoRace, never another image row."""
    if geometry.center is None or not np.isfinite(geometry.center):
        return 'LOOKAHEAD ERROR: unavailable | target 500', None
    error = geometry.center - 500.0
    pixels = error * width / 1000.0
    return (f'LOOKAHEAD ERROR {error:+.1f} units ({pixels:+.1f} px) | target 500', pixels)


def render(rgb, gated, geometry, fps, roi_y_start=.48, requested=None,
           roi_x_start=0., roi_x_end=1., model_label='B'):
    names = DEBUG_NAMES if requested is None else frozenset(requested)
    if not names <= DEBUG_NAMES:
        raise ValueError('Unknown debug image requested')
    result = {}
    if not names:
        return result
    h, w = gated.shape
    top = round(roi_y_start * (h - 1))
    left = round(roi_x_start * (w - 1))
    right = round(roi_x_end * (w - 1))
    if 'yellow_mask' in names:
        result['yellow_mask'] = ((gated == 1) * 255).astype(np.uint8)
    if 'white_mask' in names:
        result['white_mask'] = ((gated == 2) * 255).astype(np.uint8)
    if 'image_segmentation' in names:
        segmentation = np.zeros((h, w, 3), np.uint8)
        for key, color in PALETTE.items():
            segmentation[gated == key] = color
        cv2.rectangle(segmentation, (left, top), (right, h - 1), (255, 0, 255), 1)
        result['image_segmentation'] = segmentation
    if names & {'image_overlay', 'image_lane_center'}:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        image = bgr.copy()
        foreground = (gated == 1) | (gated == 2)
        colors = np.array([PALETTE[k] for k in (0, 1, 2)], np.uint8)[gated[foreground]]
        image[foreground] = (.35 * bgr[foreground] + .65 * colors).astype(np.uint8)
        cv2.rectangle(image, (left, top), (right, h - 1), (255, 0, 255), 1)
        draw_curve(image, geometry.yellow_points, PALETTE[1])
        draw_curve(image, geometry.white_points, PALETTE[2])
        draw_curve(image, geometry.center_points, (0, 255, 0))
        if geometry.center is not None:
            cv2.circle(image, (round(geometry.center * w / 1000), geometry.reference_row),
                       6, (0, 255, 0), 2)
        reference_x = min(w - 1, round(w / 2))
        reference_y = int(np.clip(geometry.reference_row, 0, h - 1))
        # White: controller target. Green: detected center. The horizontal arrow
        # shows the signed image displacement at the control lookahead row.
        cv2.line(image, (reference_x, top), (reference_x, h - 1), (255, 255, 255), 1)
        cv2.drawMarker(image, (reference_x, reference_y), (255, 255, 255),
                       cv2.MARKER_CROSS, 15, 2)
        annotation, pixels = center_error_annotation(geometry, w)
        if pixels is not None:
            center_x = int(np.clip(round(w / 2 + pixels), 0, w - 1))
            cv2.arrowedLine(image, (reference_x, reference_y), (center_x, reference_y),
                            (0, 165, 255), 2, tipLength=.15)
        near = sample_row(geometry, w, h, .94)
        if near['center_px'] is None:
            near_text = 'NEAR IMAGE OFFSET: unavailable (no supported near-row center)'
        else:
            relative = near['offset_lane_fraction']
            fraction = 'width unavailable' if relative is None else f'{100*relative:+.1f}% of visible lane width'
            near_text = f'NEAR IMAGE OFFSET {near["error_units"]:+.1f} units | {fraction}'
            cv2.drawMarker(image, (round(near['center_px']), near['row']),
                           (255, 0, 255), cv2.MARKER_DIAMOND, 14, 2)
        text = f'{model_label} {fps:.2f} compute FPS | Y {geometry.yellow_reliability} W {geometry.white_reliability} | state {geometry.state}'
        cv2.rectangle(image, (0, 0), (w - 1, 104), (0, 0, 0), -1)
        cv2.putText(image, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .47, (255, 255, 255), 1)
        gap_rows = (len(getattr(geometry, 'yellow_gap_rows', [])), len(getattr(geometry, 'white_gap_rows', [])))
        detail = geometry.reason
        if any(gap_rows):
            detail += f' | fitted gap rows Y{gap_rows[0]} W{gap_rows[1]}'
        cv2.putText(image, detail[:110], (6, 37), cv2.FONT_HERSHEY_SIMPLEX, .40, (255, 255, 255), 1)
        cv2.putText(image, annotation, (6, 57), cv2.FONT_HERSHEY_SIMPLEX, .47, (0, 220, 255), 1)
        cv2.putText(image, near_text, (6, 77), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 130, 255), 1)
        cv2.putText(image, '+ lane center RIGHT of target | - LEFT | image estimates, not robot offset in meters',
                    (6, 96), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1)
        # These two outputs were pixel-identical in the frozen implementation.
        # Share their immutable render and let transport reuse the encoded bytes.
        for name in names & {'image_overlay', 'image_lane_center'}:
            result[name] = image
    return result
