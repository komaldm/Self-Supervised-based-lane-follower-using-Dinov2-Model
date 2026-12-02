"""Presentation-only renderer restored from the saved three-panel view."""
import re
import cv2
import numpy as np
from .visualization import PALETTE, draw_curve

DEBUG_NAMES = frozenset(('image_segmentation', 'image_overlay', 'image_lane_center', 'yellow_mask', 'white_mask', 'image_presentation'))

def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and np.isfinite(value)


def presentation_lines(geometry, width, telemetry=None, lane_fps=None, model_label='DINOv2 Teacher'):
    """Compact human-readable values; pixel error and actual lane-output rate."""
    valid = geometry.state in (1, 2, 3) and _finite(geometry.center)
    state = {1: 'YELLOW ONLY', 2: 'BOTH LINES', 3: 'WHITE ONLY'}.get(geometry.state, 'LANE LOST') if valid else 'LANE LOST'
    model = re.sub(r'\[[^\]]*\]', '', model_label).strip()
    model = re.sub(r'\b(?:gpu|cuda|fp16|fp32)\b', '', model, flags=re.I).strip()
    model = ' '.join(model.split()) or 'DINOv2'
    pixels = (geometry.center - 500.) * width / 1000 if valid else None
    error = f'{pixels:+.0f} px' if pixels is not None else '--'
    telemetry = telemetry or {}
    speed = telemetry.get('commanded_speed')
    speed = f'{speed:.2f} m/s' if _finite(speed) else '--'
    command = 'Preview cmd' if telemetry.get('dry_run') is True else 'Cmd'
    rate = f'{lane_fps:.1f}' if _finite(lane_fps) and lane_fps >= 0 else '--'
    return f'{model}  |  {state}', f'Error: {error}    {command}: {speed}    Lane FPS: {rate}'


def _draw_roi(image, left, top, right):
    """Clearly mark the actual processing ROI on bright and dark track images."""
    color = (230, 70, 230)
    cv2.rectangle(image, (left, top), (right, len(image)-1), (20, 20, 20), 4)
    cv2.rectangle(image, (left, top), (right, len(image)-1), color, 2)
    x, y = left+8, min(top+22, len(image)-8)
    cv2.rectangle(image, (x-3, y-17), (x+38, y+4), (20, 20, 20), -1)
    cv2.putText(image, 'ROI', (x, y), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)


def compose_presentation(camera_bgr, segmentation, overlay):
    """Panels share one source image and prediction, rather than approximate topic sync."""
    h, w = camera_bgr.shape[:2]
    canvas = np.full((h+34, 3*w, 3), (24, 29, 37), np.uint8)
    for index, (title, image) in enumerate((('01  CAMERA', camera_bgr),
                    ('02  SEGMENTATION', segmentation), ('03  LANE TRACKING', overlay))):
        canvas[34:, index*w:(index+1)*w] = image
        cv2.putText(canvas, title, (index*w+14, 23), cv2.FONT_HERSHEY_SIMPLEX, .58, (235, 240, 245), 1, cv2.LINE_AA)
    return canvas


def render(rgb, gated, geometry, fps, roi_y_start=.48, requested=None,
           roi_x_start=0., roi_x_end=1., model_label='DINOv2 Teacher',
           style='presentation', telemetry=None, lane_fps=None):
    names = DEBUG_NAMES if requested is None else frozenset(requested)
    if not names <= DEBUG_NAMES or style != 'presentation':
        raise ValueError('Unknown debug image or visualization style')
    if not names:
        return {}
    triple = 'image_presentation' in names
    needed = (names - {'image_presentation'}) | ({'image_segmentation', 'image_lane_center'} if triple else set())
    result = {}
    h, w = gated.shape
    top = round(roi_y_start*(h-1))
    left, right = round(roi_x_start*(w-1)), round(roi_x_end*(w-1))
    for name, cls in (('yellow_mask', 1), ('white_mask', 2)):
        if name in needed:
            result[name] = ((gated == cls)*255).astype(np.uint8)
    if 'image_segmentation' in needed:
        image = np.full((h, w, 3), (12, 16, 21), np.uint8)
        image[gated == 1] = PALETTE[1]
        image[gated == 2] = PALETTE[2]
        _draw_roi(image, left, top, right)
        cv2.putText(image, 'Yellow boundary', (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .47, PALETTE[1], 1, cv2.LINE_AA)
        cv2.putText(image, 'White boundary', (12, 46), cv2.FONT_HERSHEY_SIMPLEX, .47, PALETTE[2], 1, cv2.LINE_AA)
        result['image_segmentation'] = image
    if needed & {'image_overlay', 'image_lane_center'}:
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        foreground = (gated == 1) | (gated == 2)
        if foreground.any():
            colors = np.array([PALETTE[k] for k in (0, 1, 2)], np.uint8)[gated[foreground]]
            image[foreground] = (.65*image[foreground]+.35*colors).astype(np.uint8)
        valid = geometry.state in (1, 2, 3) and _finite(geometry.center)
        if valid:
            draw_curve(image, geometry.center_points, (80, 225, 110))
        reference_x = min(w-1, round(w/2))
        reference_y = int(np.clip(geometry.reference_row, 0, h-1))
        for y in range(top, h, 20):
            cv2.line(image, (reference_x, y), (reference_x, min(y+11, h-1)), (235, 235, 235), 1)
        cv2.drawMarker(image, (reference_x, reference_y), (245, 245, 245), cv2.MARKER_CROSS, 13, 1)
        if valid:
            center_x = int(np.clip(round(geometry.center*w/1000), 0, w-1))
            cv2.circle(image, (center_x, reference_y), 5, (80, 225, 110), 2)
            cv2.arrowedLine(image, (reference_x, reference_y), (center_x, reference_y),
                            (0, 175, 245), 1, tipLength=.15)
        first, second = presentation_lines(geometry, w, telemetry, lane_fps, model_label)
        header = image[:58].copy()
        header[:] = (18, 23, 30)
        image[:58] = header
        scale = min(.56, max(.25, w/1450))
        color = (130, 230, 150) if valid else (120, 150, 255)
        cv2.putText(image, first, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        cv2.putText(image, second, (12, 47), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 242, 245), 1, cv2.LINE_AA)
        if not valid:
            reason = ('No supported center' if 'lookahead' in geometry.reason else
                      'Boundaries disagree' if 'contradictory' in geometry.reason else 'Lane not detected')
            cv2.rectangle(image, (0, h-30), (w-1, h-1), (18, 23, 30), -1)
            cv2.putText(image, reason, (12, h-10), cv2.FONT_HERSHEY_SIMPLEX, scale, (190, 200, 215), 1, cv2.LINE_AA)
        _draw_roi(image, left, top, right)
        for name in needed & {'image_overlay', 'image_lane_center'}:
            result[name] = image
    if triple:
        result['image_presentation'] = compose_presentation(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                              result['image_segmentation'], result['image_lane_center'])
    return {name: result[name] for name in names}
