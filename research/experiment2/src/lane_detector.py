# !/usr/bin/env python3
"""Lane detection from one camera frame (no ROS in here, so it can be tested anywhere).

Loads the trained head (train_head.py) and runs: crop and resize -> frozen DINOv2 ->
head -> patch mask -> lane centre. The ROS2 node in lane_node.py only moves images in and out.
"""
import cv2
import numpy as np

import lane_common as lc
from train_head import load_head

YELLOW_BGR, WHITE_BGR = (0, 255, 255), (255, 255, 255)


class LaneDetector:
    def __init__(self, head_path, yellow_side="left", half_width=0.30, band=4, smooth=0.5, layout=False):
        self.extractor, self.head, self.cfg = load_head(head_path)
        self.yellow_side, self.half_width, self.band = yellow_side, half_width, band
        self.layout = layout  # name the lines by their side (see lane_common.apply_layout)
        self.smooth = smooth  # 0 = no smoothing, closer to 1 = slower, steadier centre
        self._centre = None

    def process(self, img_bgr):
        """Returns dict: grid (gh, gw) mask, state, centre (-1..1 or None), crop."""
        import torch
        crop = lc.crop_resize(img_bgr, self.cfg["roi_top"], self.cfg["width"])
        feats = self.extractor.torch_features(lc.to_model_input([crop]))
        with torch.no_grad():
            grid = self.head(feats).argmax(1)[0].cpu().numpy().astype(np.uint8)
        if self.layout:
            grid = lc.apply_layout(grid, self.yellow_side)
        state, centre = lc.lane_centre(grid, self.yellow_side, self.half_width, self.band)
        if centre is None:
            self._centre = None
        else:
            self._centre = centre if self._centre is None else \
                self.smooth * self._centre + (1.0 - self.smooth) * centre
        return {"grid": grid, "state": state, "centre": self._centre, "crop": crop}

    @staticmethod
    def overlay(res):
        """Crop with the lane mask blended in and the lane centre drawn as a vertical line."""
        crop = res["crop"]
        h, w = crop.shape[:2]
        cmap = np.zeros_like(crop)
        grid = res["grid"]
        small = np.zeros(grid.shape + (3,), np.uint8)
        small[grid == 1] = YELLOW_BGR
        small[grid == 2] = WHITE_BGR
        cmap = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        out = cv2.addWeighted(crop, 0.55, cmap, 0.45, 0)
        if res["centre"] is not None:
            x = int(round((res["centre"] / 2.0 + 0.5) * w))
            cv2.line(out, (x, 0), (x, h - 1), (0, 0, 255), 2)
        cv2.line(out, (w // 2, h - 12), (w // 2, h - 1), (255, 128, 0), 2)
        return out
