#!/usr/bin/env python3
"""Lane detection from one camera frame (no ROS in here, so it can be tested anywhere).

Loads the trained head (train_head.py) and runs: crop and resize -> frozen DINOv2 ->
head -> patch mask -> lane centre. The ROS2 node in lane_node.py only moves images in and out.
"""
import cv2
import numpy as np

import lane_common as lc
from train_head import load_head

YELLOW_BGR, WHITE_BGR = (0, 255, 255), (255, 255, 255)


def clean_grid(grid, purity=0.65, close=3, min_patches=3):
    """Blob vote (a connected blob takes its majority colour), closing of gaps, removal of tiny blobs."""
    out = grid.copy()
    n, lab = cv2.connectedComponents((grid > 0).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        m = lab == i
        ny, nw = int((grid[m] == 1).sum()), int((grid[m] == 2).sum())
        if max(ny, nw) / (ny + nw) >= purity:
            out[m] = 1 if ny >= nw else 2
    if close > 1:
        k = np.ones((close, close), np.uint8)
        for cls in (1, 2):
            closed = cv2.morphologyEx((out == cls).astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
            out[closed & (out == 0)] = cls
    if min_patches > 1:
        for cls in (1, 2):
            n, lab, st, _ = cv2.connectedComponentsWithStats((out == cls).astype(np.uint8), connectivity=8)
            for i in range(1, n):
                if st[i, cv2.CC_STAT_AREA] < min_patches:
                    out[lab == i] = 0
    return out


class LaneDetector:
    def __init__(self, head_path, yellow_side="left", half_width=0.30, band=4, smooth=0.5, layout=False,
                 gate_kmeans=None, gate_cluster=4, temporal=0.5, close=3, min_patches=3, purity=0.65, top_cut=0.0):
        self.extractor, self.head, self.cfg = load_head(head_path)
        self.yellow_side, self.half_width, self.band = yellow_side, half_width, band
        self.layout = layout          # name the lines by their side (see lane_common.apply_layout)
        self.smooth = smooth          # 0 = no smoothing, closer to 1 = slower, steadier centre
        self._centre = None
        self.temporal, self._prob = temporal, None      # blend of the previous frame's class probabilities
        self.close, self.min_patches, self.purity = close, min_patches, purity
        self.top_cut = top_cut        # fraction of the crop height (from the top) where the mask is cleared: far rows are unreliable
        self.gate = None              # (centres tensor, cluster id): keep predictions only on DINOv2 line-cluster patches
        if gate_kmeans:
            import torch
            from pathlib import Path
            cen = np.load(Path(gate_kmeans) / "kmeans.npz")["centers"].astype(np.float32)
            self.gate = (torch.as_tensor(cen, device=self.extractor.device), int(gate_cluster))

    def process(self, img_bgr):
        """Returns dict: grid (gh, gw) mask, state, centre (-1..1 or None), crop."""
        import torch
        crop = lc.crop_resize(img_bgr, self.cfg["roi_top"], self.cfg["width"])
        feats = self.extractor.torch_features(lc.to_model_input([crop]))
        with torch.no_grad():
            prob = self.head(feats).softmax(1)
            if self.temporal > 0 and self._prob is not None and self._prob.shape == prob.shape:
                prob = self.temporal * self._prob + (1.0 - self.temporal) * prob
            self._prob = prob
            pred = prob.argmax(1)
            if self.gate is not None:
                n_, c_, h_, w_ = feats.shape
                x = feats.permute(0, 2, 3, 1).reshape(-1, c_)
                x = x / (x.norm(dim=1, keepdim=True) + 1e-6)
                cen = self.gate[0].to(x.dtype)
                dist = (x ** 2).sum(1, keepdim=True) - 2 * x @ cen.T + (cen ** 2).sum(1)[None]
                pred = pred * (dist.argmin(1).reshape(n_, h_, w_) == self.gate[1])
            grid = pred[0].cpu().numpy().astype(np.uint8)
        if self.top_cut > 0:
            grid[:int(round(self.top_cut * grid.shape[0]))] = 0
        grid = clean_grid(grid, self.purity, self.close, self.min_patches)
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