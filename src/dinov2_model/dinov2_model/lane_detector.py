"""Trained DINOv2 head, optional cluster gate, and native-image lane geometry."""
from pathlib import Path
import cv2
import numpy as np

from . import lane_common as lc
from .compatibility import compatible_geometry, native_geometry
from .head_model import load_head
from .mask_reconstruction import reconstruct_prediction, validate_interpolation


def clean_grid(grid, purity=.65, close=3, min_patches=3, white_support=None, white_close=None):
    """Use the second experiment's blob vote, closing and small-component removal."""
    out = grid.copy()
    n, labels = cv2.connectedComponents((grid > 0).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        mask = labels == i
        yellow, white = int((grid[mask] == 1).sum()), int((grid[mask] == 2).sum())
        if max(yellow, white) / (yellow + white) >= purity:
            cls = 1 if yellow >= white else 2
            selected = mask if cls == 1 or white_support is None else mask & white_support
            out[selected] = cls
    for cls in (1, 2):
        size = white_close if cls == 2 and white_close is not None else close
        if size > 1:
            kernel = np.ones((size, size), np.uint8)
            closed = cv2.morphologyEx((out == cls).astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
            additions = closed & (out == 0)
            if cls == 2 and white_support is not None:
                additions &= white_support
            out[additions] = cls
    if min_patches > 1:
        for cls in (1, 2):
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                (out == cls).astype(np.uint8), connectivity=8)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < min_patches:
                    out[labels == i] = 0
    return out


def validate_white_refinement(enabled, minimum_probability, minimum_margin, close):
    if (not isinstance(enabled, bool) or not 0 <= minimum_probability <= 1
            or not 0 <= minimum_margin <= 1 or not isinstance(close, int)
            or isinstance(close, bool) or close < 1 or close % 2 != 1):
        raise ValueError("White refinement requires a boolean, probability/margin in [0,1], and an odd positive white_close")


def refine_grid(grid, probability, gate=None, purity=.65, close=3, min_patches=3,
                white_refine=True, white_min_probability=.55, white_min_margin=.10, white_close=1):
    """Constrain white cleanup using model evidence and the existing cluster gate."""
    validate_white_refinement(white_refine, white_min_probability, white_min_margin, white_close)
    if probability.shape != (3, *grid.shape) or not np.isfinite(probability).all():
        raise ValueError("Expected finite 3-class probability maps matching the prediction grid")
    if gate is not None and gate.shape != grid.shape:
        raise ValueError("Cluster gate must match the prediction grid")
    if not white_refine:
        return clean_grid(grid, purity, close, min_patches)
    support = ((probability[2] >= white_min_probability)
               & (probability[2] - probability[:2].max(axis=0) >= white_min_margin))
    if gate is not None:
        support &= gate
    filtered = grid.copy()
    filtered[(filtered == 2) & ~support] = 0
    result = clean_grid(filtered, purity, close, min_patches,
                        white_support=support, white_close=white_close)
    result[(result == 2) & ~support] = 0
    return result


class LaneDetector:
    def __init__(self, head_path, gate_kmeans=None, gate_cluster=4, temporal=0.,
                 close=3, min_patches=3, purity=.65, top_cut=0., backbone_path=None,
                 local_files_only=True, geometry_settings=None,
                 white_refine=True, white_min_probability=.55, white_min_margin=.10, white_close=1,
                 mask_interpolation="bilinear", preserve_mask_connectivity=True,
                 device='auto', use_amp=False, use_cuda_graph=False):
        validate_white_refinement(white_refine, white_min_probability, white_min_margin, white_close)
        validate_interpolation(mask_interpolation)
        if not isinstance(preserve_mask_connectivity, bool):
            raise ValueError("preserve_mask_connectivity must be a boolean")
        self.extractor, self.head, self.cfg = load_head(
            head_path, backbone_path=backbone_path, local_files_only=local_files_only,
            device=device, use_amp=use_amp, use_cuda_graph=use_cuda_graph)
        self.geometry_settings = geometry_settings or {}
        self.temporal, self._prob = temporal, None
        self.close, self.min_patches, self.purity = close, min_patches, purity
        self.top_cut = top_cut
        self.mask_interpolation = mask_interpolation
        self.preserve_mask_connectivity = preserve_mask_connectivity
        self.white_settings = dict(white_refine=white_refine, white_min_probability=white_min_probability,
                                   white_min_margin=white_min_margin, white_close=white_close)
        self.gate = None
        if gate_kmeans:
            import torch
            with np.load(Path(gate_kmeans) / "kmeans.npz", allow_pickle=False) as checkpoint:
                centers = checkpoint["centers"].astype(np.float32)
            if (centers.ndim != 2 or centers.shape[1] != self.cfg["in_ch"]
                    or not 0 <= gate_cluster < len(centers) or not np.isfinite(centers).all()):
                raise ValueError("Invalid k-means centers or gate_cluster")
            self.gate = (torch.as_tensor(centers, device=self.extractor.device), gate_cluster)

    def process(self, image_bgr):
        import torch
        crop = lc.crop_resize(image_bgr, self.cfg["roi_top"], self.cfg["width"])
        features = self.extractor.torch_features(lc.to_model_input([crop]))
        with torch.inference_mode():
            probability = self.head(features).softmax(1)
            if self.temporal > 0 and self._prob is not None and self._prob.shape == probability.shape:
                probability = self.temporal * self._prob + (1. - self.temporal) * probability
            self._prob = probability
            prediction = probability.argmax(1)
            lane_gate = None
            if self.gate is not None:
                n, channels, h, w = features.shape
                patches = features.permute(0, 2, 3, 1).reshape(-1, channels)
                patches = patches / (patches.norm(dim=1, keepdim=True) + 1e-6)
                centers = self.gate[0].to(patches.dtype)
                distance = ((patches ** 2).sum(1, keepdim=True) - 2 * patches @ centers.T
                            + (centers ** 2).sum(1)[None])
                lane_gate = distance.argmin(1).reshape(n, h, w) == self.gate[1]
                prediction = prediction * lane_gate
            grid = prediction[0].cpu().numpy().astype(np.uint8)
            scores = probability[0].float().cpu().numpy()
            gate = lane_gate[0].cpu().numpy() if lane_gate is not None else None
        if self.top_cut > 0:
            grid[:round(self.top_cut * grid.shape[0])] = 0
        white_input = int((grid == 2).sum())
        grid = refine_grid(grid, scores, gate, self.purity, self.close, self.min_patches,
                           **self.white_settings)
        if self.mask_interpolation == "bilinear":
            prediction = reconstruct_prediction(
                scores, grid, image_bgr.shape, self.cfg["roi_top"], gate=gate,
                preserve_mask_connectivity=self.preserve_mask_connectivity,
                **{k: self.white_settings[k] for k in ("white_refine", "white_min_probability", "white_min_margin")})
            # The explicit top cutoff remains a hard exclusion even after interpolation.
            top = int(self.cfg["roi_top"] * image_bgr.shape[0])
            if self.top_cut > 0:
                prediction[:top + round(self.top_cut * (image_bgr.shape[0] - top))] = 0
            gated, geometry = native_geometry(prediction, **self.geometry_settings)
        else:
            gated, geometry = compatible_geometry(
                grid, image_bgr.shape, self.cfg["roi_top"], **self.geometry_settings)
        return {"grid": grid, "gated": gated, "geometry": geometry, "crop": crop,
                "segmentation": {"white_input_patches": white_input,
                                  "white_final_patches": int((grid == 2).sum()),
                                  "mask_interpolation": self.mask_interpolation,
                                  "preserve_mask_connectivity": self.preserve_mask_connectivity,
                                  "native_white_pixels": int((gated == 2).sum()),
                                  "native_yellow_pixels": int((gated == 1).sum())},
                "state": geometry.state,
                "centre": None if geometry.center is None else geometry.center / 500. - 1.}

    def reset(self):
        self._prob = None
