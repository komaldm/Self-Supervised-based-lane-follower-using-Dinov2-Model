#!/usr/bin/env python3
"""Shared preprocessing and DINOv2 patch-feature extraction.

The training scripts and, later, the ROS2 lane node import this module, so the
offline and online preprocessing stay identical (crop, resize, colour order,
normalisation).
"""
import cv2
import numpy as np

PATCH = 14
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_resize(img_bgr, roi_top=0.4, width=560):
    """Drop the top `roi_top` of the frame, then resize to `width` keeping the aspect ratio.

    Width and height both end up multiples of the ViT patch size (14).
    """
    if width % PATCH:
        raise ValueError(f"width must be a multiple of {PATCH}")
    h, w = img_bgr.shape[:2]
    crop = img_bgr[int(roi_top * h):]
    ch, cw = crop.shape[:2]
    scale = width / cw
    new_h = max(PATCH, int(round(ch * scale / PATCH)) * PATCH)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(crop, (width, new_h), interpolation=interp)


def to_model_input(imgs_bgr):
    """Equally sized BGR uint8 images -> float32 array (N, 3, H, W), ImageNet-normalised RGB."""
    rgb = np.stack([cv2.cvtColor(i, cv2.COLOR_BGR2RGB) for i in imgs_bgr]).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))


class Dinov2Extractor:
    """Frozen DINOv2 backbone returning one feature vector per 14x14 patch.

    Calling it with an (N, 3, H, W) float32 array returns (N, H/14, W/14, C).
    """

    def __init__(self, name="facebook/dinov2-small", device=None, local_files_only=True,
                 use_amp=False, use_cuda_graph=False):
        import hashlib
        import json
        from pathlib import Path
        import torch
        from transformers import AutoModel

        manifest = Path(name) / "provenance.json"
        if manifest.is_file():
            for filename, expected in json.loads(manifest.read_text())["sha256"].items():
                if filename not in ("config.json", "model.safetensors"):
                    continue
                if hashlib.sha256((manifest.parent / filename).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Backbone SHA256 mismatch: {filename}")
        self.torch = torch
        requested = str(device) if device is not None else 'auto'
        if requested not in ('auto', 'cpu', 'cuda'):
            raise ValueError('device must be auto, cpu or cuda')
        if not isinstance(use_amp, bool):
            raise ValueError('use_amp must be a boolean')
        if not isinstance(use_cuda_graph, bool):
            raise ValueError('use_cuda_graph must be a boolean')
        available = torch.cuda.is_available()
        if requested == 'cuda' and not available:
            raise RuntimeError('CUDA requested but unavailable. Select the CUDA Python environment and check nvidia-smi.')
        self.device = torch.device('cuda' if requested == 'cuda' or requested == 'auto' and available else 'cpu')
        self.use_amp = use_amp and self.device.type == 'cuda'
        if use_cuda_graph and (self.device.type != 'cuda' or use_amp):
            raise ValueError('use_cuda_graph requires CUDA FP32: device:=cuda use_amp:=false')
        self.use_cuda_graph = use_cuda_graph
        self._graph = self._graph_input = self._graph_output = None
        self.graph_captures = 0
        if self.device.type == 'cuda' and not self.use_amp:
            # FP32 is the default comparison against the existing CPU pipeline.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.model = AutoModel.from_pretrained(
            name, local_files_only=local_files_only, trust_remote_code=False,
            attn_implementation="eager").to(self.device).eval()
        self.model.requires_grad_(False)
        if self.model.config.hidden_size != 384 or self.model.config.patch_size != PATCH:
            raise ValueError("Expected DINOv2-small: 384 features, patch size 14")

    def __call__(self, batch_np):
        t = self.torch.from_numpy(batch_np).to(self.device)
        n, _, h, w = t.shape
        gh, gw = h // PATCH, w // PATCH
        with self.torch.no_grad(), self.torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            tokens = self.model(pixel_values=t).last_hidden_state  # (N, CLS [+registers] + patches, C)
        patches = tokens[:, -gh * gw:, :]  # keeps only the patch tokens
        return patches.reshape(n, gh, gw, -1).float().cpu().numpy()

    def torch_features(self, batch_np):
        """(N, 3, H, W) float32 array -> (N, C, H/14, W/14) float32 tensor on the model's device.

        No gradients; optional fp16 autocast on CUDA. Training, prediction and the ROS2 node all use
        this one path, so the head always sees the same kind of features.
        """
        if self.use_cuda_graph:
            return self._graph_features(batch_np)
        t = self.torch.from_numpy(batch_np).to(self.device)
        n, _, h, w = t.shape
        gh, gw = h // PATCH, w // PATCH
        dev = str(self.device).split(":")[0]
        with self.torch.no_grad(), self.torch.autocast(device_type=dev, enabled=self.use_amp):
            tokens = self.model(pixel_values=t).last_hidden_state
        patches = tokens[:, -gh * gw:, :].float()
        return patches.reshape(n, gh, gw, -1).permute(0, 3, 1, 2).contiguous()

    def _graph_forward(self, tensor):
        with self.torch.inference_mode():
            n, _, h, w = tensor.shape
            gh, gw = h//PATCH, w//PATCH
            tokens = self.model(pixel_values=tensor).last_hidden_state
            return tokens[:, -gh*gw:, :].float().reshape(n, gh, gw, -1).permute(0, 3, 1, 2).contiguous()

    def _graph_features(self, batch_np):
        """One cached input shape; replay uses the same FP32 model operations.

        The returned scratch tensor is valid until the next replay. Deployment
        consumes it in the head/gate before taking another camera frame.
        """
        torch = self.torch
        cpu = torch.from_numpy(batch_np)
        if self._graph is None or self._graph_input.shape != cpu.shape or self._graph_input.dtype != cpu.dtype:
            self._graph = self._graph_input = self._graph_output = None
            self._graph_input = cpu.to(self.device)
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._graph_forward(self._graph_input)
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._graph_output = self._graph_forward(self._graph_input)
            self._graph = graph
            self.graph_captures += 1
        else:
            self._graph_input.copy_(cpu)
        self._graph.replay()
        return self._graph_output


def featurize(extractor, imgs_bgr):
    """Patch features for a list of preprocessed images, returned in input order.

    Images are grouped by size, so frames of different resolutions still work.
    """
    out = [None] * len(imgs_bgr)
    groups = {}
    for i, im in enumerate(imgs_bgr):
        groups.setdefault(im.shape[:2], []).append(i)
    for idxs in groups.values():
        feats = extractor(to_model_input([imgs_bgr[i] for i in idxs]))
        for j, i in enumerate(idxs):
            out[i] = feats[j]
    return out


def lane_centre(grid, yellow_side="left", half_width=0.30, band=4, min_cells=2):
    """Lane centre from a patch mask (0 other, 1 yellow, 2 white).

    For each colour, the lowest `band` image rows that contain it are used and the mean
    column of its patches gives the line position (0 = left edge, 1 = right edge).
    Both lines  -> centre is their midpoint.
    One line    -> centre is `half_width` (fraction of the image width) away from it,
                   towards the lane. `yellow_side` says on which side of the lane the
                   yellow line lies ("left" in the normal sessions, "right" in the inverse ones).

    Returns (state, centre) with state 0 none, 1 yellow only, 2 both, 3 white only, and
    centre in [-1, 1] (0 = image centre, negative = lane centre to the left), or None.
    """
    gh, gw = grid.shape

    def position(cls):
        rows = np.nonzero((grid == cls).any(axis=1))[0]
        if rows.size == 0:
            return None
        rows = rows[-band:]
        ys, xs = np.nonzero(grid[rows] == cls)
        if xs.size < min_cells:
            return None
        return float((xs + 0.5).mean() / gw)

    xy, xw = position(1), position(2)
    sign = 1.0 if yellow_side == "left" else -1.0     # direction from the yellow line into the lane
    if xy is not None and xw is not None:
        state, c = 2, 0.5 * (xy + xw)
    elif xy is not None:
        state, c = 1, xy + sign * half_width
    elif xw is not None:
        state, c = 3, xw - sign * half_width
    else:
        return 0, None
    return state, float(np.clip((c - 0.5) * 2.0, -1.0, 1.0))


def apply_layout(grid, yellow_side="left", band=4, min_gap=0.15, reach=None):
    """Name the lines by where they are, not by what the network says.

    On this track the yellow line is always on one side of the lane and the white line on the
    other. Look at the line blobs that reach the bottom of the mask (the near ones), sort them by
    horizontal position and cut at the widest gap. If that gap is at least `min_gap` of the image
    width there are two lines: the left group takes the colour of `yellow_side` and the right group
    the other colour. Whole blobs are relabelled, so a line is never half yellow, half white.
    With a single line, or with far blobs only, nothing changes (the network's label is kept).
    `reach` limits the relabelling to the lowest `reach` rows of each blob, so a far line of the
    other colour that touches the blob is left alone (None = relabel the whole blob).
    """
    gh, gw = grid.shape
    line = grid > 0
    if not line.any():
        return grid
    n, lab = cv2.connectedComponents(line.astype(np.uint8), connectivity=8)
    bottom = np.nonzero(line.any(axis=1))[0].max()
    near, pos = [], []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if ys.max() < bottom - 2 * band:          # far blob: not used for the decision
            continue
        low = ys >= ys.max() - band + 1
        near.append(i)
        pos.append(float((xs[low] + 0.5).mean() / gw))
    if len(near) < 2:
        return grid
    order = np.argsort(pos)
    p = np.array(pos)[order]
    k = int(np.argmax(np.diff(p)))
    if p[k + 1] - p[k] < min_gap:
        return grid
    left_cls, right_cls = (1, 2) if yellow_side == "left" else (2, 1)
    out = grid.copy()
    for rank, idx in enumerate(order):
        m = lab == near[idx]
        if reach is not None:
            m[: int(np.nonzero(m.any(axis=1))[0].max()) - reach + 1] = False
        out[m] = left_cls if rank <= k else right_cls
    return out
