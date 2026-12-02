"""Reconstruct native-resolution masks from class probabilities, not enlarged labels."""
import cv2
import numpy as np


def validate_interpolation(mode):
    if mode not in ("nearest", "bilinear"):
        raise ValueError("mask_interpolation must be nearest or bilinear")


def preserve_connections(prediction, probability, cleaned_grid, gate, gate_support,
                         white_refine, white_min_probability, white_min_margin):
    """Repair interpolation splits only within an evidence-backed patch component.

    A half-occupancy contour of a cleaned component rounds its patch corners
    while preserving diagonal contacts at the normal camera scale. It is added
    only when that same component produced multiple native mask islands.
    """
    size = prediction.shape[1], prediction.shape[0]
    result = prediction.copy()
    for cls in (1, 2):
        eligible = cleaned_grid == cls
        if gate is not None:
            eligible &= gate
        if cls == 2 and white_refine:
            eligible &= ((probability[2] >= white_min_probability)
                         & (probability[2] - np.maximum(probability[0], probability[1]) >= white_min_margin))
        count, patch_labels = cv2.connectedComponents(eligible.astype(np.uint8), connectivity=8)
        fine_count, fine_labels = cv2.connectedComponents((result == cls).astype(np.uint8), connectivity=8)
        if fine_count <= 2:
            continue
        nearest_labels = cv2.resize(patch_labels.astype(np.float32), size,
                                    interpolation=cv2.INTER_NEAREST).astype(np.int32)
        for component in range(1, count):
            islands = np.unique(fine_labels[(nearest_labels == component) & (result == cls)])
            islands = islands[islands != 0]
            if len(islands) < 2:
                continue
            support = cv2.resize((patch_labels == component).astype(np.float32), size,
                                 interpolation=cv2.INTER_LINEAR) >= .5
            # A connector uses accepted patch evidence, not the diluted score at a corner.
            # Other colors and cells outside the cluster gate cannot be overwritten.
            result[support & gate_support & (result == 0)] = cls
    return result


def reconstruct_prediction(probability, cleaned_grid, shape, training_roi_top, gate=None,
                           white_refine=True, white_min_probability=.55, white_min_margin=.10,
                           preserve_mask_connectivity=True):
    """Bilinear score reconstruction constrained by patch cleanup and cluster-4 support.

    A cleaned class supports its immediate interpolation neighborhood, while the
    final label comes from interpolated neural scores. Large rejected regions
    cannot reappear. Gate support must be at least one half of the local blend.
    Optional repair preserves accepted patch connections that score interpolation
    would otherwise split. This does not add learned spatial resolution.
    """
    h, w = shape[:2]
    top = int(training_roi_top * h)
    if (h <= 0 or w <= 0 or not 0 <= top < h or cleaned_grid.ndim != 2
            or not cleaned_grid.size or probability.shape != (3, *cleaned_grid.shape)
            or not np.isfinite(probability).all() or not np.isin(cleaned_grid, [0, 1, 2]).all()):
        raise ValueError("Invalid crop, cleaned mask or class probability maps")
    if gate is not None and gate.shape != cleaned_grid.shape:
        raise ValueError("Cluster gate must match the prediction grid")
    if not isinstance(preserve_mask_connectivity, bool):
        raise ValueError("preserve_mask_connectivity must be a boolean")
    size = (w, h - top)
    scores = cv2.resize(np.moveaxis(probability, 0, -1), size, interpolation=cv2.INTER_LINEAR)
    scores = np.moveaxis(scores, -1, 0)
    prediction = scores.argmax(axis=0).astype(np.uint8)
    gate_support = (np.ones((h - top, w), bool) if gate is None else
                    cv2.resize(gate.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) >= .5)
    for cls in (1, 2):
        support = cv2.resize((cleaned_grid == cls).astype(np.float32), size,
                             interpolation=cv2.INTER_LINEAR) >= .25
        accepted = support & gate_support
        if cls == 2 and white_refine:
            # The interpolated score planes are strided views of an HWC image.
            # A two-plane maximum preserves the margin exactly and avoids a
            # much slower axis reduction over those native-resolution views.
            accepted &= ((scores[2] >= white_min_probability)
                         & (scores[2] - np.maximum(scores[0], scores[1]) >= white_min_margin))
        prediction[(prediction == cls) & ~accepted] = 0
    if preserve_mask_connectivity:
        prediction = preserve_connections(prediction, probability, cleaned_grid, gate, gate_support,
                                           white_refine, white_min_probability, white_min_margin)
    native = np.zeros((h, w), np.uint8)
    native[top:] = prediction
    return native
