"""Regression checks for score reconstruction, evidence gates, and contour sampling."""
import cv2
import numpy as np
import pytest

from dinov2_model.compatibility import native_geometry, restore_prediction
from dinov2_model.mask_reconstruction import reconstruct_prediction, validate_interpolation


def scores_for(grid):
    scores = np.full((3, *grid.shape), .02, np.float32)
    for cls in (0, 1, 2):
        scores[cls, grid == cls] = .96
    return scores


def test_same_patch_labels_with_different_scores_give_different_pixel_boundaries():
    grid = np.array([[0, 1]], np.uint8)
    confident = np.array([[[.98, .01]], [[.01, .98]], [[.01, .01]]], np.float32)
    uncertain = np.array([[[.50, .01]], [[.49, .98]], [[.01, .01]]], np.float32)
    assert np.array_equal(confident.argmax(0), uncertain.argmax(0))
    first = reconstruct_prediction(confident, grid, (20, 80), 0.)
    second = reconstruct_prediction(uncertain, grid, (20, 80), 0.)
    assert not np.array_equal(first, second)
    assert np.flatnonzero(second[10] == 1).min() < np.flatnonzero(first[10] == 1).min()


def test_diagonal_contour_varies_between_original_patch_rows():
    grid = np.zeros((5, 5), np.uint8)
    for row in range(5):
        grid[row, max(0, 4-row):] = 1
    dense = reconstruct_prediction(scores_for(grid), grid, (100, 100), 0.)
    nearest = restore_prediction(grid, (100, 100), 0.)
    def edge_positions(prediction):
        return {int(np.flatnonzero(row == 1)[0]) for row in prediction if np.any(row == 1)}
    assert len(edge_positions(dense)) > 3 * len(edge_positions(nearest))
    assert set(np.unique(dense)) <= {0, 1}


def test_crop_is_restored_at_native_size_without_evidence_above_it():
    grid = np.ones((18, 40), np.uint8)
    prediction = reconstruct_prediction(scores_for(grid), grid, (600, 800), .4)
    assert prediction.shape == (600, 800)
    assert not prediction[:240].any()
    assert np.all(prediction[240:] == 1)


def test_rejected_patch_regions_and_neural_background_cannot_reappear():
    grid = np.zeros((5, 5), np.uint8)
    white_scores = scores_for(np.full_like(grid, 2))
    assert not reconstruct_prediction(white_scores, grid, (100, 100), 0.).any()
    white_grid = np.full_like(grid, 2)
    background_scores = scores_for(np.zeros_like(grid))
    assert not reconstruct_prediction(background_scores, white_grid, (100, 100), 0.).any()


def test_cluster_gate_and_white_probability_margin_remain_hard_constraints():
    grid = np.full((5, 5), 2, np.uint8)
    gate = np.ones_like(grid, bool)
    gate[:, 2:] = False
    predicted = reconstruct_prediction(scores_for(grid), grid, (100, 100), 0., gate)
    support = cv2.resize(gate.astype(np.float32), (100, 100), interpolation=cv2.INTER_LINEAR)
    assert not ((predicted == 2) & (support < .5)).any()
    assert np.any(predicted[:, :20] == 2)
    weak = np.empty((3, 5, 5), np.float32)
    weak[:] = np.array([.40, .08, .52])[:, None, None]
    assert not reconstruct_prediction(weak, grid, (100, 100), 0.).any()


@pytest.mark.parametrize("side", ["left", "right"])
def test_both_directions_keep_center_units_and_class_identity(side):
    grid = np.zeros((18, 40), np.uint8)
    yellow, white = (8, 30) if side == "left" else (30, 8)
    grid[:, yellow:yellow+2] = 1
    grid[:, white:white+2] = 2
    prediction = reconstruct_prediction(scores_for(grid), grid, (600, 800), .4, grid > 0)
    _, geometry = native_geometry(prediction, yellow_side=side)
    assert geometry.state == 2 and geometry.center == pytest.approx(500, abs=2)
    assert np.all(prediction[500, yellow*20+5:yellow*20+15] == 1)
    assert np.all(prediction[500, white*20+5:white*20+15] == 2)


@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
def test_supported_interpolation_modes(mode):
    validate_interpolation(mode)


@pytest.mark.parametrize("mode", ["blur", "bicubic", "", 1])
def test_invalid_interpolation_modes_fail(mode):
    with pytest.raises(ValueError, match="mask_interpolation"):
        validate_interpolation(mode)
