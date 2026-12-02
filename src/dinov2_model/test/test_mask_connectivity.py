"""Prevent the diagonal patch-to-pixel connectivity regression."""
import cv2
import numpy as np
import pytest

from dinov2_model.mask_reconstruction import reconstruct_prediction


def diagonal_scene(cls):
    grid = np.zeros((6, 6), np.uint8)
    scores = np.full((3, 6, 6), .05, np.float32)
    scores[0] = .90
    for row in range(6):
        grid[row, row] = cls
        scores[:, row, row] = .05
        scores[0, row, row] = .30
        scores[cls, row, row] = .65
    return grid, scores


def components(prediction, cls):
    return cv2.connectedComponents((prediction == cls).astype(np.uint8), connectivity=8)[0] - 1


@pytest.mark.parametrize("cls", [1, 2])
def test_diagonally_connected_patches_remain_one_smooth_component(cls):
    grid, scores = diagonal_scene(cls)
    broken = reconstruct_prediction(scores, grid, (120, 120), 0., gate=grid > 0,
                                    preserve_mask_connectivity=False)
    repaired = reconstruct_prediction(scores, grid, (120, 120), 0., gate=grid > 0)
    assert components(broken, cls) == 6
    assert components(repaired, cls) == 1
    assert np.all(repaired[broken == cls] == cls)
    assert (repaired == cls).sum() < np.repeat(np.repeat(grid == cls, 20, 0), 20, 1).sum()


@pytest.mark.parametrize("cls", [1, 2])
def test_gate_rejected_patch_keeps_two_separate_line_components(cls):
    grid, scores = diagonal_scene(cls)
    gate = grid > 0
    gate[3, 3] = False
    repaired = reconstruct_prediction(scores, grid, (120, 120), 0., gate=gate)
    assert components(repaired, cls) == 2
    gate_support = cv2.resize(gate.astype(np.float32), (120, 120), interpolation=cv2.INTER_LINEAR)
    assert not ((repaired == cls) & (gate_support < .5)).any()


def test_weak_white_bridge_cannot_connect_separate_confident_regions():
    grid, scores = diagonal_scene(2)
    scores[:, 3, 3] = [.40, .08, .52]
    repaired = reconstruct_prediction(scores, grid, (120, 120), 0., gate=grid > 0)
    assert components(repaired, 2) == 2


def test_connectivity_repair_cannot_invent_a_line_without_native_seeds():
    grid = np.ones((6, 6), np.uint8)
    scores = np.full((3, 6, 6), .05, np.float32)
    scores[0] = .90
    assert not reconstruct_prediction(scores, grid, (120, 120), 0.).any()


def test_repair_never_overwrites_existing_color_labels():
    grid, scores = diagonal_scene(1)
    for row in range(6):
        column = 5 - row
        grid[row, column] = 2
        scores[:, row, column] = [.30, .05, .65]
    before = reconstruct_prediction(scores, grid, (120, 120), 0., gate=grid > 0,
                                     preserve_mask_connectivity=False)
    after = reconstruct_prediction(scores, grid, (120, 120), 0., gate=grid > 0)
    assert np.array_equal(after[before != 0], before[before != 0])


@pytest.mark.parametrize("value", ["true", 1, None])
def test_connectivity_switch_must_be_boolean(value):
    grid, scores = diagonal_scene(1)
    with pytest.raises(ValueError, match="preserve_mask_connectivity"):
        reconstruct_prediction(scores, grid, (120, 120), 0., preserve_mask_connectivity=value)
