"""White cleanup must not invent broad regions outside gated model support."""
import numpy as np
import pytest

from dinov2_model.lane_detector import clean_grid, refine_grid, validate_white_refinement


def evidence(grid):
    scores = np.zeros((3, *grid.shape), np.float32)
    scores[0] = .96
    scores[1:] = .02
    for cls in (1, 2):
        mask = grid == cls
        scores[:, mask] = .02
        scores[cls, mask] = .96
    return scores


def test_white_closing_cannot_fill_a_high_probability_cell_outside_gate():
    grid = np.zeros((9, 11), np.uint8)
    grid[2:7, 4:7] = 2
    grid[4, 5] = 0
    gate = grid > 0
    scores = evidence(grid)
    scores[:, 4, 5] = [.02, .02, .96]
    assert clean_grid(grid, close=3, min_patches=1)[4, 5] == 2
    refined = refine_grid(grid, scores, gate, close=3, min_patches=1, white_close=3)
    assert refined[4, 5] == 0
    assert not ((refined == 2) & ~gate).any()


def test_weak_white_is_removed_but_confident_yellow_and_white_remain():
    grid = np.zeros((9, 13), np.uint8)
    grid[2:7, 2] = 1
    grid[2:7, 8] = 2
    grid[4, 10] = 2
    scores = evidence(grid)
    scores[:, 4, 10] = [.30, .25, .45]
    refined = refine_grid(grid, scores, grid > 0, close=1, min_patches=1)
    assert refined[4, 10] == 0
    assert np.all(refined[2:7, 2] == 1)
    assert np.all(refined[2:7, 8] == 2)
    assert np.array_equal(grid[2:7, 8], np.full(5, 2))


def test_probability_margin_rejects_ambiguous_white():
    grid = np.full((3, 3), 2, np.uint8)
    scores = np.empty((3, 3, 3), np.float32)
    scores[:] = np.array([.40, .10, .50])[:, None, None]
    refined = refine_grid(grid, scores, close=1, min_patches=1,
                          white_min_probability=.45, white_min_margin=.20)
    assert not refined.any()


def test_white_majority_vote_does_not_recolor_a_yellow_tip_without_white_evidence():
    grid = np.zeros((7, 9), np.uint8)
    grid[2:5, 3:6] = 2
    grid[2, 3] = 1
    scores = evidence(grid)
    assert clean_grid(grid, close=1, min_patches=1)[2, 3] == 2
    refined = refine_grid(grid, scores, grid > 0, close=1, min_patches=1)
    assert refined[2, 3] == 1


def test_disabling_refinement_restores_legacy_cleanup_exactly():
    rng = np.random.default_rng(42)
    for _ in range(8):
        grid = rng.integers(0, 3, (18, 40), dtype=np.uint8)
        original = grid.copy()
        actual = refine_grid(grid, evidence(grid), grid > 0, white_refine=False)
        assert np.array_equal(actual, clean_grid(grid))
        assert np.array_equal(grid, original)


@pytest.mark.parametrize("kwargs", [
    {"minimum_probability": -.1}, {"minimum_probability": 1.1},
    {"minimum_margin": float("nan")}, {"close": 0}, {"close": 2}, {"enabled": "true"},
])
def test_invalid_white_refinement_settings_fail(kwargs):
    settings = dict(enabled=True, minimum_probability=.55, minimum_margin=.10, close=1)
    settings.update(kwargs)
    with pytest.raises(ValueError):
        validate_white_refinement(**settings)
