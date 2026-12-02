"""Short current-frame holes must not erase a supported lane or invent a road."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from dinov2_model.compatibility import GEOMETRY_DEFAULTS, native_geometry, validate_geometry
from dinov2_model.lane_geometry import estimate
from dinov2_model.lane_observation import observe


def curved_lane(height=600, side='left'):
    width = round(height * 4 / 3)
    reference = round(.8 * (height - 1))
    mask = np.zeros((height, width), np.uint8)
    for y in range(round(.55 * (height - 1)), height):
        dy = (y - reference) * 600 / height
        center = (.5 + (.001 * dy * dy + .4 * dy) / 800) * width
        for cls, sign in ((1, -1), (2, 1)):
            if side == 'right':
                sign *= -1
            x = round(center + sign * .25 * width)
            mask[y, x - 3:x + 4] = cls
    return mask, reference


@pytest.mark.parametrize('height', [480, 600, 960])
@pytest.mark.parametrize('side', ['left', 'right'])
def test_patch_sized_gap_at_lookahead_keeps_the_current_curved_center(height, side):
    mask, reference = curved_lane(height, side)
    _, complete = native_geometry(mask, yellow_side=side)
    gap = round(20 * height / 600)
    low = reference - gap // 2
    mask[low:low + gap] = 0
    original = mask.copy()
    _, old = native_geometry(mask, yellow_side=side, maximum_boundary_gap=0.)
    gated, repaired = native_geometry(mask, yellow_side=side)
    assert old.state == 0 and old.center is None
    assert repaired.state == 2
    assert repaired.center == pytest.approx(complete.center, abs=1.)
    assert reference in repaired.yellow_gap_rows and reference in repaired.white_gap_rows
    assert np.array_equal(mask, original)
    assert not gated[low:low + gap].any()
    observation = observe(repaired, mask.shape[1], height, source_stamp_ns=12345)
    assert observation['valid'] and observation['source_stamp_ns'] == 12345
    assert observation['spatial_gap_repair']['lookahead_interpolated']


@pytest.mark.parametrize('missing_class,expected_state', [(1, 3), (2, 1)])
def test_one_boundary_can_have_a_small_gap_without_switching_to_an_offset(missing_class, expected_state):
    mask, reference = curved_lane()
    _, expected = native_geometry(mask)
    # Erase just one boundary at the control row.
    rows = mask[reference - 10:reference + 10]
    rows[rows == missing_class] = 0
    _, legacy = native_geometry(mask, maximum_boundary_gap=0.)
    _, repaired = native_geometry(mask)
    assert legacy.state == expected_state
    assert repaired.state == 2
    assert repaired.center == pytest.approx(expected.center, abs=1.)


def test_long_gap_and_missing_endpoint_still_have_no_usable_lane():
    mask, reference = curved_lane()
    for low, high in ((reference - 25, reference + 26), (reference - 10, 600),
                      (0, reference + 11)):
        broken = mask.copy()
        broken[low:high] = 0
        _, geometry = native_geometry(broken)
        assert geometry.state == 0 and geometry.center is None
        assert reference not in geometry.yellow_gap_rows


def test_short_gap_between_inconsistent_segments_is_not_bridged():
    mask, reference = curved_lane()
    mask[:] = 0
    for y in range(330, 600):
        if reference - 10 <= y < reference + 10:
            continue
        shift = 130 if y > reference else 0
        mask[y, 180 + shift:187 + shift] = 1
        mask[y, 580 + shift:587 + shift] = 2
    _, geometry = native_geometry(mask)
    assert geometry.state == 0 and geometry.center is None
    assert reference not in geometry.yellow_gap_rows


def test_interpolation_does_not_cross_opposite_color_evidence():
    mask, reference = curved_lane()
    rows = mask[reference - 10:reference + 10]
    rows[rows == 1] = 2
    _, geometry = native_geometry(mask)
    assert reference not in geometry.yellow_gap_rows


def test_sparse_patches_cannot_acquire_full_boundary_confidence():
    mask, _ = curved_lane()
    for y in range(330, 600):
        if (y - 330) % 32 >= 12:
            mask[y] = 0
    _, geometry = native_geometry(mask)
    assert geometry.state == 0 and geometry.center is None
    assert len(geometry.yellow_gap_rows) <= .15 * 270
    assert geometry.yellow_reliability <= 50 and geometry.white_reliability <= 50


def test_gap_repair_does_not_reuse_a_previous_frame_or_accept_reversed_boundaries():
    mask, reference = curved_lane()
    mask[reference - 10:reference + 10] = 0
    assert native_geometry(mask)[1].state == 2
    missing = native_geometry(np.zeros_like(mask))[1]
    assert missing.state == 0 and missing.center is None
    assert not missing.yellow_gap_rows and not missing.white_gap_rows
    wrong_direction = native_geometry(mask, yellow_side='right')[1]
    assert wrong_direction.state == 0 and wrong_direction.center is None


def test_local_fit_preserves_analytic_quadratic_center_without_gaps():
    mask, _ = curved_lane()
    original = native_geometry(mask, maximum_boundary_gap=0.)[1]
    repaired = native_geometry(mask)[1]
    assert repaired.state == original.state == 2
    assert repaired.center == pytest.approx(original.center, abs=1.)
    assert not repaired.yellow_gap_rows and not repaired.white_gap_rows


def test_saved_curved_gate4_masks_keep_a_usable_center_through_one_patch_holes():
    fixture = Path(__file__).parent / 'fixtures/curved_gate4_masks.npz'
    with np.load(fixture, allow_pickle=False) as data:
        masks = data['masks']
    both_boundaries = 0
    for mask in masks:
        full = native_geometry(mask)[1]
        assert full.state == 2
        broken = mask.copy()
        broken[full.reference_row - 10:full.reference_row + 10] = 0
        strict = native_geometry(broken, maximum_boundary_gap=0.)[1]
        gated, repaired = native_geometry(broken)
        assert strict.state == 0
        assert repaired.state in (1, 2, 3) and repaired.center is not None
        assert abs(repaired.center - full.center) < 20
        assert not gated[full.reference_row - 10:full.reference_row + 10].any()
        both_boundaries += repaired.state == 2
        broken[full.reference_row - 40:full.reference_row + 41] = 0
        assert native_geometry(broken)[1].state == 0
    assert both_boundaries >= 3


def test_installed_parameter_source_does_not_shadow_spatial_gap_defaults():
    class UniqueKeys(yaml.SafeLoader):
        pass

    def mapping(loader, node):
        pairs = loader.construct_pairs(node, deep=True)
        keys = [key for key, _ in pairs]
        assert len(keys) == len(set(keys)), 'Duplicate YAML keys can silently disable the repair'
        return dict(pairs)

    UniqueKeys.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    path = Path(__file__).parents[1] / 'config/dinov2_model.yaml'
    config = yaml.load(path.read_text(), Loader=UniqueKeys)['/**/dinov2_model']['ros__parameters']
    for key in ('maximum_boundary_gap', 'boundary_gap_fit_error'):
        assert config[key] == GEOMETRY_DEFAULTS[key]


@pytest.mark.parametrize('changes', [{'maximum_boundary_gap': -1.},
                                    {'maximum_boundary_gap': 49.},
                                    {'maximum_boundary_gap': float('nan')},
                                    {'boundary_gap_fit_error': 0.},
                                    {'boundary_gap_fit_error': float('inf')}])
def test_invalid_spatial_repair_settings_are_rejected(changes):
    with pytest.raises(ValueError):
        validate_geometry({**GEOMETRY_DEFAULTS, **changes})
