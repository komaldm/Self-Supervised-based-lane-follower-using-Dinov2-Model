"""Speed/steering envelopes and timestamp behaviour of the adaptive controller."""
import math

import pytest

from turtlebot3_autorace_mission.adaptive_lane import AdaptiveLane, AdaptiveSettings

EPOCH = 1_800_000_000_000_000_000


def observation(now, error=0., far=None, near=None, state=2, age=.02):
    return {'schema_version': 1, 'measurement_space': 'uncalibrated_camera_image',
            'source_stamp_ns': EPOCH+round((now-age)*1e9), 'valid': True, 'fresh': True,
            'unique_lane_publisher': True, 'state': state, 'lookahead_error_units': error,
            'lookahead_row': 480, 'near': {'row': 560, 'error_units': error if near is None else near},
            'far': {'row': 400, 'error_units': error if far is None else far},
            'centerline_samples': [{'row': 480, 'error_units': error}]}


def run(engine, seconds=3., period=.1, start=1., **scene):
    next_frame = start
    result = None
    for i in range(round(seconds/.02)):
        now = start+i*.02
        ros = EPOCH+round(now*1e9)
        if now >= next_frame-1e-8:
            engine.update(observation(now, **scene), now, ros)
            next_frame = now+period
        result = engine.tick(now, ros)
    return result


def test_straight_reaches_configured_ceiling_with_acceleration_ramp():
    engine = AdaptiveLane()
    v, w, _ = run(engine)
    assert v == pytest.approx(.20)
    assert w == 0.
    slow_start = AdaptiveLane(AdaptiveSettings(acceleration=.20))
    assert run(slow_start, seconds=.2)[0] <= .04


def test_fresh_high_rate_straight_can_reach_burger_ceiling_when_requested():
    engine = AdaptiveLane(AdaptiveSettings(cruise_speed=.22))
    assert run(engine, period=.06)[0] == pytest.approx(.22)


def test_turn_is_detected_before_lookahead_center_error_grows():
    engine = AdaptiveLane()
    run(engine)
    v, w, detail = run(engine, start=4., seconds=.1, error=0., far=80.)
    assert v <= engine.cfg.turn_speed
    assert w < 0  # far center moves right -> clockwise steering
    assert detail['turn_risk'] == 1.
    assert detail['center_error'] == 0.


@pytest.mark.parametrize('error,sign', [(80., -1), (-80., 1)])
def test_original_autorace_steering_sign_is_preserved(error, sign):
    v, w, _ = run(AdaptiveLane(), error=error)
    assert v > 0 and sign*w > 0


def test_latency_and_low_frame_rate_reduce_speed_without_a_forced_floor():
    fresh, old, slow = AdaptiveLane(), AdaptiveLane(), AdaptiveLane()
    assert run(old, age=.6)[0] < run(fresh)[0]
    assert run(slow, period=.26)[0] < .10


def test_invalid_stale_and_lost_lane_stop_and_new_data_restarts_ramp():
    engine = AdaptiveLane(AdaptiveSettings(acceleration=.20))
    run(engine)
    assert engine.tick(5., EPOCH+5_000_000_000)[:2] == (0., 0.)
    engine.update(observation(5.1), 5.1, EPOCH+5_100_000_000)
    assert engine.tick(5.1, EPOCH+5_100_000_000)[0] <= .02
    bad = observation(5.2);bad['valid'] = False
    assert not engine.update(bad, 5.2, EPOCH+5_200_000_000)
    assert engine.tick(5.2, EPOCH+5_200_000_000)[:2] == (0., 0.)


def test_old_and_duplicate_frames_do_not_change_the_current_observation():
    engine = AdaptiveLane()
    good = observation(2., error=10.)
    assert engine.update(good, 2., EPOCH+2_000_000_000)
    old = observation(1.9, error=300.)
    assert not engine.update(old, 2.1, EPOCH+2_100_000_000)
    assert not engine.update(good, 2.1, EPOCH+2_100_000_000)
    assert engine.error == 10. and engine.dropped_old_frames == 2


def test_future_timestamp_does_not_poison_ordering_watermark():
    engine = AdaptiveLane()
    assert not engine.update(observation(20.), 1., EPOCH+1_000_000_000)
    assert engine.last_stamp == 0
    assert engine.update(observation(1.1), 1.1, EPOCH+1_100_000_000)


def test_single_boundary_missing_preview_and_external_stop():
    engine = AdaptiveLane()
    assert run(engine, state=1)[0] <= engine.cfg.single_boundary_speed
    engine.speed_limit = 0.
    assert engine.tick(4., EPOCH+4_000_000_000)[:2] == (0., 0.)
    engine = AdaptiveLane()
    sample = observation(2.);sample['far'] = None
    engine.update(sample, 2., EPOCH+2_000_000_000)
    for i in range(10):
        now = 2.+i*.02
        v, _, _ = engine.tick(now, EPOCH+round(now*1e9))
        assert v <= engine.cfg.uncertain_speed


def test_small_straight_heading_noise_does_not_latch_the_old_75_percent_cap():
    engine = AdaptiveLane(AdaptiveSettings(cruise_speed=.22))
    speed, _, detail = run(engine, period=.06, near=-10., far=10.)
    assert speed > .21
    assert detail['turn_risk'] == 0.


def test_missing_exact_near_row_uses_supported_centerline_points():
    engine = AdaptiveLane()
    for i in range(150):
        now = 1.+i*.02
        sample = observation(now)
        sample['near'] = {'row': 560, 'error_units': None}
        sample['centerline_samples'].append({'row': 520, 'error_units': 0.})
        engine.update(sample, now, EPOCH+round(now*1e9))
        speed, _, detail = engine.tick(now, EPOCH+round(now*1e9))
    assert detail['preview_quality'] == 'three_point'
    assert speed == pytest.approx(engine.cfg.cruise_speed)
    assert detail['near_error'] == 0.


def test_supported_two_point_preview_has_its_own_speed_cap():
    engine = AdaptiveLane(AdaptiveSettings(partial_preview_speed=.12))
    for i in range(150):
        now = 1.+i*.02
        sample = observation(now);sample['near'] = None
        engine.update(sample, now, EPOCH+round(now*1e9))
        speed, _, detail = engine.tick(now, EPOCH+round(now*1e9))
    assert detail['preview_quality'] == 'two_point'
    assert speed == pytest.approx(engine.cfg.partial_preview_speed)
    assert speed > engine.cfg.uncertain_speed


def test_stop_telemetry_distinguishes_large_error_zero_limit_and_bad_geometry():
    engine = AdaptiveLane()
    sample = observation(2., error=470.)
    assert engine.update(sample, 2., EPOCH+2_000_000_000)
    speed, angular, detail = engine.tick(2., EPOCH+2_000_000_000)
    assert (speed, angular) == (0., 0.)
    assert detail['reason'] == 'center error exceeds stop_error'
    assert detail['center_error'] == 470.
    engine = AdaptiveLane();engine.speed_limit = 0.
    engine.update(observation(2.), 2., EPOCH+2_000_000_000)
    assert engine.tick(2., EPOCH+2_000_000_000)[2]['reason'] == 'zero external speed limit'
    bad = observation(2.1);bad.update(valid=False, state=0, reason='no supported in-frame center at lookahead')
    engine.update(bad, 2.1, EPOCH+2_100_000_000)
    detail = engine.tick(2.1, EPOCH+2_100_000_000)[2]
    assert 'no supported in-frame center' in detail['reason']
    assert detail['rejected_observation']['state'] == 0


def test_return_from_large_error_stop_resets_derivative_before_restarting():
    engine = AdaptiveLane()
    engine.update(observation(2., error=470.), 2., EPOCH+2_000_000_000)
    engine.tick(2., EPOCH+2_000_000_000)
    engine.update(observation(2.1), 2.1, EPOCH+2_100_000_000)
    assert engine.error_rate == 0.
    assert engine.tick(2.1, EPOCH+2_100_000_000)[1] == 0.


@pytest.mark.parametrize('single', [1, 3])
def test_boundary_source_switch_has_no_derivative_kick_or_zero_speed(single):
    engine = AdaptiveLane()
    run(engine, period=.06)
    for now, state, error in ((4., single, 70.), (4.06, 2, 0.)):
        engine.update(observation(now, state=state, error=error), now, EPOCH+round(now*1e9))
        speed, angular, detail = engine.tick(now, EPOCH+round(now*1e9))
        assert speed > 0
        assert detail['error_rate'] == 0.
        assert abs(angular) <= engine.cfg.max_angular


def missing_boundary(now, **changes):
    sample = observation(now)
    sample.update(valid=False, state=0, lookahead_error_units=None,
                  reason='insufficient current boundary evidence')
    sample.update(changes)
    return sample


def moving_turn():
    engine = AdaptiveLane(AdaptiveSettings(turn_speed=.20))
    run(engine, period=.06, error=40., near=20., far=90.)
    return engine


def test_short_boundary_gap_keeps_steering_then_recovers_without_restarting_ramp():
    engine = moving_turn()
    stamp, received = engine.last_stamp, engine.last_received
    before = engine.linear
    curvature = engine.last_curvature
    now = received+.06
    assert not engine.update(missing_boundary(now), now, EPOCH+round(now*1e9))
    for elapsed in (.06, .08, .10):
        now = received+elapsed
        speed, angular, detail = engine.tick(now, EPOCH+round(now*1e9))
        assert 0 < speed <= min(before, engine.cfg.dropout_speed)
        assert angular/speed == pytest.approx(curvature)
        assert detail['reason'] == 'short lane dropout'
        assert detail['dropout_active']
    assert engine.last_stamp == stamp and engine.last_received == received
    last_speed = engine.linear
    now = received+.12
    engine.update(observation(now, error=40., near=20., far=90.), now, EPOCH+round(now*1e9))
    speed, _, detail = engine.tick(now, EPOCH+round(now*1e9))
    assert speed >= last_speed
    assert not detail['dropout_active']


def test_repeated_missing_frames_cannot_extend_grace_or_spoof_freshness():
    engine = moving_turn()
    received, stamp = engine.last_received, engine.last_stamp
    for elapsed in (.04, .08, .12):
        now = received+elapsed
        engine.update(missing_boundary(now), now, EPOCH+round(now*1e9))
        assert engine.tick(now, EPOCH+round(now*1e9))[0] > 0
    now = received+.161
    speed, angular, detail = engine.tick(now, EPOCH+round(now*1e9))
    assert (speed, angular) == (0., 0.)
    assert detail['reason'] == 'lane gap exceeds dropout_grace'
    assert engine.last_received == received and engine.last_stamp == stamp
    now += .01
    engine.update(missing_boundary(now), now, EPOCH+round(now*1e9))
    assert engine.tick(now, EPOCH+round(now*1e9))[:2] == (0., 0.)


@pytest.mark.parametrize('changes', [
    {'reason': 'contradictory or insufficient common-row geometry'},
    {'reason': 'no supported in-frame center at lookahead'},
    {'unique_lane_publisher': False}, {'fresh': False}, {'schema_version': 0},
    {'source_stamp_ns': EPOCH+20_000_000_000},
])
def test_dropout_grace_does_not_bridge_faults_or_unsupported_centers(changes):
    engine = moving_turn()
    now = engine.last_received+.06
    engine.update(missing_boundary(now, **changes), now, EPOCH+round(now*1e9))
    assert engine.tick(now, EPOCH+round(now*1e9))[:2] == (0., 0.)


@pytest.mark.parametrize('scene', [dict(error=160.), dict(near=180.),
                                     dict(near=30., error=410.)])
def test_dropout_grace_is_not_used_near_a_border_or_with_large_error(scene):
    engine = AdaptiveLane()
    run(engine, period=.06, **scene)
    now = engine.last_received+.06
    engine.update(missing_boundary(now), now, EPOCH+round(now*1e9))
    assert engine.tick(now, EPOCH+round(now*1e9))[:2] == (0., 0.)


def test_source_age_limit_and_external_stop_override_active_dropout_grace():
    for external_stop in (True, False):
        engine = moving_turn()
        now = engine.last_received+.06
        engine.update(missing_boundary(now), now, EPOCH+round(now*1e9))
        if external_stop:
            engine.speed_limit = 0.
            ros = EPOCH+round(now*1e9)
        else:
            ros = engine.last_stamp+round((engine.cfg.maximum_source_age+.01)*1e9)
        assert engine.tick(now, ros)[:2] == (0., 0.)


def test_dropout_grace_can_be_disabled_and_does_not_start_a_stopped_robot():
    engine = AdaptiveLane(AdaptiveSettings(dropout_grace=0.))
    run(engine, period=.06)
    now = engine.last_received+.06
    engine.update(missing_boundary(now), now, EPOCH+round(now*1e9))
    assert engine.tick(now, EPOCH+round(now*1e9))[:2] == (0., 0.)
    engine = AdaptiveLane()
    engine.update(missing_boundary(2.), 2., EPOCH+2_000_000_000)
    assert engine.tick(2., EPOCH+2_000_000_000)[:2] == (0., 0.)


def test_heading_changes_steering_even_when_bend_and_center_error_are_zero():
    speed, angular, detail = run(AdaptiveLane(), near=-40., far=40.)
    assert detail['image_bend'] == pytest.approx(0.)
    assert detail['center_error'] == 0.
    assert detail['heading_error'] > 0.
    assert speed > 0 and angular < 0.


@pytest.mark.parametrize('sign', [-1., 1.])
def test_near_border_recovery_cannot_be_cancelled_by_opposite_preview(sign):
    engine = AdaptiveLane()
    speed, angular, detail = run(engine, error=sign*100., near=sign*260., far=-sign*100.)
    assert detail['near_border_guard']
    assert speed <= engine.cfg.border_speed
    assert angular*sign < 0.
    assert abs(detail['feedforward_error']) <= .25*abs(detail['feedback_error'])+1e-9


def test_observed_near_lane_fraction_activates_margin_guard():
    engine = AdaptiveLane()
    sample = observation(2., error=20., near=40.)
    sample['near']['offset_lane_fraction'] = .25
    engine.update(sample, 2., EPOCH+2_000_000_000)
    _, _, detail = engine.tick(2., EPOCH+2_000_000_000)
    assert detail['near_border_guard']
    assert detail['speed_limits']['near_border'] == engine.cfg.border_speed


def test_larger_latency_budget_is_only_available_on_confirmed_straights():
    engine = AdaptiveLane(AdaptiveSettings(cruise_speed=.22))
    speed, _, detail = run(engine, period=.06, age=.40)
    assert detail['straight_ready']
    assert detail['blind_travel_budget'] == engine.cfg.straight_blind_travel
    assert speed == pytest.approx(.22)
    speed, _, detail = run(engine, start=4., seconds=.2, period=.06, age=.40, far=80.)
    assert not detail['straight_ready']
    assert detail['blind_travel_budget'] == engine.cfg.max_blind_travel
    assert speed <= engine.cfg.turn_speed


def test_lower_cruise_still_caps_all_other_default_speed_limits():
    engine = AdaptiveLane(AdaptiveSettings(cruise_speed=.08, turn_speed=.06))
    assert run(engine)[0] <= .08
    assert run(engine, start=4., far=100.)[0] <= .06


@pytest.mark.parametrize('error', [-399., -250., -100., 0., 100., 250., 399.])
@pytest.mark.parametrize('far', [-200., 0., 200.])
def test_commands_respect_wheel_angular_and_lateral_acceleration_limits(error, far):
    engine = AdaptiveLane()
    v, w, _ = run(engine, error=error, far=far)
    c = engine.cfg
    assert 0 <= v <= c.cruise_speed
    assert abs(w) <= c.max_angular+1e-9
    assert abs(v-c.wheel_separation*w/2) <= c.max_wheel_speed+1e-9
    assert abs(v+c.wheel_separation*w/2) <= c.max_wheel_speed+1e-9
    assert abs(v*w) <= c.max_lateral_acceleration+1e-9


@pytest.mark.parametrize('changes', [{'cruise_speed': .3}, {'turn_speed': .3},
                                    {'kp': math.nan}, {'acceleration': 0.},
                                    {'stop_error': 100.}, {'control_rate': 0.},
                                    {'dropout_grace': .21}, {'dropout_speed': .23}])
def test_bad_configuration_is_rejected(changes):
    with pytest.raises(ValueError):
        AdaptiveLane(AdaptiveSettings(**changes))
