# SPDX-License-Identifier: Apache-2.0
"""Speed envelopes and recovery timing, without ROS or robot access."""
import math

import pytest

from turtlebot3_autorace_mission.lane_speed import FastSpeedSettings, FastSteering, original_speed, SpeedRecovery, SpeedSettings


def test_original_curve_regression():
    # Pin representative outputs of the pre-change AutoRace controller.
    expected = {0: .05, 50: .05, 100: .05, 200: .03250369625210078,
                300: .01332085131842997, 500: 0.0}
    for error, speed in expected.items():
        assert original_speed(error, .1) == pytest.approx(speed)
        assert original_speed(-error, .1) == pytest.approx(speed)


def test_boost_is_confined_to_small_errors():
    settings = SpeedSettings()
    assert settings.target(0, .1) == pytest.approx(.06)
    assert settings.target(50, .1) == pytest.approx(.055)
    for error in range(-500, 501):
        speed = settings.target(error, .1)
        assert 0 <= speed <= .06
        assert speed == settings.target(-error, .1)
        if abs(error) >= 100:
            assert speed == original_speed(error, .1)
    speeds = [settings.target(error, .1) for error in range(501)]
    assert speeds == sorted(speeds, reverse=True)


@pytest.mark.parametrize('limit', [0., .01, .05, .1, .2])
def test_external_max_velocity_keeps_original_semantics(limit):
    settings = SpeedSettings()
    for error in range(501):
        assert settings.target(error, limit) <= limit
        if error >= settings.straight_error_limit:
            assert settings.target(error, limit) == original_speed(error, limit)


def tracking_recovery():
    recovery = SpeedRecovery(SpeedSettings())
    for i in range(61):
        now = i * .05
        if i % 5 == 0:
            recovery.lane(500., .1, now)
        recovery.tick(now)
    assert recovery.linear == pytest.approx(.06)
    return recovery


def test_turn_brakes_immediately_and_recovery_is_rate_limited():
    recovery = tracking_recovery()
    recovery.lane(700., .1, 3.01)
    turning_speed = original_speed(200., .1)
    assert recovery.linear == pytest.approx(turning_speed)  # No braking ramp.
    assert recovery.tick(3.01) <= turning_speed
    recovery.lane(500., .1, 3.02)
    assert recovery.tick(3.02) == pytest.approx(turning_speed + .03 * .01)


def test_acceleration_under_sparse_perception_and_duplicate_ticks():
    recovery = SpeedRecovery(SpeedSettings())
    previous = 0.
    for i in range(61):
        now = i * .05
        if i % 5 == 0:
            recovery.lane(500., .1, now)
        speed = recovery.tick(now)
        assert 0 <= speed - previous <= .03 * .05 + 1e-12
        assert recovery.tick(now) == speed
        previous = speed
    assert previous == pytest.approx(.06)


def test_outage_stops_and_resume_starts_a_new_ramp():
    recovery = tracking_recovery()
    assert recovery.tick(4.01) == 0.
    recovery.lane(500., .1, 4.02)
    assert recovery.tick(4.02) == 0.
    assert recovery.tick(4.07) == pytest.approx(.0015)


def test_executor_stall_cannot_skip_the_acceleration_ramp():
    recovery = tracking_recovery()
    recovery.lane(500., .1, 6.)
    assert recovery.tick(6.) == 0.
    recovery.lane(500., .1, 6.9)
    assert recovery.tick(6.9) <= .003


def test_speed_limit_changes_do_not_refresh_lane():
    recovery = tracking_recovery()
    stamp = recovery.last_lane
    recovery.limit(.02)
    assert recovery.linear == .02
    recovery.limit(0.)
    assert recovery.linear == 0.
    assert recovery.last_lane == stamp
    recovery.limit(.1)
    assert recovery.tick(5.) == 0.


@pytest.mark.parametrize('center', [float('nan'), float('inf'), -1., 1001.])
def test_invalid_lane_stops(center):
    recovery = tracking_recovery()
    assert not recovery.lane(center, .1, 3.01)
    assert recovery.tick(3.02) == 0.
    assert not recovery.fresh(3.02)


@pytest.mark.parametrize('overrides', [
    {'cruise_speed': .04}, {'cruise_speed': .11}, {'cruise_speed': math.nan},
    {'straight_error_limit': 0.}, {'straight_error_limit': 151.},
    {'acceleration': 0.}, {'lane_timeout': -1.},
])
def test_invalid_parameters_are_rejected(overrides):
    with pytest.raises(ValueError):
        SpeedRecovery(SpeedSettings(**overrides))


def test_fast_targets_remove_the_old_turn_crawl():
    settings = FastSpeedSettings(cruise_speed=.10, turn_speed=.08)
    settings.validate()
    for error, expected in [(0, .1), (100, .09), (200, .08), (300, .08),
                            (350, .06), (400, .04), (450, .02), (500, 0.)]:
        assert settings.target(error, .1) == pytest.approx(expected)
        assert settings.target(-error, .1) == pytest.approx(expected)
    assert settings.target(200, .1) > 2 * original_speed(200, .1)
    assert settings.target(300, .1) > 5 * original_speed(300, .1)


def test_fast_target_does_not_hit_hidden_point_one_cap():
    settings = FastSpeedSettings(cruise_speed=.12, turn_speed=.09)
    settings.validate()
    assert settings.target(0., .12) == pytest.approx(.12)
    assert settings.target(200., .12) == pytest.approx(.09)
    assert settings.target(200., .04) == .04
    assert settings.target(200., 0.) == 0.


@pytest.mark.parametrize('cruise,turn', [(.10, .08), (.12, .09), (.20, .15)])
def test_fast_commands_fit_wheels_without_reversing_or_changing_curvature(cruise, turn):
    settings = FastSpeedSettings(cruise_speed=cruise, turn_speed=turn)
    settings.validate()
    for error in range(-500, 501):
        target = settings.target(error, cruise)
        baseline_angular = -.001 * error
        v, w = settings.command(target, baseline_angular)
        assert 0 <= v <= target
        assert abs(w) <= settings.max_angular + 1e-12
        assert max(abs(v - .08*w), abs(v + .08*w)) <= settings.max_wheel_speed + 1e-12
        if v:
            assert w/v == pytest.approx(baseline_angular/settings.steering_reference_speed)
        else:
            assert w == 0.
        assert w * baseline_angular >= 0


def test_fast_scale_uses_fixed_speed_reference_without_error_dependent_gain():
    settings = FastSpeedSettings()
    v, w = settings.command(.08, -.2)
    assert v == .08
    assert w == pytest.approx(-.32)
    assert v / abs(w) == pytest.approx(.05 / .2)


def test_fast_coupled_saturation_reduces_speed_as_well_as_yaw():
    settings = FastSpeedSettings(cruise_speed=.2, turn_speed=.15)
    v, w = settings.command(.15, -.8)
    assert v < .15
    assert abs(w) <= settings.max_angular
    assert v + .08 * abs(w) <= .2 + 1e-12
    assert w/v == pytest.approx(-.8 / .05)


def test_fast_recovery_preserves_ramp_and_stale_stop():
    settings = FastSpeedSettings()
    recovery = SpeedRecovery(settings)
    previous = 0.
    for i in range(61):
        now = i * .05
        if i % 5 == 0:
            recovery.lane(700., .1, now)
        requested = recovery.tick(now)
        v, w = settings.command(requested, -.2)
        recovery.linear = v
        assert v - previous <= settings.acceleration * .05 + 1e-12
        previous = v
    assert previous == pytest.approx(.10)
    assert recovery.tick(4.01) == 0.


@pytest.mark.parametrize('overrides', [
    {'turn_speed': .13}, {'turn_speed': 0.}, {'turn_speed': math.nan},
    {'cruise_speed': .21}, {'cruise_speed': math.inf}, {'max_angular': 0.},
    {'max_wheel_speed': .09}, {'max_wheel_speed': .23}, {'max_angular': 2.1},
    {'acceleration': 0.}, {'lane_timeout': 0.}, {'wheel_separation': -1.},
    {'kp': 0.}, {'kd': -.01}, {'derivative_filter': 0.},
    {'max_damping': -.1}, {'steering_reference_speed': 0.},
])
def test_invalid_fast_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        SpeedRecovery(FastSpeedSettings(**overrides))


def test_damping_reduces_correction_when_returning_to_center():
    steering = FastSteering(FastSpeedSettings())
    assert steering.update(100., 0.) == pytest.approx(-.1)
    command = steering.update(80., .25)
    assert -.08 < command < 0.
    assert steering.d_term < 0.


def test_damping_increases_correction_when_moving_away():
    steering = FastSteering(FastSpeedSettings())
    steering.update(50., 0.)
    command = steering.update(80., .25)
    assert command < -.08
    assert steering.d_term > 0.


@pytest.mark.parametrize('dt', [.1, .25, .5])
def test_derivative_uses_image_interval_not_motor_timer_rate(dt):
    steering = FastSteering(FastSpeedSettings())
    for i in range(round(5/dt)+1):
        steering.update(20. * i * dt, i * dt)
    assert steering.error_rate == pytest.approx(20., rel=.001)


def test_damping_is_bounded_and_resets_after_outage():
    steering = FastSteering(FastSpeedSettings())
    steering.update(-499., 0.)
    steering.update(499., .01)
    assert steering.d_term == .15
    assert steering.update(30., 2.) == pytest.approx(-.03)
    assert steering.d_term == 0.
    steering.reset()
    assert steering.update(-40., 2.1) == pytest.approx(.04)


def test_zero_kd_restores_p_only_and_unchanged_error_has_no_derivative():
    steering = FastSteering(FastSpeedSettings(kd=0.))
    steering.update(100., 0.)
    assert steering.update(80., .25) == pytest.approx(-.08)
    steady = FastSteering(FastSpeedSettings())
    steady.update(80., 0.)
    assert steady.update(80., .25) == pytest.approx(-.08)
    assert steady.error_rate == 0.
