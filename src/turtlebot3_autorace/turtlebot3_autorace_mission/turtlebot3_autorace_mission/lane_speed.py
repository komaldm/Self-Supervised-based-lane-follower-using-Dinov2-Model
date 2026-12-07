# SPDX-License-Identifier: Apache-2.0
"""Optional speed scheduling around the existing ROBOTIS AutoRace speed curve."""
from dataclasses import dataclass
import math


def original_speed(error, max_velocity):
    """Keep the original curve and 0.05 m/s cap as the comparison baseline."""
    return min(max_velocity * max(1 - abs(error) / 500, 0) ** 2.2, 0.05)


@dataclass(frozen=True)
class SpeedSettings:
    cruise_speed: float = 0.06
    straight_error_limit: float = 100.0
    acceleration: float = 0.03
    lane_timeout: float = 1.0

    def validate(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError('Speed settings must be finite')
        if not 0.05 <= self.cruise_speed <= 0.10:
            raise ValueError('cruise_speed must be between 0.05 and 0.10 m/s')
        if not 0 < self.straight_error_limit <= 150:
            raise ValueError('straight_error_limit must be in (0, 150]')
        if self.acceleration <= 0 or self.lane_timeout <= 0:
            raise ValueError('acceleration and lane_timeout must be positive')

    def target(self, error, max_velocity):
        bonus = max(1 - abs(error) / self.straight_error_limit, 0)
        cap = 0.05 + (self.cruise_speed - 0.05) * bonus
        curve = max_velocity * max(1 - abs(error) / 500, 0) ** 2.2
        return min(curve, cap)


@dataclass(frozen=True)
class FastSpeedSettings:
    """Independent turn target with bounded, damped speed-scaled steering."""
    cruise_speed: float = 0.12
    turn_speed: float = 0.10
    acceleration: float = 0.12
    lane_timeout: float = 1.0
    max_angular: float = 2.0
    wheel_separation: float = 0.160
    max_wheel_speed: float = 0.20
    kp: float = 0.001
    kd: float = 0.0003
    derivative_filter: float = 0.20
    max_damping: float = 0.15
    steering_reference_speed: float = 0.05

    def validate(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError('Fast speed settings must be finite')
        if not 0 < self.turn_speed <= self.cruise_speed <= 0.20:
            raise ValueError('Require 0 < turn_speed <= cruise_speed <= 0.20 m/s')
        if any(getattr(self, name) <= 0 for name in (
                'acceleration', 'lane_timeout', 'max_angular',
                'wheel_separation', 'max_wheel_speed', 'kp',
                'derivative_filter', 'steering_reference_speed')) or self.kd < 0 or self.max_damping < 0:
            raise ValueError('Fast acceleration, timeout and command limits must be positive')
        if self.max_angular > 2.0 or self.max_wheel_speed > 0.22:
            raise ValueError('Fast command limits exceed the supported software bounds')
        if self.cruise_speed > self.max_wheel_speed:
            raise ValueError('cruise_speed exceeds max_wheel_speed')

    def target(self, error, max_velocity):
        # Reach the turn target by |error|=200, retain it through 300, then
        # taper to zero at 500. A turn target is never a forced speed floor.
        magnitude = abs(error)
        speed = self.cruise_speed + (self.turn_speed - self.cruise_speed) * min(magnitude / 200, 1)
        recovery = min(1.0, max(0.0, (500 - magnitude) / 200))
        return min(speed * recovery, max_velocity)

    def command(self, linear, steering):
        if linear <= 0:
            return 0.0, 0.0
        # A fixed reference avoids the previous rapidly increasing gain when
        # error grew and the old speed curve approached zero. Damping is applied
        # before this speed scale; no artificial center shift or integral bias.
        angular = steering * linear / self.steering_reference_speed
        wheel_peak = linear + self.wheel_separation * abs(angular) / 2
        scale = min(1.0, self.max_wheel_speed / wheel_peak)
        if angular:
            scale = min(scale, self.max_angular / abs(angular))
        # Scale both components together, retaining the requested curvature.
        return linear * scale, angular * scale


class FastSteering:
    """P plus filtered change per second, updated only on fresh lane samples."""
    def __init__(self, settings):
        self.settings = settings
        self.reset()

    def reset(self):
        self.error = None
        self.stamp = None
        self.error_rate = 0.0
        self.p_term = self.d_term = 0.0

    def update(self, error, now):
        dt = None if self.stamp is None else now - self.stamp
        if dt is not None and 0.001 <= dt <= self.settings.lane_timeout:
            raw_rate = (error - self.error) / dt
            alpha = dt / (self.settings.derivative_filter + dt)
            self.error_rate += alpha * (raw_rate - self.error_rate)
        else:
            self.error_rate = 0.0
        self.error, self.stamp = error, now
        self.p_term = self.settings.kp * error
        damping = self.settings.kd * self.error_rate
        self.d_term = max(-self.settings.max_damping, min(damping, self.settings.max_damping))
        return -(self.p_term + self.d_term)


class SpeedRecovery:
    """Immediate reduction to the error envelope, rate-limited acceleration."""
    def __init__(self, settings):
        settings.validate()
        self.settings = settings
        self.reset()

    def reset(self):
        self.linear = 0.0
        self.target = 0.0
        self.error = None
        self.last_lane = None
        self.last_tick = None

    def lane(self, center, max_velocity, now):
        if not math.isfinite(center) or not 0 <= center <= 1000:
            self.reset()
            return False
        # Resume with a new ramp after an outage, even if the executor stalled.
        if not self.fresh(now):
            self.linear = 0.0
            self.last_tick = now
        self.error = center - 500
        self.last_lane = now
        self.limit(max_velocity)
        return True

    def limit(self, max_velocity):
        if self.error is not None:
            self.target = self.settings.target(self.error, max_velocity)
            self.linear = min(self.linear, self.target)

    def fresh(self, now):
        return self.last_lane is not None and 0 <= now - self.last_lane <= self.settings.lane_timeout

    def tick(self, now):
        # A delayed executor must not produce a large acceleration jump.
        dt = 0.0 if self.last_tick is None else max(0.0, min(now - self.last_tick, 0.1))
        self.last_tick = now
        if not self.fresh(now):
            self.linear = 0.0
        else:
            self.linear = min(self.target, self.linear + self.settings.acceleration * dt)
        return self.linear
