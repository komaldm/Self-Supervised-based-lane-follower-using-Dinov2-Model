# SPDX-License-Identifier: Apache-2.0
"""AutoRace proportional steering with preview and bounded adaptive speed.

Image bend is an uncalibrated preview cue, not measured road curvature.
Commanded curvature (angular/linear speed) supplies the wheel-motion limits.
"""
from dataclasses import dataclass
import math


def clip(value, low, high):
    return max(low, min(high, value))


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class AdaptiveSettings:
    cruise_speed: float = .22
    turn_speed: float = .14
    single_boundary_speed: float = .15
    uncertain_speed: float = .08
    partial_preview_speed: float = .20
    acceleration: float = .30
    kp: float = .001
    kd: float = .00015
    reference_speed: float = .05
    derivative_filter: float = .12
    max_error_rate: float = 600.
    max_damping: float = .10
    preview_gain: float = .70
    max_preview_error: float = 75.
    heading_gain: float = .35
    max_heading_error: float = 150.
    near_weight: float = .35
    corner_gain: float = 1.50
    near_error_slow: float = 160.
    border_slow_fraction: float = .20
    border_speed: float = .06
    straight_heading_limit: float = 40.
    straight_bend_limit: float = 12.
    prediction_horizon: float = .10
    max_prediction_error: float = 25.
    straight_error: float = 40.
    turn_error: float = 120.
    heading_slow: float = 90.
    bend_slow: float = 50.
    straight_hold: float = .25
    recovery_error: float = 150.
    stop_error: float = 400.
    lane_timeout: float = .35
    maximum_source_age: float = .80
    dropout_grace: float = .16
    dropout_speed: float = .12
    max_blind_travel: float = .08
    straight_blind_travel: float = .12
    max_travel_per_frame: float = .02
    max_angular: float = 1.8
    max_wheel_speed: float = .22
    wheel_separation: float = .160
    max_lateral_acceleration: float = .20
    control_rate: float = 50.

    def validate(self):
        if not all(number(value) for value in vars(self).values()):
            raise ValueError('Adaptive settings must be finite numbers')
        if not 0 < self.turn_speed <= self.cruise_speed <= .22:
            raise ValueError('Require 0 < turn_speed <= cruise_speed <= 0.22 m/s')
        if any(not 0 < value <= .22 for value in
               (self.single_boundary_speed, self.uncertain_speed, self.partial_preview_speed,
                self.border_speed, self.dropout_speed)):
            raise ValueError('Preview, single-boundary and border caps must be in (0, 0.22]')
        nonnegative = {'kd', 'max_damping', 'preview_gain', 'prediction_horizon', 'straight_hold',
                       'heading_gain', 'near_weight', 'dropout_grace'}
        if any(value < 0 if key in nonnegative else value <= 0 for key, value in vars(self).items()):
            raise ValueError('Adaptive settings outside positive/nonnegative bounds')
        if not self.straight_error < self.turn_error <= self.recovery_error < self.stop_error <= 500:
            raise ValueError('Require straight_error < turn_error <= recovery_error < stop_error <= 500')
        if self.max_wheel_speed > .22 or self.cruise_speed > self.max_wheel_speed or self.max_angular > 2.:
            raise ValueError('Command limits exceed the Burger software envelope')
        if not 10 <= self.control_rate <= 100 or self.prediction_horizon > .25:
            raise ValueError('Invalid control rate or prediction horizon')
        if not 0 <= self.near_weight <= 1 or not 1 <= self.corner_gain <= 2:
            raise ValueError('Require near_weight in [0,1] and corner_gain in [1,2]')
        if not 0 < self.border_slow_fraction < .5 or self.straight_heading_limit >= self.heading_slow:
            raise ValueError('Invalid border fraction or heading thresholds')
        if not 0 <= self.dropout_grace <= min(.2, self.lane_timeout):
            raise ValueError('dropout_grace must be between zero and min(0.2, lane_timeout) seconds')


class AdaptiveLane:
    def __init__(self, settings=AdaptiveSettings()):
        settings.validate()
        self.cfg = settings
        self.speed_limit = settings.cruise_speed
        self.last_stamp = 0
        self.last_received = None
        self.last_tick = None
        self.available = False
        self.reason = 'waiting for stamped lane geometry'
        self.error = self.error_rate = self.bend = self.heading = 0.
        self.preview_available = False
        self.preview_quality = 'none'
        self.near_error = None
        self.near_fraction = None
        self.near_support = 0.
        self.frame_period = .1
        self.straight_since = None
        self.state = 0
        self.linear = 0.
        self.dropped_old_frames = 0
        self.rejected_observation = None
        self.bridging_dropout = False
        self.last_curvature = 0.
        self.bridged_dropout_frames = 0

    def invalidate(self, reason):
        self.available = False
        self.bridging_dropout = False
        self.linear = 0.
        self.error_rate = 0.
        self.straight_since = None
        self.reason = reason

    def can_bridge_dropout(self, observation, now, age):
        # Only a missing segmentation boundary may use the recent supported path.
        # Bad ordering, unsupported centers, stale data and faults stop immediately.
        c = self.cfg
        return (c.dropout_grace > 0 and self.available and self.linear > 0 and self.speed_limit > 0
                and self.last_received is not None and 0 <= now-self.last_received <= c.dropout_grace
                and -.1 <= age <= c.maximum_source_age
                and observation.get('schema_version') == 1
                and observation.get('measurement_space') == 'uncalibrated_camera_image'
                and observation.get('valid') is False and observation.get('state') == 0
                and observation.get('fresh') is True
                and observation.get('unique_lane_publisher') is True
                and observation.get('reason') == 'insufficient current boundary evidence'
                and abs(self.error) < c.recovery_error and self.preview_available
                and self.near_error is not None and abs(self.near_error) < c.near_error_slow
                and (self.near_fraction is None or abs(self.near_fraction) < c.border_slow_fraction))

    @staticmethod
    def preview(observation):
        row = observation.get('lookahead_row')
        samples = observation.get('centerline_samples')
        error = observation.get('lookahead_error_units')
        if not number(row) or not number(error) or not isinstance(samples, list):
            return None
        candidates = {}
        for sample in [*samples, observation.get('near'), observation.get('far')]:
            if (isinstance(sample, dict) and number(sample.get('row'))
                    and number(sample.get('error_units')) and abs(sample['error_units']) <= 1000):
                candidates[sample['row']] = sample
        # Use actual supported rows, not extrapolation to a missing 0.94 row.
        near_rows = [sample for y, sample in candidates.items() if y >= row+15]
        far_rows = [sample for y, sample in candidates.items() if y <= row-15]
        if not near_rows and not far_rows:
            return None
        middle = {'row': row, 'error_units': error}
        near = max(near_rows, key=lambda sample: sample['row']) if near_rows else middle
        desired_far = observation.get('far')
        far_row = desired_far.get('row') if isinstance(desired_far, dict) else None
        far = (min(far_rows, key=lambda sample: abs(sample['row']-far_row))
               if far_rows and number(far_row) else max(far_rows, key=lambda sample: sample['row'])
               if far_rows else middle)
        span = near['row']-far['row']
        height = observation.get('image_height')
        canonical_span = .26*(height-1) if number(height) and height > 1 else span
        scale = clip(canonical_span/span, .5, 2.)
        full = bool(near_rows and far_rows)
        bend = (((far['error_units']-error)-(error-near['error_units'])
                 *(row-far['row'])/(near['row']-row))*scale if full else 0.)
        heading = (far['error_units']-near['error_units'])*scale
        if abs(bend) > 2000 or abs(heading) > 2000:
            return None
        fraction = near.get('offset_lane_fraction')
        return {'bend': bend, 'heading': heading, 'near_error': near['error_units'] if near_rows else None,
                'near_fraction': fraction if near_rows and number(fraction) else None,
                'near_support': clip((near['row']-row)/max(canonical_span*.54, 1.), 0., 1.),
                'quality': 'three_point' if full else 'two_point'}

    def update(self, observation, now, ros_ns):
        if not isinstance(observation, dict):
            self.invalidate('malformed geometry')
            return False
        stamp = observation.get('source_stamp_ns')
        if type(stamp) is not int or stamp <= 0:
            self.invalidate('missing source timestamp')
            return False
        if stamp <= self.last_stamp:
            self.dropped_old_frames += 1
            return False
        error = observation.get('lookahead_error_units')
        age = (ros_ns-stamp)/1e9
        valid = (observation.get('schema_version') == 1
                 and observation.get('measurement_space') == 'uncalibrated_camera_image'
                 and observation.get('valid') is True and observation.get('fresh') is True
                 and observation.get('unique_lane_publisher') is True
                 and observation.get('state') in (1, 2, 3)
                 and number(error) and abs(error) <= 500)
        if not valid or not -.1 <= age <= self.cfg.maximum_source_age:
            reason = ('invalid lane: '+str(observation.get('reason', 'unsupported or contradictory lane evidence'))
                      if not valid else 'source image too old' if age > self.cfg.maximum_source_age
                      else 'source timestamp is in the future')
            self.rejected_observation = {'reason': reason, 'state': observation.get('state'),
                                         'center_error': error, 'source_age': age}
            if self.can_bridge_dropout(observation, now, age):
                self.bridging_dropout = True
                self.bridged_dropout_frames += 1
                return False
            self.invalidate(reason)
            return False
        gap = None if self.last_received is None else now-self.last_received
        dt = (stamp-self.last_stamp)/1e9 if self.last_stamp else 0.
        if (self.available and gap is not None and 0 < gap <= self.cfg.lane_timeout and .001 <= dt <= 1.
                and abs(self.error) < self.cfg.stop_error and abs(error) < self.cfg.stop_error):
            if observation['state'] == self.state:
                raw = clip((error-self.error)/dt, -self.cfg.max_error_rate, self.cfg.max_error_rate)
                self.error_rate += dt/(self.cfg.derivative_filter+dt)*(raw-self.error_rate)
            else:
                # A new boundary source changes the estimator's offset. Do not
                # interpret that discrete switch as physical lateral velocity.
                self.error_rate = 0.
            self.frame_period += .2*(gap-self.frame_period)
        else:
            self.error_rate = 0.
            self.frame_period = .1
            self.linear = 0.
            self.straight_since = None
        self.error, self.last_stamp, self.last_received = float(error), stamp, now
        self.state = observation['state']
        preview = self.preview(observation)
        self.preview_available = preview is not None
        self.bend = preview['bend'] if preview else 0.
        self.heading = preview['heading'] if preview else 0.
        self.preview_quality = preview['quality'] if preview else 'none'
        self.near_error = preview['near_error'] if preview else None
        self.near_fraction = preview['near_fraction'] if preview else None
        self.near_support = preview['near_support'] if preview else 0.
        self.available = True
        self.bridging_dropout = False
        self.reason = ''
        self.rejected_observation = None
        return True

    def tick(self, now, ros_ns):
        c = self.cfg
        dt = 0. if self.last_tick is None else clip(now-self.last_tick, 0., .1)
        self.last_tick = now
        age = (ros_ns-self.last_stamp)/1e9 if self.last_stamp else None
        receipt_age = now-self.last_received if self.last_received is not None else None
        stopped_detail = {'source_age': age, 'receipt_age': receipt_age,
                          'center_error': self.error if self.last_stamp else None,
                          'near_error': self.near_error, 'state': self.state,
                          'rejected_observation': self.rejected_observation}
        if (not self.available or receipt_age is None or not 0 <= receipt_age <= c.lane_timeout
                or age is None or not -.1 <= age <= c.maximum_source_age):
            self.linear = 0.
            self.straight_since = None
            return 0., 0., {**stopped_detail, 'reason': self.reason or 'stale lane'}
        if abs(self.error) >= c.stop_error or self.speed_limit <= 0:
            self.linear = 0.
            self.straight_since = None
            reason = 'center error exceeds stop_error' if abs(self.error) >= c.stop_error else 'zero external speed limit'
            return 0., 0., {**stopped_detail, 'reason': reason}
        if self.bridging_dropout:
            if receipt_age > c.dropout_grace:
                self.invalidate('lane gap exceeds dropout_grace')
                return 0., 0., {**stopped_detail, 'reason': self.reason, 'dropout_active': False}
            # Do not restart acceleration or invent a new lane. Keep the last
            # bounded curvature, reduce speed, and retain both freshness clocks.
            self.straight_since = None
            self.linear = min(self.linear, c.dropout_speed, self.speed_limit,
                              c.max_blind_travel/(max(age, 0.)+max(self.frame_period, .001)))
            return self.linear, self.linear*self.last_curvature, {
                **stopped_detail, 'reason': 'short lane dropout', 'dropout_active': True,
                'dropout_remaining': c.dropout_grace-receipt_age,
                'commanded_curvature': self.last_curvature, 'target_speed': self.linear}
        prediction = clip(self.error_rate*min(max(age, 0.), c.prediction_horizon),
                          -c.max_prediction_error, c.max_prediction_error)
        preview_error = c.preview_gain*clip(self.bend, -c.max_preview_error, c.max_preview_error)
        risk = max(clip((abs(self.error)-c.straight_error)/(c.turn_error-c.straight_error), 0., 1.),
                   clip((abs(self.heading)-c.straight_heading_limit)
                        /(c.heading_slow-c.straight_heading_limit), 0., 1.),
                   clip(abs(self.bend)/c.bend_slow, 0., 1.),
                   clip(abs(self.error_rate)*c.prediction_horizon/c.turn_error, 0., 1.))
        near_correction = (c.near_weight*self.near_support*(self.near_error-self.error)
                           if self.near_error is not None else 0.)
        near_risk = (clip(abs(self.near_error)/c.near_error_slow, 0., 1.)
                     if self.near_error is not None else 0.)
        close_to_border = ((self.near_fraction is not None and abs(self.near_fraction) >= c.border_slow_fraction)
                           or near_risk >= 1.)
        feedback = (self.error+near_correction+prediction)*(1+(c.corner_gain-1)*risk)
        heading_error = c.heading_gain*clip(self.heading, -c.max_heading_error, c.max_heading_error)
        feedforward = preview_error+heading_error
        # Far-path anticipation must not cancel recovery from a nearby border.
        if close_to_border and feedback*feedforward < 0:
            feedforward = math.copysign(min(abs(feedforward), .25*abs(feedback)), feedforward)
        demand = (c.kp*(feedback+feedforward)
                  +clip(c.kd*self.error_rate, -c.max_damping, c.max_damping))
        curvature = -demand/c.reference_speed
        clear = (self.state == 2 and self.preview_quality == 'three_point'
                 and abs(self.error) <= c.straight_error
                 and abs(self.heading) <= c.straight_heading_limit
                 and abs(self.bend) <= c.straight_bend_limit and not close_to_border)
        if clear and self.straight_since is None:
            self.straight_since = now
        elif not clear:
            self.straight_since = None
        blend = risk*risk*(3-2*risk)
        scheduled = c.cruise_speed+(c.turn_speed-c.cruise_speed)*blend
        straight_ready = self.straight_since is not None and now-self.straight_since >= c.straight_hold
        if not straight_ready:
            scheduled = min(scheduled, max(c.turn_speed, c.cruise_speed*.75))
        recovery = clip((c.stop_error-abs(self.error))/(c.stop_error-c.recovery_error), 0., 1.)
        blind_budget = c.straight_blind_travel if straight_ready else c.max_blind_travel
        limits = {'schedule': scheduled*recovery, 'external_limit': self.speed_limit,
                  'latency': blind_budget/(max(age, 0.)+max(self.frame_period, .001)),
                  'frame_rate': c.max_travel_per_frame/max(self.frame_period, .001),
                  'wheel_speed': c.max_wheel_speed/(1+c.wheel_separation*abs(curvature)/2)}
        if abs(curvature) > 1e-9:
            limits['angular_speed'] = c.max_angular/abs(curvature)
            limits['lateral_acceleration'] = math.sqrt(c.max_lateral_acceleration/abs(curvature))
        if self.state != 2:
            limits['single_boundary'] = c.single_boundary_speed
        if not self.preview_available:
            limits['missing_preview'] = c.uncertain_speed
        elif self.preview_quality == 'two_point':
            limits['partial_preview'] = c.partial_preview_speed
        if close_to_border:
            limits['near_border'] = c.border_speed
        target = max(0., min(limits.values()))
        self.linear = min(target, self.linear+c.acceleration*dt)
        self.last_curvature = curvature
        return self.linear, self.linear*curvature, {
            'reason': min(limits, key=limits.get), 'target_speed': target,
            'speed_limits': limits, 'turn_risk': risk, 'center_error': self.error,
            'error_rate': self.error_rate, 'prediction_error': prediction,
            'preview_error': preview_error, 'image_bend': self.bend,
            'image_heading': self.heading, 'commanded_curvature': curvature,
            'near_error': self.near_error, 'near_lane_fraction': self.near_fraction,
            'heading_error': heading_error, 'near_correction': near_correction,
            'feedback_error': feedback, 'feedforward_error': feedforward,
            'near_border_guard': close_to_border, 'preview_quality': self.preview_quality,
            'straight_ready': straight_ready, 'blind_travel_budget': blind_budget,
            'source_age': age, 'receipt_age': receipt_age,
            'lane_fps_estimate': 1/max(self.frame_period, .001),
            'state': self.state, 'preview_available': self.preview_available, 'dropout_active': False}
