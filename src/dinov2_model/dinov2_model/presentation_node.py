"""Timestamp-matched presentation viewer; publishes images only, never control."""
from collections import OrderedDict, deque
import json
import math
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from .lane_geometry import LaneGeometry
from .presentation_view import render


class FrameJoiner:
    """Only join identical source stamps; bounded storage, newest complete frame."""
    required = frozenset(('camera', 'yellow', 'white', 'geometry'))

    def __init__(self, capacity=80):
        self.frames = OrderedDict()
        self.capacity = capacity
        self.last = 0

    def put(self, stamp, kind, value):
        if not isinstance(stamp, int) or stamp <= self.last:
            return
        self.frames.setdefault(stamp, {})[kind] = value
        while len(self.frames) > self.capacity:
            self.frames.popitem(last=False)

    def take(self):
        complete = [s for s, frame in self.frames.items() if self.required <= frame.keys()]
        if not complete:
            return None
        stamp = max(complete)
        frame = self.frames[stamp]
        self.last = stamp
        for key in list(self.frames):
            if key <= stamp:
                del self.frames[key]
        return stamp, frame


def display_geometry(observation):
    """Display the published center; interpolation is visual only, never control."""
    valid = observation.get('valid') is True
    error = observation.get('lookahead_error_units')
    valid = valid and isinstance(error, (int, float)) and math.isfinite(error)
    points = []
    if valid:
        samples = sorted((int(s['row']), float(s['center_px']))
                         for s in observation.get('centerline_samples', [])
                         if isinstance(s.get('row'), (int, float))
                         and isinstance(s.get('center_px'), (int, float))
                         and math.isfinite(s['center_px']))
        for a, b in zip(samples, samples[1:]):
            if 0 < b[0] - a[0] <= .11 * observation['image_height']:
                for y in range(a[0], b[0]):
                    points.append((y, a[1] + (b[1] - a[1]) * (y - a[0]) / (b[0] - a[0])))
        if samples:
            points.append(samples[-1])
    return LaneGeometry(observation.get('state', 0) if valid else 0,
                        error + 500. if valid else None, 0, 0, [], [], points,
                        int(observation.get('lookahead_row', 0)), observation.get('reason', ''))


class PresentationNode(Node):
    def __init__(self):
        super().__init__('dinov2_presentation')
        self.declare_parameter('source_image_topic', '/camera/image_rect/compressed')
        self.declare_parameter('frame_rate', 5.)
        self.declare_parameter('maximum_display_age', 1.)
        rate = float(self.get_parameter('frame_rate').value)
        self.maximum_age = float(self.get_parameter('maximum_display_age').value)
        if not math.isfinite(rate) or not 1 <= rate <= 10 or not .1 <= self.maximum_age <= 2:
            raise ValueError('Use 1–10 presentation FPS and 0.1–2 seconds maximum display age')
        self.joiner = FrameJoiner()
        self.observed = deque(maxlen=150)
        self.telemetry = None
        self.telemetry_at = 0.
        self.roi = dict(roi_y_start=.55, roi_x_start=0., roi_x_end=1.)
        self.model = 'DINOv2 Teacher'
        self.mask_subscriptions = []
        self.publisher = self.create_publisher(CompressedImage, '/dinov3/image_presentation/compressed', 1)
        source = self.get_parameter('source_image_topic').value or '/camera/image_rect/compressed'
        self.subscriptions_kept = [
            self.create_subscription(CompressedImage, source, lambda m: self.image('camera', m), qos_profile_sensor_data),
            self.create_subscription(String, '/dinov3/lane_geometry', self.geometry, qos_profile_sensor_data),
            self.create_subscription(String, '/dinov3/status', self.status, qos_profile_sensor_data),
            self.create_subscription(String, '/control/adaptive_lane_status', self.control, qos_profile_sensor_data),
        ]
        self.timer = self.create_timer(1 / rate, self.publish_frame)
        self.get_logger().info('Presentation ready: /dinov3/image_presentation/compressed; matched frames, no control output')

    def image(self, kind, message):
        stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
        self.joiner.put(stamp, kind, message)

    def geometry(self, message):
        data = json.loads(message.data)
        stamp = data.get('source_stamp_ns', 0)
        self.joiner.put(stamp, 'geometry', data)
        if data.get('valid') and (not self.observed or stamp > self.observed[-1][1]):
            self.observed.append((time.monotonic(), stamp))

    def status(self, message):
        data = json.loads(message.data)
        self.roi.update({k: data['geometry'][k] for k in self.roi if k in data.get('geometry', {})})
        self.model = data.get('runtime', {}).get('model', self.model)

    def control(self, message):
        self.telemetry, self.telemetry_at = json.loads(message.data), time.monotonic()

    def publish_frame(self):
        wanted = self.publisher.get_subscription_count() > 0
        if wanted and not self.mask_subscriptions:
            self.mask_subscriptions = [self.create_subscription(CompressedImage, f'/dinov3/{color}_mask/compressed',
                lambda m, key=color: self.image(key, m), qos_profile_sensor_data) for color in ('yellow', 'white')]
        elif not wanted and self.mask_subscriptions:
            for sub in self.mask_subscriptions:
                self.destroy_subscription(sub)
            self.mask_subscriptions = []
            self.joiner.frames.clear()
        if not wanted:
            return
        if self.count_publishers(self.publisher.topic_name) != 1:
            self.get_logger().warning('Another presentation publisher exists; stop duplicate viewers', throttle_duration_sec=5.)
            return
        item = self.joiner.take()
        if item is None:
            return
        stamp, frame = item
        if not -.1 <= (self.get_clock().now().nanoseconds - stamp) / 1e9 <= self.maximum_age:
            return
        try:
            camera = cv2.imdecode(np.frombuffer(frame['camera'].data, np.uint8), cv2.IMREAD_COLOR)
            yellow = cv2.imdecode(np.frombuffer(frame['yellow'].data, np.uint8), cv2.IMREAD_GRAYSCALE)
            white = cv2.imdecode(np.frombuffer(frame['white'].data, np.uint8), cv2.IMREAD_GRAYSCALE)
            observation = frame['geometry']
            if camera is None or yellow is None or white is None:
                raise ValueError('Cannot decode matched presentation images')
            if camera.shape[:2] != yellow.shape or yellow.shape != white.shape:
                raise ValueError('Matched masks and camera dimensions disagree')
            if list(yellow.shape) != [observation['image_height'], observation['image_width']]:
                raise ValueError('Matched geometry dimensions disagree')
            gated = np.zeros(yellow.shape, np.uint8)
            gated[yellow > 127] = 1
            gated[white > 127] = 2
            now = time.monotonic()
            recent = [r for r in self.observed if now - r[0] <= 2.]
            fps = ((len(recent) - 1) / (recent[-1][0] - recent[0][0])
                   if len(recent) > 1 and recent[-1][0] > recent[0][0] else None)
            telemetry = self.telemetry if now - self.telemetry_at <= .6 else None
            image = render(cv2.cvtColor(camera, cv2.COLOR_BGR2RGB), gated, display_geometry(observation),
                           0., requested={'image_presentation'}, model_label=self.model,
                           telemetry=telemetry, lane_fps=fps, **self.roi)['image_presentation']
            ok, payload = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError('Cannot encode presentation image')
            self.publisher.publish(CompressedImage(header=frame['camera'].header,
                                                   format='jpeg', data=payload.tobytes()))
        except (ValueError, KeyError) as error:
            self.get_logger().warning(str(error), throttle_duration_sec=5.)


def main(args=None):
    rclpy.init(args=args)
    node = PresentationNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
