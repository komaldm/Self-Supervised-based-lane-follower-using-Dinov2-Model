#!/usr/bin/env python3
"""ROS2 node: DINOv2 lane detection (Part 2). Run it on the remote computer.

Subscribes to the camera image, publishes:
  /lane/centre              std_msgs/Float64   lane centre, -1 (left) .. 1 (right), 0 = image centre
  /lane/state               std_msgs/UInt8     0 none, 1 yellow only, 2 both, 3 white only
  /lane/mask                sensor_msgs/Image  mono8 patch mask (0 other, 1 yellow, 2 white)
  /lane/overlay/compressed  sensor_msgs/CompressedImage  mask and centre drawn on the frame

It does not drive the robot. Check it on a bag replay first (no robot needed):
  terminal 1:  ros2 bag play bags/RosBags2/<bag>
  terminal 2:  python src/lane_node.py --ros-args -p head:=data/head/head.pt
  terminal 3:  ros2 topic echo /lane/centre      (or view /lane/overlay/compressed in rqt)

Parameters (set with -p name:=value):
  head          path to head.pt                        (required)
  image_topic   camera topic                           /camera/image
  compressed    true if image_topic is a CompressedImage  false
  every_n       process every n-th frame               1
  yellow_side   side of the lane the yellow line is on: left (normal) or right (inverse)
  half_width    half lane width as fraction of image width, used when one line is seen  0.30
  band          image rows (in patches) used to place each line   4
  smooth        0 .. 0.95, smoothing of the centre     0.5
  gate_kmeans   folder with kmeans.npz (e.g. data/dino): keep only DINOv2 line-cluster patches   (off)
  gate_cluster  line cluster id for the gate                          4
  temporal      0 .. 0.9, blend with the previous frame's class probabilities (steadier colours, fewer gaps)  0.5
  close         size in patches of the gap closing (1 = off)       3
  min_patches   blobs smaller than this are removed                3
  purity        a blob takes its majority colour if it is at least this pure   0.65
  top_cut       0 .. 0.8, clear the mask above this fraction of the crop height (far rows)  0.0
  layout        name the lines by their side (yellow_side) instead of the network's colours  false
"""
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Float64, UInt8

from lane_detector_gate import LaneDetector


def image_to_bgr(msg):
    """sensor_msgs/Image (bgr8, rgb8, bgra8, rgba8) -> BGR uint8 array, without cv_bridge."""
    ch = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4}.get(msg.encoding)
    if ch is None:
        raise ValueError(f"unsupported image encoding: {msg.encoding}")
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step // ch, ch)[:, :msg.width]
    if msg.encoding == "rgb8":
        return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    if msg.encoding == "rgba8":
        return cv2.cvtColor(a, cv2.COLOR_RGBA2BGR)
    if msg.encoding == "bgra8":
        return cv2.cvtColor(a, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(a)


class LaneNode(Node):
    def __init__(self):
        super().__init__("dino_lane")
        d = self.declare_parameter
        d("head", ""), d("image_topic", "/camera/image"), d("compressed", False), d("every_n", 1)
        d("yellow_side", "left"), d("half_width", 0.30), d("band", 4), d("smooth", 0.5), d("layout", False)
        d("gate_kmeans", ""), d("gate_cluster", 4)
        d("temporal", 0.5), d("close", 3), d("min_patches", 3), d("purity", 0.65), d("top_cut", 0.0)
        g = lambda n: self.get_parameter(n).value
        if not g("head"):
            raise SystemExit("Pass the trained head: --ros-args -p head:=data/head/head.pt")

        self.det = LaneDetector(g("head"), g("yellow_side"), g("half_width"), g("band"), g("smooth"), bool(g("layout")),
                                gate_kmeans=g("gate_kmeans") or None, gate_cluster=g("gate_cluster"),
                                temporal=g("temporal"), close=g("close"), min_patches=g("min_patches"), purity=g("purity"), top_cut=g("top_cut"))
        self.every_n, self.count = max(1, int(g("every_n"))), 0
        self.compressed = bool(g("compressed"))

        # camera topics are usually best-effort; depth 1 keeps only the newest frame
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(CompressedImage if self.compressed else Image, g("image_topic"), self.on_image, qos)
        self.pub_centre = self.create_publisher(Float64, "/lane/centre", 1)
        self.pub_state = self.create_publisher(UInt8, "/lane/state", 1)
        self.pub_mask = self.create_publisher(Image, "/lane/mask", 1)
        self.pub_overlay = self.create_publisher(CompressedImage, "/lane/overlay/compressed", 1)

        self.t_acc, self.n_acc, self.t_log = 0.0, 0, time.time()
        self.get_logger().info(f"Lane node ready on {g('image_topic')} "
                               f"({'compressed' if self.compressed else 'raw'}), device {self.det.extractor.device}")

    def on_image(self, msg):
        self.count += 1
        if self.count % self.every_n:
            return
        t0 = time.time()
        if self.compressed:
            img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        else:
            img = image_to_bgr(msg)
        if img is None:
            return
        res = self.det.process(img)

        state = UInt8()
        state.data = int(res["state"])
        self.pub_state.publish(state)
        if res["centre"] is not None:         # nothing is published when no line is seen
            c = Float64()
            c.data = float(res["centre"])
            self.pub_centre.publish(c)

        grid = res["grid"]
        m = Image()
        m.header, m.height, m.width = msg.header, grid.shape[0], grid.shape[1]
        m.encoding, m.is_bigendian, m.step = "mono8", 0, grid.shape[1]
        m.data = grid.tobytes()
        self.pub_mask.publish(m)

        ok, jpg = cv2.imencode(".jpg", self.det.overlay(res), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            o = CompressedImage()
            o.header, o.format, o.data = msg.header, "jpeg", jpg.tobytes()
            self.pub_overlay.publish(o)

        self.t_acc += time.time() - t0
        self.n_acc += 1
        if time.time() - self.t_log > 3.0:
            self.get_logger().info(f"{1000 * self.t_acc / self.n_acc:.0f} ms/frame, "
                                   f"{self.n_acc / (time.time() - self.t_log):.1f} frames/s, state {res['state']}")
            self.t_acc, self.n_acc, self.t_log = 0.0, 0, time.time()


def main():
    rclpy.init()
    node = LaneNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()