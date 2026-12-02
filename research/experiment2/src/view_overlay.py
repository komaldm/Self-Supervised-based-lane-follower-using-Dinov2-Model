#!/usr/bin/env python3
"""Show /lane/overlay/compressed in an OpenCV window and print how many frames arrive.

    python src/view_overlay.py
Keys in the window: q = quit, s = save the current frame to overlay_<n>.png
"""
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage


class Viewer(Node):
    def __init__(self, topic):
        super().__init__("overlay_viewer")
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(CompressedImage, topic, self.cb, qos)
        self.frame, self.n, self.t0, self.saved = None, 0, time.time(), 0
        self.get_logger().info(f"waiting for {topic}")

    def cb(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            self.frame = img
            self.n += 1


def main():
    topic = sys.argv[1] if len(sys.argv) > 1 else "/lane/overlay/compressed"
    rclpy.init()
    node = Viewer(topic)
    last = time.time()
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.03)
        if node.frame is not None:
            cv2.imshow("lane overlay", cv2.resize(node.frame, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s") and node.frame is not None:
            cv2.imwrite(f"overlay_{node.saved}.png", node.frame)
            node.saved += 1
        if time.time() - last > 3:
            node.get_logger().info(f"{node.n / (time.time() - node.t0):.1f} frames/s so far, {node.n} received")
            last = time.time()
    node.destroy_node()
    rclpy.shutdown()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
