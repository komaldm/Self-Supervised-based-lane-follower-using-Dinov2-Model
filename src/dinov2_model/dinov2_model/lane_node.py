#!/usr/bin/env python3
"""DINOv2 head with the existing AutoRace interface. Perception only."""
from collections import deque
import hashlib
import json
from pathlib import Path
import signal
import threading
import time

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Float64, String, UInt8

from .frame_buffer import LatestFrameBuffer, available_cpu_count
from .visualization import render, requested_publishers
from .compatibility import GEOMETRY_DEFAULTS, validate_geometry
from .lane_detector import LaneDetector, validate_white_refinement
from .mask_reconstruction import validate_interpolation
from .lane_observation import observe, invalid_observation
from .lane_width_memory import LaneWidthMemory


PARAMS = {
    "head": "models/head_teacher/head.pt",
    "head_sha256": "9fa63de9fcc91fd8153ffa094c0e16b159583d3e8d0bebfcc27a283cbc2f2532",
    "backbone_path": "models/dinov2-small",
    "model_label": "DINOv2 teacher",
    "image_topic": "/camera/image_rect/compressed", "compressed": True,
    "cpu_threads": 4, "every_n": 1,
    "device": "auto", "use_amp": False, "use_cuda_graph": False,
    "gate_kmeans": "models/dino", "gate_cluster": 4,
    "temporal": 0., "close": 3, "min_patches": 3, "purity": .65, "top_cut": 0.,
    "white_refine": True, "white_min_probability": .55, "white_min_margin": .10, "white_close": 1,
    "mask_interpolation": "bilinear",
    "preserve_mask_connectivity": True,
    "track_single_boundary_width": True,
    **GEOMETRY_DEFAULTS,
    "publish_debug_images": True, "publish_masks": True, "lazy_debug_images": True,
    "async_debug_images": True,
    "debug_image_rate_limit": 0.0,
    "reject_out_of_order_frames": True,
    "publish_legacy_topics": False, "maximum_source_age": 2.,
    "inference_rate_limit": 0., "diagnostics_period": 2.,
}


def image_to_bgr(msg):
    """Decode padded ROS byte rows without cv_bridge."""
    channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4}.get(msg.encoding)
    if channels is None:
        raise ValueError(f"Unsupported image encoding: {msg.encoding}")
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    image = rows[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
    conversion = {"rgb8": cv2.COLOR_RGB2BGR, "rgba8": cv2.COLOR_RGBA2BGR,
                  "bgra8": cv2.COLOR_BGRA2BGR}.get(msg.encoding)
    return cv2.cvtColor(image, conversion) if conversion is not None else np.ascontiguousarray(image)


class LaneNode(Node):
    def __init__(self):
        super().__init__("dinov2_model")
        for name, default in PARAMS.items():
            self.declare_parameter(name, default)
        self.cfg = {name: self.get_parameter(name).value for name in PARAMS}
        c = self.cfg
        if self.get_parameter("use_sim_time").value:
            raise ValueError("Hardware perception requires use_sim_time:=false")
        validate_geometry(c)
        validate_white_refinement(c["white_refine"], c["white_min_probability"],
                                  c["white_min_margin"], c["white_close"])
        validate_interpolation(c["mask_interpolation"])
        if not isinstance(c["preserve_mask_connectivity"], bool):
            raise ValueError("preserve_mask_connectivity must be a boolean")
        if not isinstance(c['track_single_boundary_width'], bool):
            raise ValueError('track_single_boundary_width must be a boolean')
        self.width_memory = LaneWidthMemory(c['single_boundary_offset'], c['yellow_side'])
        if not isinstance(c['async_debug_images'], bool):
            raise ValueError('async_debug_images must be a boolean')
        if not isinstance(c['reject_out_of_order_frames'], bool):
            raise ValueError('reject_out_of_order_frames must be a boolean')
        if c['debug_image_rate_limit'] > 0 and not c['async_debug_images']:
            raise ValueError('debug_image_rate_limit requires async_debug_images:=true')
        if (c["every_n"] < 1 or c["maximum_source_age"] <= 0
                or c["inference_rate_limit"] < 0 or c["diagnostics_period"] <= 0
                or not np.isfinite(c['debug_image_rate_limit']) or c['debug_image_rate_limit'] < 0
                or not 0 <= c["temporal"] < 1 or not 0 <= c["top_cut"] < 1
                or not 0 < c["purity"] <= 1 or c["close"] < 1 or c["min_patches"] < 1):
            raise ValueError("Invalid processing, freshness or cleaning parameters")
        share = Path(get_package_share_directory("dinov2_model"))
        for name in ("head", "backbone_path", "gate_kmeans"):
            if c[name]:
                path = Path(c[name]).expanduser()
                c[name] = str(path if path.is_absolute() else share / path)
        head_hash = hashlib.sha256(Path(c["head"]).read_bytes()).hexdigest()
        if not c["head_sha256"] or head_hash != c["head_sha256"]:
            raise ValueError("Head SHA256 mismatch; verify the replacement before updating head_sha256")
        import torch
        if not 1 <= c["cpu_threads"] <= available_cpu_count():
            raise ValueError("cpu_threads exceeds available CPUs")
        torch.set_num_threads(c["cpu_threads"])
        self.det = LaneDetector(
            c["head"],
            gate_kmeans=c["gate_kmeans"] or None, gate_cluster=c["gate_cluster"],
            temporal=c["temporal"], close=c["close"], min_patches=c["min_patches"],
            purity=c["purity"], top_cut=c["top_cut"], backbone_path=c["backbone_path"],
            white_refine=c["white_refine"], white_min_probability=c["white_min_probability"],
            white_min_margin=c["white_min_margin"], white_close=c["white_close"],
            mask_interpolation=c["mask_interpolation"],
            preserve_mask_connectivity=c["preserve_mask_connectivity"],
            device=c['device'], use_amp=c['use_amp'], use_cuda_graph=c['use_cuda_graph'],
            local_files_only=True, geometry_settings={k: c[k] for k in GEOMETRY_DEFAULTS})
        self.runtime_info = {
            "model": c["model_label"], "backbone": self.det.cfg["model"],
            "checkpoint_sha256": head_hash, "training_roi_top": self.det.cfg["roi_top"],
            "training_width": self.det.cfg["width"], "device": str(self.det.extractor.device),
            "torch_version": torch.__version__, "cpu_threads": torch.get_num_threads(),
            "gate_enabled": bool(c["gate_kmeans"]),
            "runtime_backend": "torch_cuda_graph_backbone" if c['use_cuda_graph'] else "torch_eager",
            "cuda_version": torch.version.cuda,
            "precision": "amp_fp16_backbone" if self.det.extractor.use_amp else "float32",
            "cuda_graph": self.det.extractor.use_cuda_graph,
            "gpu_name": torch.cuda.get_device_name() if self.det.extractor.device.type == 'cuda' else None,
        }
        if not c["gate_kmeans"]:
            self.get_logger().warning("No kmeans.npz supplied; optional cluster gate is disabled")
        self.buffer = LatestFrameBuffer()
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.started = time.monotonic()
        self.last_received = None
        self.count = 0
        self.metrics = {"processed_frames": 0, "lane_publications": 0, "errors": 0,
                        "stale_frames": 0, "mean_inference_seconds": 0.,
                        "mean_decode_seconds": 0., "mean_lane_publish_seconds": 0.,
                        "debug_frames": 0, "debug_errors": 0, "mean_debug_seconds": 0.,
                        "mean_processing_seconds": 0., "latest": None}
        self.timings = deque(maxlen=120)
        self.lane_pub = self.create_publisher(Float64, "/detect/lane", 1)
        self.state_pub = self.create_publisher(UInt8, "/dinov3_preview/lane_state", 1)
        self.yellow_pub = self.create_publisher(UInt8, "/dinov3_preview/yellow_line_reliability", 1)
        self.white_pub = self.create_publisher(UInt8, "/dinov3_preview/white_line_reliability", 1)
        self.status_pub = self.create_publisher(String, "/dinov3/status", 1)
        self.geometry_pub = self.create_publisher(String, "/dinov3/lane_geometry", 1)
        self.debug_pubs = {}
        names = []
        if c["publish_debug_images"]:
            names += ["image_segmentation", "image_overlay", "image_lane_center"]
        if c["publish_masks"]:
            names += ["yellow_mask", "white_mask"]
        for name in names:
            self.debug_pubs[name] = self.create_publisher(
                CompressedImage, f"/dinov3/{name}/compressed", 1)
        self.legacy = {}
        if c["publish_legacy_topics"]:
            for name, kind in (("centre", Float64), ("state", UInt8), ("mask", Image),
                               ("overlay/compressed", CompressedImage)):
                self.legacy[name] = self.create_publisher(kind, "/lane/" + name, 1)
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.subscription = self.create_subscription(
            CompressedImage if c["compressed"] else Image, c["image_topic"], self.receive, qos)
        self.timer = self.create_timer(c["diagnostics_period"], self.diagnostics)
        self.add_on_set_parameters_callback(self.validate_update)
        self.debug_buffer = LatestFrameBuffer() if c['async_debug_images'] else None
        self.debug_worker = None
        if self.debug_buffer is not None:
            self.debug_worker = threading.Thread(target=self.work_debug, name='dinov2_latest_preview', daemon=False)
            self.debug_worker.start()
        self.worker = threading.Thread(target=self.work, name="dinov2_latest_frame", daemon=False)
        self.worker.start()
        self.get_logger().info("Ready: " + json.dumps({"input": c["image_topic"],
            "runtime": self.runtime_info, "geometry": {k: c[k] for k in GEOMETRY_DEFAULTS}}))

    def validate_update(self, parameters):
        changed = any((p.name == "use_sim_time" and p.value)
                      or (p.name in self.cfg and p.value != self.cfg[p.name]) for p in parameters)
        return SetParametersResult(successful=not changed,
                                   reason="Restart perception to change settings" if changed else "")

    def receive(self, message):
        self.last_received = time.monotonic()
        self.count += 1
        if self.count % self.cfg["every_n"] == 0:
            source_ns = message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec
            age = self.age(source_ns)
            # Invalid-age messages still reach the existing freshness handler.
            # A bad future stamp must never advance the ordering watermark.
            ordered_stamp = (source_ns if self.cfg['reject_out_of_order_frames']
                             and source_ns > 0 and age is not None
                             and -.1 <= age <= self.cfg['maximum_source_age'] else None)
            self.buffer.put(message, source_stamp_ns=ordered_stamp)

    def age(self, source_ns):
        now = self.get_clock().now().nanoseconds
        return (now - source_ns) / 1e9 if now > 0 and source_ns > 0 else None

    def publish_state(self, state, yellow=0, white=0):
        self.state_pub.publish(UInt8(data=state))
        self.yellow_pub.publish(UInt8(data=yellow))
        self.white_pub.publish(UInt8(data=white))
        if "state" in self.legacy:
            self.legacy["state"].publish(UInt8(data=state))

    def invalidate(self, source_ns):
        self.det.reset()
        self.width_memory.reset()
        self.geometry_pub.publish(String(data=json.dumps(invalid_observation(
            source_ns, 'stale source image or processing failure'))))
        if self.count_publishers(self.lane_pub.topic_name) == 1:
            self.publish_state(0)
        with self.lock:
            self.metrics["latest"] = {"source_stamp_ns": source_ns, "fresh": False,
                                      "lane_published": False, "lane_state": 0,
                                      "lane_center": None}

    def publish_images(self, image_bgr, result, header, inference_seconds):
        active = requested_publishers(self.debug_pubs, self.cfg["lazy_debug_images"])
        alias = self.legacy.get("overlay/compressed")
        want_alias = alias is not None and alias.get_subscription_count() > 0
        names = set(active)
        if want_alias:
            names.add("image_overlay")
        legacy_mask = self.legacy.get('mask')
        want_legacy_mask = legacy_mask is not None and legacy_mask.get_subscription_count() > 0
        if not names and not want_legacy_mask:
            return False
        images = render(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), result["gated"],
                        result["geometry"], 1 / max(inference_seconds, 1e-9),
                        self.cfg["roi_y_start"], requested=names,
                        roi_x_start=self.cfg["roi_x_start"], roi_x_end=self.cfg["roi_x_end"],
                        model_label=self.cfg["model_label"])
        cache = {}
        for name in names:
            extension = ".png" if name in ("image_segmentation", "yellow_mask", "white_mask") else ".jpg"
            key = (id(images[name]), extension)
            if key not in cache:
                ok, data = cv2.imencode(extension, images[name])
                if not ok:
                    raise ValueError("Debug encoding failed")
                msg = CompressedImage()
                msg.header, msg.format, msg.data = header, extension[1:], data.tobytes()
                cache[key] = msg
            if name in active:
                active[name].publish(cache[key])
            if name == "image_overlay" and want_alias:
                alias.publish(cache[key])
        if want_legacy_mask:
            grid = result["grid"]
            msg = Image()
            msg.header, msg.height, msg.width = header, grid.shape[0], grid.shape[1]
            msg.encoding, msg.step, msg.data = "mono8", grid.shape[1], grid.tobytes()
            legacy_mask.publish(msg)
        return True

    def process_debug_frame(self, *frame):
        started = time.monotonic()
        published = self.publish_images(*frame)
        elapsed = time.monotonic() - started
        if published:
            with self.lock:
                self.metrics['debug_frames'] += 1
                n = self.metrics['debug_frames']
                self.metrics['mean_debug_seconds'] += (elapsed-self.metrics['mean_debug_seconds'])/n

    def work_debug(self):
        rate = self.cfg['debug_image_rate_limit']
        next_start = 0.
        while not self.stop.is_set():
            # Wait before taking the pending slot so the preview uses the newest
            # frame at its scheduled time, rather than holding an older frame.
            if rate > 0 and self.stop.wait(max(0., next_start-time.monotonic())):
                break
            item = self.debug_buffer.take()
            if item is None or self.stop.is_set():
                break
            frame, _ = item
            next_start = time.monotonic() + (1/rate if rate > 0 else 0.)
            try:
                self.process_debug_frame(*frame)
            except Exception as exc:
                with self.lock:
                    self.metrics['debug_errors'] += 1
                self.get_logger().error(f'Preview failed: {type(exc).__name__}: {exc}', throttle_duration_sec=5.)

    def work(self):
        c = self.cfg
        next_start = 0.
        while not self.stop.is_set():
            if c["inference_rate_limit"] > 0 and self.stop.wait(max(0., next_start - time.monotonic())):
                break
            item = self.buffer.take()
            if item is None:
                break
            message, received_at = item
            started = time.monotonic()
            next_start = started + (1 / c["inference_rate_limit"] if c["inference_rate_limit"] else 0)
            stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
            try:
                age = self.age(stamp)
                input_age = age
                if age is not None and not -.1 <= age <= c["maximum_source_age"]:
                    with self.lock:
                        self.metrics["stale_frames"] += 1
                    self.invalidate(stamp)
                    continue
                image = (cv2.imdecode(np.frombuffer(message.data, np.uint8), cv2.IMREAD_COLOR)
                         if c["compressed"] else image_to_bgr(message))
                if image is None:
                    raise ValueError("Cannot decode camera image")
                decode_seconds = time.monotonic() - started
                inference_start = time.monotonic()
                result = self.det.process(image)
                inference_seconds = time.monotonic() - inference_start
                if self.stop.is_set():
                    break
                geometry = result["geometry"]
                age = self.age(stamp)
                publish_start = time.monotonic()
                fresh = age is None or -.1 <= age <= c["maximum_source_age"]
                unique = self.count_publishers(self.lane_pub.topic_name) == 1
                if c['track_single_boundary_width']:
                    geometry = self.width_memory.apply(geometry, image.shape[1], image.shape[0], stamp,
                        message.header.frame_id, fresh=fresh and age is not None and -.1 <= age <= .8,
                        unique=unique)
                    result['geometry'] = geometry
                    result['centre'] = None if geometry.center is None else geometry.center / 500. - 1.
                observation = observe(geometry, image.shape[1], image.shape[0], stamp,
                                      message.header.frame_id, fresh, unique)
                observation['source_age_seconds'] = age
                self.geometry_pub.publish(String(data=json.dumps(observation)))
                published = False
                if unique:
                    self.publish_state(geometry.state if fresh else 0,
                                       geometry.yellow_reliability if fresh else 0,
                                       geometry.white_reliability if fresh else 0)
                    if fresh and geometry.center is not None:
                        self.lane_pub.publish(Float64(data=geometry.center))
                        if "centre" in self.legacy:
                            self.legacy["centre"].publish(Float64(data=geometry.center / 500. - 1.))
                        published = True
                publish_seconds = time.monotonic() - publish_start
                debug_frame = (image, result, message.header, inference_seconds)
                if self.debug_buffer is not None:
                    self.debug_buffer.put(debug_frame)
                else:
                    self.process_debug_frame(*debug_frame)
                elapsed = time.monotonic() - started
                with self.lock:
                    self.metrics["processed_frames"] += 1
                    n = self.metrics["processed_frames"]
                    self.metrics["lane_publications"] += int(published)
                    self.metrics["stale_frames"] += int(not fresh)
                    for key, value in (("mean_inference_seconds", inference_seconds),
                                       ('mean_decode_seconds', decode_seconds),
                                       ('mean_lane_publish_seconds', publish_seconds),
                                       ("mean_processing_seconds", elapsed)):
                        self.metrics[key] += (value - self.metrics[key]) / n
                    self.metrics["latest"] = {
                        "source_stamp_ns": stamp, "source_frame_id": message.header.frame_id,
                        "source_to_lane_seconds_ros_clock": age,
                        "buffer_wait_seconds": started - received_at,
                        'source_age_at_start_ros_clock': input_age,
                        'decode_seconds': decode_seconds, 'lane_publish_seconds': publish_seconds,
                        "inference_seconds": inference_seconds, "runtime_seconds": inference_seconds,
                        "native_shape": list(image.shape[:2]), "fresh": fresh,
                        "unique_lane_publisher": unique, "lane_state": geometry.state,
                        "lane_center": geometry.center, "lane_published": published,
                        "single_boundary_width": geometry.single_boundary_width,
                        "yellow_detected": geometry.yellow_reliability > 50,
                        "white_detected": geometry.white_reliability > 50,
                        "yellow_reliability": geometry.yellow_reliability,
                        "segmentation": result["segmentation"],
                        "white_reliability": geometry.white_reliability, "reason": geometry.reason}
                    self.timings.append(elapsed)
            except Exception as exc:
                with self.lock:
                    self.metrics["errors"] += 1
                self.invalidate(stamp)
                self.get_logger().error(f"Frame failed: {type(exc).__name__}: {exc}", throttle_duration_sec=5.)

    def diagnostics(self):
        now = time.monotonic()
        self.runtime_info['cuda_graph_captures'] = self.det.extractor.graph_captures
        with self.lock:
            snapshot = {**self.metrics, "latest": dict(self.metrics["latest"] or {})}
            timings = list(self.timings)
        elapsed = now - self.started
        latest = snapshot["latest"]
        age = self.age(latest.get("source_stamp_ns", 0))
        silent = None if self.last_received is None else now - self.last_received
        recent = (silent is not None and silent <= self.cfg["maximum_source_age"]
                  and (age is None or -.1 <= age <= self.cfg["maximum_source_age"]))
        others = max(0, self.count_publishers(self.lane_pub.topic_name) - 1)
        snapshot.update(self.buffer.counts())
        if self.debug_buffer is not None:
            snapshot.update({'debug_'+key:value for key,value in self.debug_buffer.counts().items()})
        snapshot.update({
            'async_debug_images': self.cfg['async_debug_images'],
            'debug_image_rate_limit': self.cfg['debug_image_rate_limit'],
            'reject_out_of_order_frames': self.cfg['reject_out_of_order_frames'],
            'processing_timing_scope': 'inference worker; asynchronous preview time is reported separately' if self.debug_buffer is not None else 'inference worker including preview',
            "runtime": self.runtime_info, "input_image_topic": self.cfg["image_topic"],
            "geometry": {k: self.cfg[k] for k in GEOMETRY_DEFAULTS},
            "postprocessing": {k: self.cfg[k] for k in ("white_refine", "white_min_probability",
                                                         "white_min_margin", "white_close", "close", "mask_interpolation",
                                                         "preserve_mask_connectivity", "track_single_boundary_width")},
            "elapsed_wall_seconds": elapsed, "processing_fps_wall": snapshot["processed_frames"] / elapsed,
            "lane_fps_wall": snapshot["lane_publications"] / elapsed,
            "inference_fps_latest": 1 / latest["runtime_seconds"] if latest.get("runtime_seconds") else 0.,
            "processing_fps_window": len(timings) / sum(timings) if sum(timings) else 0.,
            "latest_image_age_ros_clock": age, "camera_silent_wall_seconds": silent,
            "other_lane_publishers": others,
            "yellow_detected": bool(recent and latest.get("yellow_detected")),
            "white_detected": bool(recent and latest.get("white_detected")),
            "lane_center_available": bool(recent and latest.get("fresh") and latest.get("lane_published") and not others),
        })
        if others:
            self.get_logger().error("Another /detect/lane publisher exists; suppressing lane output")
        self.status_pub.publish(String(data=json.dumps(snapshot)))
        self.get_logger().info(json.dumps({key: snapshot[key] for key in (
            "processed_frames", "errors", "stale_frames", "processing_fps_wall", "lane_center_available")}))

    def destroy_node(self):
        self.stop.set()
        self.buffer.close()
        if self.debug_buffer is not None:
            self.debug_buffer.close()
        self.worker.join()
        if self.debug_worker is not None:
            self.debug_worker.join()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = LaneNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
