"""Opt-in real-model ROS contract check on isolated, non-actuator topics."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("DINOV2_ROS_TESTS") != "1",
                                reason="Requires explicitly enabled isolated ROS networking")
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("yellow_side", ["left", "right"])
def test_real_model_topics_headers_staleness_and_duplicate_suppression(yellow_side, tmp_path):
    assert os.environ.get("ROS_DOMAIN_ID") == "173", "Use the documented isolated test domain 173"
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import Float64, String, UInt8
    prefix = "/dinov2_test_" + uuid.uuid4().hex
    topics = {
        "/detect/lane": Float64,
        "/dinov3_preview/lane_state": UInt8,
        "/dinov3_preview/yellow_line_reliability": UInt8,
        "/dinov3_preview/white_line_reliability": UInt8,
        "/dinov3/status": String,
        "/dinov3/lane_geometry": String,
        **{f"/dinov3/{name}/compressed": CompressedImage for name in (
            "image_segmentation", "image_overlay", "image_lane_center", "yellow_mask", "white_mask")},
    }
    remaps = {name: prefix + name for name in topics}
    camera = prefix + "/camera/compressed"
    gpu_python = os.environ.get('DINOV2_TEST_PYTHON')
    cuda_graph = os.environ.get('DINOV2_TEST_CUDA_GRAPH') == '1'
    label = ('gpu_graph_' if cuda_graph else 'gpu_' if gpu_python else '') + yellow_side
    output = ROOT / f"validation/ros_integration_{label}.log"
    output.parent.mkdir(parents=True, exist_ok=True)
    args = ["ros2", "run", "dinov2_model", "lane_node", "--ros-args", "--params-file",
            str(ROOT / "config/dinov2_model.yaml"), "-p", "image_topic:=" + camera,
            "-p", "diagnostics_period:=0.5", "-p", "yellow_side:=" + yellow_side]
    for source, target in remaps.items():
        args += ["-r", source + ":=" + target]
    if gpu_python:
        # Exercise the actual installed launch arguments and Python prefix,
        # injecting private topic remaps only in this temporary test harness.
        harness = tmp_path/'gpu_private.launch.py'
        source = ROOT/'launch/dinov2_model.launch.py'
        harness.write_text(
            'import importlib.util\n'
            f'spec=importlib.util.spec_from_file_location("actual_dino_launch",{str(source)!r})\n'
            'module=importlib.util.module_from_spec(spec)\nspec.loader.exec_module(module)\n'
            'real_node=module.Node\n'
            'def private_node(**kwargs):\n'
            f'    kwargs["remappings"]={list(remaps.items())!r}\n'
            '    return real_node(**kwargs)\n'
            'module.Node=private_node\n'
            'def generate_launch_description():\n'
            '    return module.generate_launch_description()\n')
        config = tmp_path/'test_config.yaml'
        config.write_text('/**/dinov2_model:\n  ros__parameters:\n    diagnostics_period: 0.5\n    debug_image_rate_limit: 10.0\n')
        args = ['ros2','launch',str(harness),'python_executable:='+gpu_python,
                'device:=cuda','use_amp:=false','input_image_topic:='+camera,
                'yellow_side:='+yellow_side,'config:='+str(config),
                'use_cuda_graph:='+str(cuda_graph).lower()]
    records = {name: [] for name in topics}
    statuses = []
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    probe = rclpy.create_node("dinov2_isolated_probe_" + uuid.uuid4().hex[:8])
    subscriptions = []
    def callback(name, message):
        records[name].append(message)
        if name == "/dinov3/status":
            statuses.append(json.loads(message.data))
    for name, kind in topics.items():
        subscriptions.append(probe.create_subscription(
            kind, remaps[name], lambda message, name=name: callback(name, message), 10))
    publisher = probe.create_publisher(CompressedImage, camera, 1)
    image_path = ROOT / "test/fixtures/hardware_camera.png"
    image = cv2.imread(str(image_path))
    assert image is not None
    if yellow_side == "right":
        image = cv2.flip(image, 1)
    ok, payload = cv2.imencode(".jpg", image)
    assert ok
    message = CompressedImage(format="jpeg", data=payload.tobytes())
    message.header.frame_id = "isolated_test_camera"

    def spin_for(seconds, publish=False, stale=False):
        end = time.monotonic() + seconds
        next_frame = 0.
        while time.monotonic() < end:
            if publish and time.monotonic() >= next_frame:
                stamp = probe.get_clock().now().nanoseconds - (10_000_000_000 if stale else 0)
                message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
                publisher.publish(message)
                next_frame = time.monotonic() + .1
            rclpy.spin_once(probe, timeout_sec=.03)

    with output.open("w") as log:
        process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        duplicate = None
        try:
            deadline = time.monotonic() + 25
            while probe.count_subscribers(camera) < 1 and time.monotonic() < deadline:
                assert process.poll() is None, output.read_text()
                rclpy.spin_once(probe, timeout_sec=.1)
            assert probe.count_subscribers(camera) == 1, output.read_text()
            spin_for(5., publish=True)
            assert all(records.values()), {name: len(values) for name, values in records.items()}
            assert statuses[-1]["errors"] == 0
            assert statuses[-1]["runtime"]["model"] == "DINOv2 teacher"
            assert statuses[-1]["runtime"]["gate_enabled"] is True
            if gpu_python:
                assert statuses[-1]['runtime']['device'] == 'cuda'
                assert statuses[-1]['runtime']['precision'] == 'float32'
                assert statuses[-1]['runtime']['gpu_name']
                assert statuses[-1]['runtime']['cuda_graph'] is cuda_graph
                if cuda_graph:
                    assert statuses[-1]['runtime']['cuda_graph_captures'] >= 1
            assert statuses[-1]["geometry"]["yellow_side"] == yellow_side
            assert statuses[-1]["geometry"]["roi_y_start"] == .55
            assert statuses[-1]['geometry']['maximum_boundary_gap'] == 24.
            assert statuses[-1]['geometry']['boundary_gap_fit_error'] == 8.
            assert statuses[-1]["postprocessing"]["white_refine"] is True
            assert statuses[-1]["postprocessing"]["white_close"] == 1
            assert statuses[-1]["postprocessing"]["mask_interpolation"] == "bilinear"
            assert statuses[-1]["postprocessing"]["preserve_mask_connectivity"] is True
            assert statuses[-1]['postprocessing']['track_single_boundary_width'] is True
            assert statuses[-1]["latest"]["segmentation"]["mask_interpolation"] == "bilinear"
            assert statuses[-1]["lane_center_available"] is True
            observation = json.loads(records['/dinov3/lane_geometry'][-1].data)
            assert observation['source_stamp_ns'] > 0
            assert observation['frame_id'] == 'isolated_test_camera'
            assert observation['valid'] and observation['centerline_samples']
            assert isinstance(observation['spatial_gap_repair']['lookahead_interpolated'], bool)
            assert observation['spatial_gap_repair']['yellow_rows'] >= 0
            assert isinstance(observation['single_boundary_width'], dict)
            assert observation['measurement_space'] == 'uncalibrated_camera_image'
            assert observation['near']['error_units'] is not None
            assert all(0 <= value.data <= 1000 for value in records["/detect/lane"])
            for name, kind in topics.items():
                if kind is CompressedImage:
                    sample = records[name][-1]
                    assert sample.header.frame_id == "isolated_test_camera"
                    assert sample.header.stamp.sec > 0
                    pixels = cv2.imdecode(np.frombuffer(sample.data, np.uint8), cv2.IMREAD_UNCHANGED)
                    assert pixels.shape[:2] == image.shape[:2]
                    if "_mask/" in name:
                        assert set(np.unique(pixels)) <= {0, 255}
            published_names = {name for name, _ in probe.get_publisher_names_and_types_by_node("dinov2_model", "/")}
            assert set(remaps.values()) <= published_names
            assert not any("cmd_vel" in name for name in published_names)
            fresh_counts = {name: len(values) for name, values in records.items()}

            # Replayed, still-fresh older frames must not reach inference or
            # replace the most recent valid lane result.
            spin_for(.3)
            high_stamp = max(json.loads(msg.data)['source_stamp_ns']
                             for msg in records['/dinov3/lane_geometry'])
            late_stamp = high_stamp-100_000_000
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(late_stamp, 1_000_000_000)
            lane_count = len(records['/detect/lane'])
            for _ in range(3):
                publisher.publish(message)
                spin_for(.2)
            assert statuses[-1]['out_of_order_frames'] > 0
            assert len(records['/detect/lane']) == lane_count
            assert statuses[-1]['errors'] == 0
            assert statuses[-1]['lane_center_available'] is True

            spin_for(1.5, publish=True, stale=True)
            assert statuses[-1]["stale_frames"] > 0
            assert statuses[-1]["lane_center_available"] is False
            assert not json.loads(records['/dinov3/lane_geometry'][-1].data)['valid']
            assert records["/dinov3_preview/lane_state"][-1].data == 0
            count = len(records["/detect/lane"])
            spin_for(.5, publish=True, stale=True)
            assert len(records["/detect/lane"]) == count

            duplicate = probe.create_publisher(Float64, remaps["/detect/lane"], 1)
            spin_for(2., publish=True)
            assert statuses[-1]["other_lane_publishers"] == 1
            assert statuses[-1]["lane_center_available"] is False
            count = len(records["/detect/lane"])
            spin_for(.7, publish=True)
            assert len(records["/detect/lane"]) == count
            report = {"domain": os.environ["ROS_DOMAIN_ID"], "prefix": prefix, "yellow_side": yellow_side,
                      "fresh_message_counts": fresh_counts, "types_and_headers_passed": True,
                      "stale_frames_suppressed": True, "duplicate_lane_publisher_suppressed": True,
                      "out_of_order_frames_suppressed": True,
                      "actuator_publishers": [], "status": statuses[-1]}
            (ROOT / f"validation/ros_integration_{label}.json").write_text(json.dumps(report, indent=2) + "\n")
        finally:
            if duplicate is not None:
                probe.destroy_publisher(duplicate)
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)
            probe.destroy_node()
            rclpy.shutdown()
    assert process.returncode == 0, output.read_text()
