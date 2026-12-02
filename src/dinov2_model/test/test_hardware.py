"""Meaningful regressions for the new head and the native AutoRace interface."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from sensor_msgs.msg import Image

from dinov2_model.compatibility import compatible_geometry, restore_prediction, validate_geometry, GEOMETRY_DEFAULTS
from dinov2_model.frame_buffer import LatestFrameBuffer
from dinov2_model.head_model import build_head
from dinov2_model.lane_common import crop_resize, to_model_input
from dinov2_model.lane_geometry import estimate, road_roi
from dinov2_model.lane_node import image_to_bgr
from dinov2_model.visualization import render, encode

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("profile", ["head_teacher", "head"])
def test_supplied_checkpoints_fit_training_architecture(profile):
    checkpoint = torch.load(ROOT / "models" / profile / "head.pt", map_location="cpu", weights_only=True)
    cfg = checkpoint["cfg"]
    assert cfg == {"model": "facebook/dinov2-small", "roi_top": .4, "width": 560,
                   "in_ch": 384, "hidden": 128}
    torch.set_num_threads(4)
    head = build_head(cfg["in_ch"], cfg["hidden"]).eval()
    head.load_state_dict(checkpoint["state"], strict=True)
    assert all(torch.isfinite(value).all() for value in checkpoint["state"].values())
    with torch.inference_mode():
        prediction = head(torch.zeros((1, 384, 18, 40)))
    assert prediction.shape == (1, 3, 18, 40)
    assert torch.isfinite(prediction).all()
    assert head[4][0].dilation == (2, 2)


def test_training_crop_and_rgb_normalization_preserved():
    image = np.zeros((600, 800, 3), np.uint8)
    image[:240] = 255
    image[240:] = (0, 0, 255)
    crop = crop_resize(image, .4, 560)
    assert crop.shape == (252, 560, 3)
    assert np.all(crop == (0, 0, 255))
    tensor = to_model_input([crop])
    expected = (np.array([1., 0., 0.]) - [.485, .456, .406]) / [.229, .224, .225]
    assert tensor.shape == (1, 3, 252, 560)
    assert np.allclose(tensor[0, :, 100, 100], expected, atol=1e-6)


def scene():
    grid = np.zeros((18, 40), np.uint8)
    grid[:, 8:10] = 1
    grid[:, 30:32] = 2
    return grid


def test_crop_restoration_and_post_roi_keep_full_image_center_units():
    grid = scene()
    restored = restore_prediction(grid, (600, 800), .4)
    assert restored.shape == (600, 800)
    assert not restored[:240].any()
    gated, geometry = compatible_geometry(grid, (600, 800), .4)
    assert geometry.state == 2 and geometry.center == pytest.approx(500, abs=1)
    assert (gated[~road_roi((600, 800), .48)] == 255).all()
    # Moving the two boundaries inside an asymmetric ROI must not recenter the window.
    moved = np.zeros_like(grid)
    moved[:, 20:22], moved[:, 32:34] = 1, 2
    _, shifted = compatible_geometry(moved, (600, 800), .4, roi_x_start=.2, roi_x_end=.9)
    assert shifted.state == 2 and 650 < shifted.center < 700
    _, excluded = compatible_geometry(grid, (600, 800), .4, roi_x_start=.3, roi_x_end=.7)
    assert excluded.center is None and excluded.state == 0


def test_single_boundary_offsets_and_loss():
    prediction = np.zeros((600, 800), np.uint8)
    prediction[288:, 197:204] = 1
    _, yellow = estimate(prediction)
    assert yellow.state == 1 and yellow.center == pytest.approx(530)
    _, missing = estimate(np.zeros_like(prediction))
    assert missing.state == 0 and missing.center is None


@pytest.mark.parametrize("left,right", [(-.1, 1.), (.3, .3), (.9, .1), (0., 1.1), (float("nan"), 1.)])
def test_invalid_horizontal_roi_rejected(left, right):
    with pytest.raises(ValueError):
        validate_geometry({**GEOMETRY_DEFAULTS, "roi_x_start": left, "roi_x_end": right})


def test_raw_image_with_byte_padding_and_rgb_order():
    message = Image(height=2, width=2, encoding="rgb8", step=7)
    message.data = bytes([255, 0, 0, 0, 255, 0, 99, 0, 0, 255, 255, 255, 255, 77])
    bgr = image_to_bgr(message)
    assert bgr.tolist() == [[[0, 0, 255], [0, 255, 0]], [[255, 0, 0], [255, 255, 255]]]


def test_debug_native_size_masks_and_lossless_transport():
    gated, geometry = compatible_geometry(scene(), (600, 800), .4)
    images = render(np.zeros((600, 800, 3), np.uint8), gated, geometry, 3., model_label="DINOv2 teacher")
    assert set(images) == {"image_segmentation", "image_overlay", "image_lane_center", "yellow_mask", "white_mask"}
    for name, image in images.items():
        assert image.shape[:2] == (600, 800)
        decoded = cv2.imdecode(np.frombuffer(encode(image, ".png"), np.uint8), cv2.IMREAD_UNCHANGED)
        assert np.array_equal(decoded, image), name
    assert set(np.unique(images["yellow_mask"])) == {0, 255}
    assert not images["yellow_mask"][:287].any()


def test_latest_frame_replaces_old_work_and_closes():
    buffer = LatestFrameBuffer()
    buffer.put("old")
    buffer.put("latest")
    assert buffer.counts()["replaced_frames"] == 1
    assert buffer.take()[0] == "latest"
    buffer.close()
    assert buffer.take() is None


def test_launch_is_perception_only_and_selects_profiles(monkeypatch, tmp_path):
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "logs"))
    spec = importlib.util.spec_from_file_location("second_experiment_launch", ROOT / "launch/dinov2_model.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "get_package_share_directory", lambda _: str(ROOT))
    monkeypatch.setattr(module, "Node", lambda **kwargs: kwargs)
    from launch import LaunchContext
    context = LaunchContext()
    context.launch_configurations.update({"head_profile": "teacher", "input_image_topic": "/test/camera/compressed",
                                         "use_sim_time": "false", "config": "", "yellow_side": "left",
                                         "mask_interpolation": ""})
    nodes = module.make_node(context)
    assert len(nodes) == 1 and nodes[0]["executable"] == "lane_node"
    assert nodes[0]["package"] == "dinov2_model"
    assert nodes[0]["parameters"][-1]["image_topic"] == "/test/camera/compressed"
    assert nodes[0]["parameters"][-1]["yellow_side"] == "left"
    context.launch_configurations["mask_interpolation"] = "nearest"
    assert module.make_node(context)[0]["parameters"][-1]["mask_interpolation"] == "nearest"
    context.launch_configurations["mask_interpolation"] = "blur"
    with pytest.raises(ValueError, match="mask_interpolation"):
        module.make_node(context)
    context.launch_configurations["mask_interpolation"] = "bilinear"
    context.launch_configurations["yellow_side"] = "right"
    assert module.make_node(context)[0]["parameters"][-1]["yellow_side"] == "right"
    context.launch_configurations["head_profile"] = "baseline"
    assert str(ROOT / "config/baseline.yaml") in module.make_node(context)[0]["parameters"]
    context.launch_configurations["yellow_side"] = "auto"
    with pytest.raises(ValueError, match="yellow_side"):
        module.make_node(context)
    context.launch_configurations["yellow_side"] = "right"
    context.launch_configurations["use_sim_time"] = "true"
    with pytest.raises(ValueError):
        module.make_node(context)
    context.launch_configurations['use_sim_time'] = 'false'
    context.launch_configurations.update(device='cuda', use_amp='false', python_executable='/usr/bin/python3')
    node = module.make_node(context)[0]
    assert node['parameters'][-1]['device'] == 'cuda'
    assert node['parameters'][-1]['use_amp'] is False
    assert node['prefix'] == '/usr/bin/python3'
    context.launch_configurations['device'] = 'invalid'
    with pytest.raises(ValueError, match='device'):
        module.make_node(context)
    context.launch_configurations['device'] = 'cpu'
    context.launch_configurations['use_amp'] = 'sometimes'
    with pytest.raises(ValueError, match='use_amp'):
        module.make_node(context)
    context.launch_configurations['use_amp'] = 'true'
    context.launch_configurations['python_executable'] = '/missing/gpu/python'
    with pytest.raises(ValueError, match='executable'):
        module.make_node(context)
    context.launch_configurations.update(python_executable='', use_amp='false',
                                         async_debug_images='true', debug_image_rate_limit='10.0')
    overrides = module.make_node(context)[0]['parameters'][-1]
    assert overrides['debug_image_rate_limit'] == 10.0
    assert overrides['async_debug_images'] is True
    assert overrides['reject_out_of_order_frames'] is True
    context.launch_configurations['reject_out_of_order_frames'] = 'false'
    assert module.make_node(context)[0]['parameters'][-1]['reject_out_of_order_frames'] is False
    context.launch_configurations['reject_out_of_order_frames'] = 'invalid'
    with pytest.raises(ValueError, match='reject_out_of_order_frames'):
        module.make_node(context)
    context.launch_configurations['reject_out_of_order_frames'] = 'true'
    for rate in ('-1', 'nan', 'inf'):
        context.launch_configurations['debug_image_rate_limit'] = rate
        with pytest.raises(ValueError, match='finite and nonnegative'):
            module.make_node(context)
    context.launch_configurations.update(async_debug_images='false', debug_image_rate_limit='10.0')
    with pytest.raises(ValueError, match='requires async_debug_images'):
        module.make_node(context)


def test_runtime_does_not_import_first_experiment():
    import ast
    for path in (ROOT / "dinov2_model").glob("*.py"):
        for item in ast.walk(ast.parse(path.read_text())):
            if isinstance(item, ast.ImportFrom):
                assert not (item.module or "").startswith(("dinov3_model", "lane_dino"))
            if isinstance(item, ast.Import):
                assert all(not alias.name.startswith(("dinov3_model", "lane_dino")) for alias in item.names)
    cfg = yaml.safe_load((ROOT / "config/dinov2_model.yaml").read_text())["/**/dinov2_model"]["ros__parameters"]
    assert (cfg["roi_y_start"], cfg["roi_x_start"], cfg["roi_x_end"]) == (.55, 0., 1.)
