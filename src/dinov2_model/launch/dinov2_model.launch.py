"""Independent second-experiment perception; no controller is launched."""
from pathlib import Path
import math
import os
import shlex
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def make_node(context):
    def argument(name, default=''):
        return LaunchConfiguration(name, default=default).perform(context)

    if argument("use_sim_time").lower() != "false":
        raise ValueError("Real hardware requires use_sim_time:=false")
    yellow_side = argument("yellow_side")
    if yellow_side not in ("left", "right"):
        raise ValueError("yellow_side must be left or right")
    profile = argument("head_profile")
    if profile not in ("teacher", "baseline"):
        raise ValueError("head_profile must be teacher or baseline")
    share = Path(get_package_share_directory("dinov2_model"))
    parameters = [str(share / "config/dinov2_model.yaml")]
    if profile == "baseline":
        parameters.append(str(share / "config/baseline.yaml"))
    if argument("config"):
        config = Path(argument("config")).expanduser()
        if not config.is_file():
            raise ValueError(f"Missing parameter file: {config}")
        parameters.append(str(config))
    overrides = {"use_sim_time": False, "yellow_side": yellow_side}
    device = argument('device', 'auto')
    if device not in ('auto', 'cpu', 'cuda'):
        raise ValueError('device must be auto, cpu or cuda')
    amp = argument('use_amp', 'false').lower()
    if amp not in ('true', 'false'):
        raise ValueError('use_amp must be true or false')
    overrides.update(device=device, use_amp=amp == 'true')
    graph = argument('use_cuda_graph', 'false').lower()
    if graph not in ('true', 'false'):
        raise ValueError('use_cuda_graph must be true or false')
    if graph == 'true' and (device == 'cpu' or amp == 'true'):
        raise ValueError('use_cuda_graph requires CUDA FP32')
    overrides['use_cuda_graph'] = graph == 'true'
    asynchronous = argument('async_debug_images', 'true').lower()
    if asynchronous not in ('true', 'false'):
        raise ValueError('async_debug_images must be true or false')
    overrides['async_debug_images'] = asynchronous == 'true'
    ordered = argument('reject_out_of_order_frames', 'true').lower()
    if ordered not in ('true', 'false'):
        raise ValueError('reject_out_of_order_frames must be true or false')
    overrides['reject_out_of_order_frames'] = ordered == 'true'
    if argument('debug_image_rate_limit'):
        rate = float(argument('debug_image_rate_limit'))
        if not math.isfinite(rate) or rate < 0:
            raise ValueError('debug_image_rate_limit must be finite and nonnegative')
        if rate > 0 and asynchronous != 'true':
            raise ValueError('debug_image_rate_limit requires async_debug_images:=true')
        overrides['debug_image_rate_limit'] = rate
    prefix = ''
    if argument('python_executable'):
        python = Path(argument('python_executable')).expanduser()
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f'Python executable is missing or not executable: {python}')
        prefix = shlex.quote(str(python))
    interpolation = argument("mask_interpolation")
    if interpolation:
        if interpolation not in ("nearest", "bilinear"):
            raise ValueError("mask_interpolation must be nearest or bilinear")
        overrides["mask_interpolation"] = interpolation
    if argument("input_image_topic"):
        overrides["image_topic"] = argument("input_image_topic")
    parameters.append(overrides)
    return [Node(package="dinov2_model", executable="lane_node", name="dinov2_model",
                 output="screen", parameters=parameters, prefix=prefix)]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("input_image_topic", default_value="",
                              description="Defaults to /camera/image_rect/compressed in YAML"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("yellow_side", default_value="left",
                              description="left: normal direction; right: inverse direction"),
        DeclareLaunchArgument("mask_interpolation", default_value="",
                              description="bilinear: smoother contours; nearest: previous patch masks; empty: YAML"),
        DeclareLaunchArgument("head_profile", default_value="teacher"),
        DeclareLaunchArgument('device', default_value='auto', description='auto, cpu or cuda; explicit cuda fails if unavailable'),
        DeclareLaunchArgument('use_amp', default_value='false', description='Optional CUDA fp16 backbone; false keeps FP32 comparison'),
        DeclareLaunchArgument('use_cuda_graph', default_value='false', description='Optional cached CUDA FP32 backbone execution; same weights and input resolution'),
        DeclareLaunchArgument('python_executable', default_value='', description='Python interpreter prefix; select the isolated CUDA environment'),
        DeclareLaunchArgument('async_debug_images', default_value='true', description='Render previews in a separate latest-frame worker; false restores synchronous comparison'),
        DeclareLaunchArgument('reject_out_of_order_frames', default_value='true', description='Reject older or duplicate fresh source timestamps before inference'),
        DeclareLaunchArgument('debug_image_rate_limit', default_value='', description='Optional asynchronous preview rate cap in Hz; 0 is unlimited; lane inference stays uncapped'),
        DeclareLaunchArgument("config", default_value="", description="Optional parameter overrides"),
        OpaqueFunction(function=make_node),
    ])
