# Self-Supervised-based-lane-follower-using-Dinov2-Model
This repository is the extended part of **AutoRace Controller lane follower with Turtlebot3**. For the part 2 we use Self-supervised deep learning method to detect lane of autorace control board. A DinoV2 model is used to make the classical autorace controller more robust with respect of different lighting 


## DINOv2 source workspace

The deployable ROS 2 workspace, model assets and original training utilities are now included. See [DINO_WORKSPACE.txt](DINO_WORKSPACE.txt) for the file structure, dependencies, build/run commands and companion AutoRace integration. Generated outputs, results and recordings are excluded.


## Included control and camera packages

This workspace now includes `turtlebot3_autorace_mission` and `turtlebot3_autorace_camera`, alongside `dinov2_model`. The mission package contains the adaptive controller (`control_lane_adaptive.py`, `adaptive_lane.py` and `control_lane_adaptive.launch.py`) and the original AutoRace controller.

Run `bash scripts/build.sh` to build all three packages. `bash scripts/control.sh` runs the adaptive controller in preview mode. Hardware motor output requires the explicit `dry_run:=false` launch argument; see [DINO_WORKSPACE.txt](DINO_WORKSPACE.txt) for the full command and camera/perception prerequisites.
