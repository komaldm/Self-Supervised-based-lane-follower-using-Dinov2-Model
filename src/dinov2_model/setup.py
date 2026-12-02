from glob import glob
from pathlib import Path
from setuptools import find_packages, setup

NAME = "dinov2_model"

setup(
    name=NAME, version="0.1.0", packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + NAME]),
        ("share/" + NAME, ["package.xml", "README.md", "NOTICE", "LICENSE-MIT",
                           "LICENSE-APACHE", "requirements-hardware.txt", "requirements-gpu.txt"]),
        ("share/" + NAME + "/launch", glob("launch/*.launch.py")),
        ("share/" + NAME + "/config", glob("config/*.yaml")),
        *[("share/" + NAME + "/" + str(p.parent), [str(p)])
          for p in Path("models").rglob("*") if p.is_file() and ".cache" not in p.parts],
    ],
    install_requires=["setuptools"], zip_safe=False,
    maintainer="TurtleBot3 Lane Team", maintainer_email="team@example.com",
    description="Independent DINOv2 teacher-head lane perception with AutoRace topics",
    license="MIT AND Apache-2.0", tests_require=["pytest"],
    entry_points={"console_scripts": ["lane_node = dinov2_model.lane_node:main",
                                     "presentation_node = dinov2_model.presentation_node:main"]},
)
