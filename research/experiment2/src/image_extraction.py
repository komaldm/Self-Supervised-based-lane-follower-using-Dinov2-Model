#!/usr/bin/env python3

import glob
import os
import sys

import cv2
import numpy as np
import rosbag2_py

from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image


TOPIC_NAME = "/camera/image"


def ros_image_to_cv2(msg):
    """
    Convert sensor_msgs/msg/Image directly to a NumPy/OpenCV image
    without using cv_bridge.
    """

    encoding_map = {
        "mono8": (np.uint8, 1),
        "8UC1": (np.uint8, 1),
        "mono16": (np.uint16, 1),
        "16UC1": (np.uint16, 1),
        "rgb8": (np.uint8, 3),
        "bgr8": (np.uint8, 3),
        "rgba8": (np.uint8, 4),
        "bgra8": (np.uint8, 4),
    }

    if msg.encoding not in encoding_map:
        raise ValueError(f"Unsupported image encoding: {msg.encoding}")

    dtype = encoding_map[msg.encoding][0]
    channels = encoding_map[msg.encoding][1]

    image = np.frombuffer(msg.data, dtype=dtype)

    if channels == 1:
        image = image.reshape(msg.height, msg.width)
    else:
        image = image.reshape(msg.height, msg.width, channels)

    # OpenCV expects BGR/BGRA rather than RGB/RGBA
    if msg.encoding == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    elif msg.encoding == "rgba8":
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)

    return image


def read_metadata(bag_path, topic_of_interest):
    metadata_io = rosbag2_py.Info()
    metadata = metadata_io.read_metadata(bag_path, "sqlite3")

    image_count = 0

    for topic_info in metadata.topics_with_message_count:
        if topic_info.topic_metadata.name == topic_of_interest:
            image_count = topic_info.message_count
            break

    return image_count

def find_folders(root_path):
    paths = []
    for fp in glob.glob(os.path.join(root_path, "*"), recursive=False):
        if os.path.isdir(fp):
            dir_path = os.path.realpath(fp)
            paths.append(dir_path)

    paths = sorted(paths, key=lambda x: os.path.basename(x))
    return paths

def open_rosbag(bag_path):
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id="sqlite3")
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr")
    reader.open(storage_options, converter_options)
    topic_types = reader.get_all_topics_and_types()

    print("Available topics:")
    for topic in topic_types:
        print(f"  {topic.name}: {topic.type}")

    if TOPIC_NAME not in [t.name for t in topic_types]:
        print(f"\nTopic '{TOPIC_NAME}' not found.")
        return None

    return reader

def count_image_files(path, extension):
    counter = 0
    for fp in glob.glob(os.path.join(path, f"**/*.{extension}"), recursive=True):
        if os.path.isfile(fp):
            counter += 1
    return counter

def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <rosbag_folder> <output_images_dir>")
        sys.exit(1)

    root_path = sys.argv[1]
    output_root_path = sys.argv[2]
    bag_paths = find_folders(root_path)

    should_stop = False
    for bag_path in bag_paths:
        reader = open_rosbag(bag_path)
        if reader is None:
            print(f"Skipping path {bag_path}")
            continue

        print(f"Found rosbag at {bag_path}")

        output_path = os.path.join(output_root_path, os.path.basename(bag_path))
        os.makedirs(output_path, exist_ok=True)
        print(f"Output directory: {output_path}")

        counter = 0
        step = 70
        N_msgs = read_metadata(bag_path, TOPIC_NAME)

        print(f"Number of images in {TOPIC_NAME}: {N_msgs}")
        print(f"Number of images using an step of {step} : {int(N_msgs / step)}")
        print(f"\nReading {TOPIC_NAME}")

        frame_counter = 0
        while reader.has_next():
            topic, data, timestamp = reader.read_next()

            output_filename = os.path.join(output_path, f"{frame_counter:06}.png")

            counter += 1
            if (counter % step) != 0:
                continue

            if topic != TOPIC_NAME:
                continue

            msg = deserialize_message(data, Image)

            image = ros_image_to_cv2(msg)
            cv2.imshow("ROS2 bag - camera", image)
            cv2.imwrite(output_filename, image)
            frame_counter += 1

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                should_stop=True
                break

        if should_stop:
            break

    cv2.destroyAllWindows()
    N_imgs = count_image_files(output_root_path, "png")
    print(f"Extracted {N_imgs} images")

if __name__ == "__main__":
    main()