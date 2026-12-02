#!/usr/bin/env python3
"""Extract subsampled frames from ROS1 (.bag) and ROS2 (folder / .db3 / .mcap) bags.

Uses the `rosbags` library, so no ROS installation is needed.

Example:
    python extract_frames.py --bags bags/day bags/night bags/lamp_on.bag \
        --out data/frames --hz 3

Each bag becomes one "session" (= one lighting condition by default). Splitting
train/val/test by session later avoids leakage between near-identical frames.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

IMAGE_TYPES = ("sensor_msgs/msg/Image", "sensor_msgs/Image")
COMPRESSED_TYPES = ("sensor_msgs/msg/CompressedImage", "sensor_msgs/CompressedImage")


def decode_raw(msg) -> np.ndarray:
    """sensor_msgs/Image -> BGR uint8."""
    enc = msg.encoding.lower()
    h, w = msg.height, msg.width
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(h, msg.step)[:, : w * 3].reshape(h, w, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == "rgb8" else img.copy()
    if enc in ("rgba8", "bgra8"):
        img = buf.reshape(h, msg.step)[:, : w * 4].reshape(h, w, 4)
        code = cv2.COLOR_RGBA2BGR if enc == "rgba8" else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(img, code)
    if enc in ("mono8", "8uc1"):
        img = buf.reshape(h, msg.step)[:, :w]
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Unsupported image encoding: {msg.encoding}")


def decode_compressed(msg) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cv2.imdecode failed on CompressedImage")
    return img


def find_image_topics(reader):
    return [c for c in reader.connections if c.msgtype in IMAGE_TYPES + COMPRESSED_TYPES]


def extract_bag(bag: Path, out_root: Path, topic, hz, max_frames, quality, writer_csv):
    session = bag.stem if bag.is_file() else bag.name
    out_dir = out_root / session
    out_dir.mkdir(parents=True, exist_ok=True)

    with AnyReader([bag], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        candidates = find_image_topics(reader)
        if not candidates:
            print(f"[{session}] no image topics found", file=sys.stderr)
            return 0
        if topic is None:
            names = sorted({c.topic for c in candidates})
            if len(names) > 1:
                print(f"[{session}] several image topics, pass --topic: {names}", file=sys.stderr)
                return 0
            topic_sel = names[0]
        else:
            topic_sel = topic
        conns = [c for c in candidates if c.topic == topic_sel]
        if not conns:
            print(f"[{session}] topic {topic_sel} not found", file=sys.stderr)
            return 0

        min_dt = int(1e9 / hz) if hz > 0 else 0
        last_t, n_saved = None, 0
        for conn, t, raw in reader.messages(connections=conns):
            if last_t is not None and (t - last_t) < min_dt:
                continue
            msg = reader.deserialize(raw, conn.msgtype)
            try:
                img = decode_compressed(msg) if conn.msgtype in COMPRESSED_TYPES else decode_raw(msg)
            except ValueError as e:
                print(f"[{session}] skipped frame: {e}", file=sys.stderr)
                continue
            name = f"{session}_{n_saved:06d}.png"
            cv2.imwrite(str(out_dir / name), img)
            writer_csv.writerow([f"{session}/{name}", session, t, img.shape[1], img.shape[0]])
            last_t = t
            n_saved += 1
            if max_frames and n_saved >= max_frames:
                break
    print(f"[{session}] topic={topic_sel}  saved {n_saved} frames -> {out_dir}")
    return n_saved


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bags", nargs="+", required=True, type=Path,
                   help="ROS1 .bag files or ROS2 bag folders (one per lighting condition)")
    p.add_argument("--out", type=Path, default=Path("data/frames"))
    p.add_argument("--topic", default=None, help="image topic; auto-detected if only one exists")
    p.add_argument("--hz", type=float, default=3.0, help="target sampling rate (0 = keep all)")
    p.add_argument("--max-frames", type=int, default=0, help="per-bag cap (0 = no cap)")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.csv"
    new = not manifest.exists()
    with open(manifest, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["path", "session", "timestamp_ns", "width", "height"])
        total = sum(extract_bag(b, args.out, args.topic, args.hz, args.max_frames, args.quality, w)
                    for b in args.bags)
    print(f"Done. {total} frames. Manifest: {manifest}")


if __name__ == "__main__":
    main()
