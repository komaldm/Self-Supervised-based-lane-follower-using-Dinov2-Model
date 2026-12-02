#!/usr/bin/env python3
"""Hand-label a small evaluation set by clicking along the two lane lines.

Only a few dozen frames are needed. They are the ground truth used to score every
method (DINOv2 masks, your AutoRace detector, ...), so label them carefully and
never train on them.

Example:
    python src/label_eval.py --frames dataset/test --out data/gt --per-session 2

For each frame, first click along the YELLOW line, then along the WHITE line.
  left click   add a point along the current line
  m            start a new segment of the same colour (use when the line is broken
               by an obstacle or leaves the image and comes back)
  u            undo the last point
  n            finish this colour; after white, save the frame and go on
  s            skip this frame (label nothing)
  q            quit (progress is kept, rerun to resume)
Frames that already have a label are skipped when you resume.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from dino_cluster import list_sessions, sample_files

YELLOW, WHITE = 1, 2
COLOURS = {YELLOW: (0, 255, 255), WHITE: (255, 0, 255)}  # BGR, for on-screen drawing only


def rasterize(shape, strokes, thickness):
    """strokes: {1: [[(x, y), ...], ...], 2: [...]} in image pixels -> uint8 mask (0, 1, 2)."""
    mask = np.zeros(shape[:2], np.uint8)
    for cls in (YELLOW, WHITE):
        for seg in strokes.get(cls, []):
            if len(seg) >= 2:
                cv2.polylines(mask, [np.array(seg, np.int32).reshape(-1, 1, 2)], False, int(cls), thickness)
    return mask


def label_frame(img, name, zoom):
    h, w = img.shape[:2]
    thickness = max(3, round(w / 70))
    strokes = {YELLOW: [[]], WHITE: [[]]}
    state = {"cls": YELLOW}
    win = "label_eval"

    def redraw():
        view = cv2.resize(img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
        for cls, segs in strokes.items():
            for seg in segs:
                pts = [(int(x * zoom), int(y * zoom)) for x, y in seg]
                for a, b in zip(pts[:-1], pts[1:]):
                    cv2.line(view, a, b, COLOURS[cls], 2, cv2.LINE_AA)
                for pt in pts:
                    cv2.circle(view, pt, 3, COLOURS[cls], -1)
        msg = f"{name} | click along the {'YELLOW' if state['cls'] == YELLOW else 'WHITE'} line | n=next m=new segment u=undo s=skip q=quit"
        cv2.putText(view, msg, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, msg, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, view)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            strokes[state["cls"]][-1].append((x / zoom, y / zoom))
            redraw()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    redraw()
    while True:
        key = cv2.waitKey(30) & 0xFF
        if key == 255:
            continue
        ch = chr(key)
        if ch == "u":
            seg = strokes[state["cls"]][-1]
            if seg:
                seg.pop()
            elif len(strokes[state["cls"]]) > 1:
                strokes[state["cls"]].pop()
            redraw()
        elif ch == "m":
            if strokes[state["cls"]][-1]:
                strokes[state["cls"]].append([])
        elif ch == "n":
            if state["cls"] == YELLOW:
                state["cls"] = WHITE
                redraw()
            else:
                return rasterize(img.shape, strokes, thickness)
        elif ch == "s":
            return "skip"
        elif ch == "q":
            return "quit"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=Path, default=Path("dataset/test"))
    p.add_argument("--out", type=Path, default=Path("data/gt"))
    p.add_argument("--per-session", type=int, default=2, help="frames to label per session")
    p.add_argument("--zoom", type=float, default=0, help="display zoom (0 = pick automatically)")
    args = p.parse_args()

    todo = []
    for sd in list_sessions(args.frames):
        for f in sample_files(sorted(sd.glob("*.png")), args.per_session):
            if not (args.out / sd.name / f.name).exists():
                todo.append((sd.name, f))
    print(f"{len(todo)} frames to label")
    for i, (session, f) in enumerate(todo):
        img = cv2.imread(str(f))
        zoom = args.zoom or max(1.0, 1000 / img.shape[1])
        res = label_frame(img, f"[{i + 1}/{len(todo)}] {session}", zoom)
        if isinstance(res, str):
            if res == "quit":
                break
            continue
        out = args.out / session
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / f.name), res)
    cv2.destroyAllWindows()
    print(f"Labels in {args.out}")


if __name__ == "__main__":
    main()
