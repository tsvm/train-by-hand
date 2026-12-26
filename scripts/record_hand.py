#!/usr/bin/env python3
"""Record raw MediaPipe hand landmarks from a webcam to JSONL.

Requires requirements-camera.txt. This script only captures raw data;
retargeting happens offline so recordings can be reprocessed.
"""
import argparse
import json
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    try:
        import cv2
        import mediapipe as mp
    except ImportError:
        print("Install camera deps: .venv/bin/pip install -r requirements-camera.txt")
        return 2

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}")
        return 2
    hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=1,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    written = 0
    with out.open("w") as f:
        while time.monotonic() - start < args.seconds:
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            if not result.multi_hand_landmarks:
                continue
            lm = result.multi_hand_landmarks[0].landmark
            h, w = frame.shape[:2]
            f.write(json.dumps({
                "timestamp": time.monotonic() - start,
                "image_width": w, "image_height": h,
                "landmarks": [[p.x, p.y, p.z] for p in lm],
            }) + "\n")
            written += 1
    cap.release()
    print(f"Wrote {written} frames to {out}")
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
