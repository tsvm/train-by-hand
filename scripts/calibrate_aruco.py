#!/usr/bin/env python3
"""Estimate T_robot_camera from one ArUco marker at a known robot-frame pose.

Place a printed marker flat on the table. Measure its centre in robot
coordinates (metres) and its yaw. Capture one image (or use --image).
Writes calibration JSON consumed by hand_to_commands.py.

Marker frame convention: x right, y up in marker plane, z out of table.
Detected corners are top-left, top-right, bottom-right, bottom-left.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def estimate_T_robot_camera(corners_px, marker_size_m, K, dist,
                            marker_robot_xyz, marker_yaw_deg=0.0):
    import cv2
    s = marker_size_m / 2.0
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)
    ok, rvec, tvec = cv2.solvePnP(obj, np.asarray(corners_px, float), K, dist,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    R_cm, _ = cv2.Rodrigues(rvec)
    T_camera_marker = np.eye(4)
    T_camera_marker[:3, :3] = R_cm
    T_camera_marker[:3, 3] = tvec.ravel()
    yaw = np.deg2rad(marker_yaw_deg)
    T_robot_marker = np.eye(4)
    T_robot_marker[:3, :3] = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1.0]])
    T_robot_marker[:3, 3] = marker_robot_xyz
    return T_robot_marker @ np.linalg.inv(T_camera_marker)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="image file; omit to capture from camera")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--marker-size-m", type=float, required=True)
    ap.add_argument("--marker-id", type=int, default=0)
    ap.add_argument("--marker-robot-xyz", type=float, nargs=3, required=True,
                    metavar=("X", "Y", "Z"))
    ap.add_argument("--marker-yaw-deg", type=float, default=0.0)
    ap.add_argument("--fx", type=float, default=600.0)
    ap.add_argument("--fy", type=float, default=600.0)
    ap.add_argument("--height-m", type=float, default=0.15,
                    help="default pinch height above table for hand conversion")
    ap.add_argument("--output", default="outputs/calibration.json")
    args = ap.parse_args()

    try:
        import cv2
    except ImportError:
        print("Install: .venv/bin/pip install -r requirements-camera.txt")
        return 2

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Cannot read {args.image}")
            return 2
    else:
        cap = cv2.VideoCapture(args.camera)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            print("Camera capture failed")
            return 2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        print("No ArUco marker detected")
        return 1
    ids = ids.ravel().tolist()
    if args.marker_id not in ids:
        print(f"Marker {args.marker_id} not found; detected {ids}")
        return 1
    marker_corners = corners[ids.index(args.marker_id)][0]
    h, w = frame.shape[:2]
    K = np.array([[args.fx, 0, w / 2], [0, args.fy, h / 2], [0, 0, 1.0]])
    dist = np.zeros(5)
    T = estimate_T_robot_camera(marker_corners, args.marker_size_m, K, dist,
                                np.array(args.marker_robot_xyz), args.marker_yaw_deg)
    calibration = {
        "camera_intrinsics": {"fx": args.fx, "fy": args.fy, "cx": w / 2, "cy": h / 2},
        "T_robot_camera": T.tolist(),
        "table_z_m": float(args.marker_robot_xyz[2]),
        "height_m": args.height_m,
        "pinch_close_px": 25.0,
        "pinch_open_px": 90.0,
        "marker": {"id": args.marker_id, "size_m": args.marker_size_m,
                   "robot_xyz": args.marker_robot_xyz, "yaw_deg": args.marker_yaw_deg},
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(calibration, indent=2))
    print(f"Wrote {out}")
    print("T_robot_camera:\n", np.round(T, 4))
    return 0


if __name__ == "__main__":
    sys.exit(main())
