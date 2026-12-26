#!/usr/bin/env python3
"""Estimate hand height from monocular relative depth (Depth Anything V2).

Relative depth has no metres and per-frame scale drift. This module uses
hand-minus-table depth difference, mapped through a two-point calibration:
  signal_low  -> z_low_m   (hand touching table / grasp height)
  signal_high -> z_high_m  (hand lifted to a known height)
Calibrate signal_low/high from frames where hand height is known.
Output is an estimate, labelled as such wherever it is used.

Signal extraction (depth_signal_from_images): median relative depth in a
40 px disc around the thumb-index pinch midpoint, minus the median depth
of the whole frame (table-dominated in a top-down workspace view). On the
2026-12-22 banana video this reproduced the reference hand-minus-table
signal with correlation 0.96 and segment medians within 0.07. It is a
calibrated relative signal, not metric depth: per-frame scale drift is
exactly what the two-point calibration and phase gate below absorb.
"""
import numpy as np


def ema(x, alpha):
    y = np.asarray(x, float).copy()
    for i in range(1, len(y)):
        y[i] = alpha * y[i] + (1 - alpha) * y[i - 1]
    return y


def height_from_depth_signal(signal, signal_low, signal_high,
                             z_low_m=0.07, z_high_m=0.20, smooth_alpha=0.08):
    signal = np.asarray(signal, float)
    frac = np.clip((signal - signal_low) / max(signal_high - signal_low, 1e-9),
                   0, 1)
    z = z_low_m + frac * (z_high_m - z_low_m)
    return ema(z, smooth_alpha)


def phase_gate_height(z, gripper_norm, z_low_m=0.07):
    """Correct depth height with grasp phase.

    Depth alone rises while placing (hand orientation / scale drift), so
    the arm lifts when it should descend. Constraint: while the gripper
    is opening toward release, height must come down to grasp height;
    after release, retreat upward is allowed again.
    """
    z = np.asarray(z, float).copy()
    g = np.asarray(gripper_norm, float)
    # Release: first frame after holding (g<0.4) where g>0.85.
    release = None
    held = False
    for i, gv in enumerate(g):
        if gv < 0.4:
            held = True
        elif held and gv > 0.85:
            release = i
            break
    if release is None:
        return z
    # Descend over the 25 frames before release.
    start = max(0, release - 25)
    for i in range(start, release + 1):
        frac = (i - start) / max(1, release - start)
        ceiling = z[start] * (1 - frac) + z_low_m * frac
        z[i] = min(z[i], ceiling)
    z[release] = z_low_m
    return ema(z, 0.3)


def depth_signal_from_images(images, landmark_frames, model_path,
                             sample_every=3):
    """Hand-minus-table relative-depth signal, one value per frame.

    images: RGB uint8 frames (H, W, 3). landmark_frames: MediaPipe frames
    with normalised landmarks, same length. model_path: local Depth
    Anything V2 ONNX file. Nothing is downloaded here; the caller supplies
    the model explicitly. Inference runs every `sample_every` frames and
    the signal is interpolated between samples (CPU inference is slow).
    """
    import cv2
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise SystemExit(
            "onnxruntime is not installed; depth height mode needs it "
            "(pip install -r requirements-camera.txt)") from e
    if len(images) != len(landmark_frames):
        raise ValueError("images and landmark_frames length mismatch")
    sess = ort.InferenceSession(str(model_path),
                                providers=["CPUExecutionProvider"])
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    h, w = images[0].shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    sample_idx = list(range(0, len(images), max(1, sample_every)))
    if sample_idx[-1] != len(images) - 1:
        sample_idx.append(len(images) - 1)
    signals = []
    for s in range(0, len(sample_idx), 8):
        batch = []
        for idx in sample_idx[s:s + 8]:
            x = cv2.resize(images[idx], (518, 518)).astype(np.float32) / 255
            batch.append(((x - mean) / std).transpose(2, 0, 1))
        depths = sess.run(None, {"pixel_values": np.array(batch)})[0]
        for idx, depth in zip(sample_idx[s:s + 8], depths):
            depth = cv2.resize(depth, (w, h))
            lm = np.asarray(landmark_frames[idx]["landmarks"], float)
            centre = lm[[4, 8], :2].mean(axis=0) * np.array([w, h])
            disc = (xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 <= 40 ** 2
            signals.append(float(np.median(depth[disc])
                                 - np.median(depth)))
    return np.interp(np.arange(len(images)), sample_idx, signals)


def auto_depth_calibration(signal):
    """Per-video two-point scale when no known-height reference exists.

    Low/high are robust percentiles of this video's own hand-minus-table
    signal. This preserves measured height shape and placing timing, but
    the centimetre endpoints remain assumed (see depth_z_low/high_m).
    """
    signal = np.asarray(signal, float)
    low, high = np.percentile(signal, [10, 90])
    if high - low < 1e-6:
        high = low + 1e-6
    return float(low), float(high)


def depth_height_m(images, landmark_frames, gripper_norm, calibration,
                   model_path):
    """Per-frame hand height (m) from depth signal + phase gate.

    Calibration keys: depth_signal_low/high (signal at known heights),
    depth_z_low_m/depth_z_high_m (those heights). If signal low/high are
    absent, they are auto-estimated per video from signal percentiles and
    recorded back into calibration as depth_signal_low/high_auto.
    The phase gate forces descent while the gripper opens toward release,
    because raw depth height rises during placing (observed 2026-12-22
    banana video).
    """
    signal = depth_signal_from_images(images, landmark_frames, model_path)
    z_low = float(calibration.get("depth_z_low_m", 0.07))
    if "depth_signal_low" in calibration and "depth_signal_high" in calibration:
        signal_low = float(calibration["depth_signal_low"])
        signal_high = float(calibration["depth_signal_high"])
        calibration["depth_calibration"] = "supplied"
    else:
        signal_low, signal_high = auto_depth_calibration(signal)
        calibration["depth_signal_low_auto"] = signal_low
        calibration["depth_signal_high_auto"] = signal_high
        calibration["depth_calibration"] = "auto_per_video_percentiles"
    z = height_from_depth_signal(
        signal,
        signal_low=signal_low,
        signal_high=signal_high,
        z_low_m=z_low,
        z_high_m=float(calibration.get("depth_z_high_m", 0.20)))
    return phase_gate_height(z, gripper_norm, z_low_m=z_low), signal
