#!/usr/bin/env python3
"""Compatibility shim: depth height now lives in train_by_hand.depth_height."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_by_hand.depth_height import *  # noqa: F401,F403
from train_by_hand.depth_height import (  # noqa: F401
    depth_height_m, depth_signal_from_images, ema, height_from_depth_signal,
    phase_gate_height)


def touch_anchor_correct(signal, touch_start_idx, touch_end_idx):
    """Remove depth drift using touch-table anchors.

    Signal at both touches should be equal (hand at table height);
    any difference is drift, removed linearly between the anchors.
    """
    signal = np.asarray(signal, float).copy()
    drift = signal[touch_end_idx] - signal[touch_start_idx]
    n = len(signal)
    ramp = np.clip((np.arange(n) - touch_start_idx) /
                   max(1, touch_end_idx - touch_start_idx), 0, 1)
    return signal - drift * ramp
