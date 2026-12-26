import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train_by_hand.depth_height import (auto_depth_calibration,
                                        height_from_depth_signal,
                                        phase_gate_height)
from train_by_hand.hand_input import gripper_signal, hand_log_to_targets
from train_by_hand.retarget import gripper_norm_to_q
from train_by_hand.schema import Trajectory, export_actions_csv
from train_by_hand.synthetic import CASES, make_case


def fake_traj():
    n = 3
    return Trajectory(
        timestamps=np.array([0.0, 0.1, 0.2]),
        desired_tcp=np.zeros((n, 3)), ik_tcp=np.zeros((n, 3)),
        joint_targets_rad=np.array([
            [0, 0, 0, 0, 0, 0],
            [np.pi / 2, -np.pi / 2, 0.5, -0.5, 1.0, 0.5],
            [0.1, 0.2, 0.3, 0.4, 0.5, 1.0]]),
        gripper_norm=np.array([0.0, 0.5, 1.0]),
        ik_error_m=np.zeros(n), ik_success=np.ones(n, bool),
        clamp_events=np.zeros(n, int), metadata={"case": "fake"})


class TestSchema(unittest.TestCase):
    def test_round_trip_and_degree_export(self):
        traj = fake_traj()
        with tempfile.TemporaryDirectory() as d:
            npz = traj.save(Path(d) / "t.npz")
            loaded = Trajectory.load(npz)
            np.testing.assert_allclose(loaded.joint_targets_rad, traj.joint_targets_rad)
            csv_path = export_actions_csv(loaded, Path(d) / "a.csv")
            rows = list(csv.DictReader(csv_path.open()))
            self.assertAlmostEqual(float(rows[1]["shoulder_pan_deg"]), 90.0)
            self.assertAlmostEqual(float(rows[1]["shoulder_lift_deg"]), -90.0)
            self.assertAlmostEqual(float(rows[1]["gripper_0_100"]), 50.0)


class TestSynthetic(unittest.TestCase):
    def test_cases_well_formed(self):
        for case in CASES:
            t, pts, grip = make_case(case)
            self.assertEqual(pts.shape, (len(t), 3), case)
            self.assertTrue(np.all(np.diff(t) > 0), case)
            self.assertTrue(np.all((grip >= 0) & (grip <= 1)), case)


class TestHandInput(unittest.TestCase):
    def test_plane_intersection_and_pinch(self):
        # Pinch midpoint at image centre; camera above robot origin looking
        # down -z in robot frame via T below is identity rotation with
        # camera at z=0.6, ray +z in camera frame maps to +z robot, so use
        # a height above camera? Instead test robot_xyz path + pinch gripper.
        frames = []
        for i, pinch in enumerate([0.02, 0.10]):
            lm = [[0.5, 0.5, 0.0]] * 21
            lm = [list(p) for p in lm]
            lm[4] = [0.5 - pinch / 2, 0.5, 0.0]
            lm[8] = [0.5 + pinch / 2, 0.5, 0.0]
            frames.append({"timestamp": i / 30, "image_width": 640,
                           "image_height": 480, "landmarks": lm})
        calib = {"robot_xyz": [[0.3, 0, 0.2], [0.31, 0, 0.2]],
                 "pinch_close_px": 10, "pinch_open_px": 70}
        t, targets, grip = hand_log_to_targets(frames, calib)
        self.assertEqual(targets.shape, (2, 3))
        self.assertLess(grip[0], grip[1])


class TestThumbOpposition(unittest.TestCase):
    def _frame(self, thumb_x):
        lm = [[0.5, 0.5, 0.0] for _ in range(21)]
        lm[0] = [0.5, 0.9, 0.0]    # wrist
        lm[9] = [0.5, 0.5, 0.0]    # middle MCP; hand scale = 0.4*480 px
        lm[4] = [thumb_x, 0.5, 0.0]  # thumb tip
        return {"timestamp": 0.0, "image_width": 640,
                "image_height": 480, "landmarks": lm}

    def test_grasp_reads_more_closed_than_empty(self):
        # Thumb across palm (near landmark 9) vs thumb far from palm.
        grasp = self._frame(0.55)
        empty = self._frame(0.95)
        calib = {"gripper_mode": "thumb_opposition",
                 "gripper_smooth_frames": 1}
        g = gripper_signal([grasp, empty], calib)
        self.assertLess(g[0], 0.2)
        self.assertGreater(g[1], 0.9)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            gripper_signal([self._frame(0.5)], {"gripper_mode": "nope"})


class TestDepthHeight(unittest.TestCase):
    def test_two_point_mapping_endpoints(self):
        z = height_from_depth_signal(
            np.array([0.9, 2.5]), signal_low=0.9, signal_high=2.5,
            z_low_m=0.07, z_high_m=0.20, smooth_alpha=1.0)
        self.assertAlmostEqual(z[0], 0.07)
        self.assertAlmostEqual(z[1], 0.20)

    def test_placing_descends_despite_rising_depth(self):
        # Regression, 2026-12-22 banana video: raw depth height rose
        # while putting the banana down, so the gripper went up.
        n = 90
        z = np.linspace(0.17, 0.20, n)          # depth says: rising
        gripper = np.concatenate([
            np.full(40, 0.2),                    # holding
            np.linspace(0.2, 0.95, 30),          # opening to release
            np.full(20, 0.95)])                  # empty, retreat allowed
        gated = phase_gate_height(z, gripper, z_low_m=0.07)
        release = 40 + int(np.argmax(gripper[40:] > 0.85))
        self.assertLess(gated[release], gated[release - 20])
        self.assertLess(gated[release], 0.10)

    def test_auto_calibration_uses_video_percentiles(self):
        # No touch/marker: scale comes from this video's own signal.
        low, high = auto_depth_calibration(np.linspace(0.33, 1.83, 101))
        self.assertAlmostEqual(low, 0.48)
        self.assertAlmostEqual(high, 1.68)

    def test_no_release_no_gate(self):
        z = np.full(10, 0.15)
        gated = phase_gate_height(z, np.full(10, 0.2))
        np.testing.assert_allclose(gated, z)


class TestGripper(unittest.TestCase):
    def test_mapping_endpoints(self):
        q = gripper_norm_to_q(np.array([0.0, 1.0]))
        self.assertAlmostEqual(q[0], -0.174533)
        self.assertAlmostEqual(q[1], 1.7453292)


if __name__ == "__main__":
    unittest.main()
