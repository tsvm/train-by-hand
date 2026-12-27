import sys, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import cli

class VisualizeShow(unittest.TestCase):
    def test_show_without_commands_uses_newest(self):
        args = SimpleNamespace(show=True, commands_npz=None,
                               render_video=None, viewer=False)
        with mock.patch.object(cli, "newest_commands",
                               return_value="outputs/test/episode_000_commands.npz"), \
             mock.patch.object(cli, "run_script", return_value=0) as run:
            self.assertEqual(cli.visualize(args), 0)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[1],
                         ["--commands-npz",
                          "outputs/test/episode_000_commands.npz"])

    def test_show_no_episode_is_plain_message(self):
        args = SimpleNamespace(show=True, commands_npz=None,
                               render_video=None, viewer=False)
        with mock.patch.object(cli, "newest_commands", return_value=None):
            self.assertEqual(cli.visualize(args), 2)

    def test_visualize_makes_readme_gif_for_new_run(self):
        # Plain visualize: rerun report, then GIF inferred from the
        # episode name (videos/episode_000.mp4 + depth.onnx).
        args = SimpleNamespace(show=False, gif=False, no_gif=False,
                               video=None, depth_model=None,
                               gif_output=None, commands_npz=None,
                               render_video=None, viewer=False)
        with mock.patch.object(
                cli, "newest_commands",
                return_value="outputs/test/episode_000_commands.npz"), \
             mock.patch.object(cli, "find_episode_video",
                               return_value="videos/episode_000.mp4"), \
             mock.patch.object(cli.Path, "exists", return_value=True), \
             mock.patch.object(cli, "run_script", return_value=0) as run:
            self.assertEqual(cli.visualize(args), 0)
        self.assertEqual([c.args[0] for c in run.call_args_list],
                         ["rerun_dataset_in_mujoco.py", "make_demo_gif.py"])
        gif_args = run.call_args_list[1].args[1]
        self.assertIn("videos/episode_000.mp4", gif_args)
        self.assertIn("outputs/episode_000_visualization.gif", gif_args)
        self.assertIn("--render-robot", gif_args)

    def test_visualize_no_gif_skips_gif(self):
        args = SimpleNamespace(show=False, gif=False, no_gif=True,
                               video=None, depth_model=None,
                               gif_output=None,
                               commands_npz="outputs/test/e_commands.npz",
                               render_video=None, viewer=False)
        with mock.patch.object(cli, "run_script", return_value=0) as run:
            self.assertEqual(cli.visualize(args), 0)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0],
                         "rerun_dataset_in_mujoco.py")

if __name__ == "__main__":
    unittest.main()
