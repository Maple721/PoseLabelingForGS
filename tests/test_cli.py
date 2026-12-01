"""Portable initialization, scene isolation, command defaults and launch behavior."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from axis_calibration import cli, config
from axis_calibration.dataset import Dataset, file_fingerprint
from axis_calibration.workflow import write_json
from tests.test_calibration import synthetic_scene


class PortableProjectTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.stack = contextlib.ExitStack()
        self.stack.enter_context(patch.object(config, "PROJECT_ROOT", self.root))
        self.stack.enter_context(patch.object(config, "CONFIG_PATH", self.root/"axis-tool.local.json"))

    def tearDown(self):
        self.stack.close()
        self.temporary.cleanup()

    def scene(self, name, images="images"):
        root = self.root/"data"/name
        (root/images).mkdir(parents=True)
        scene, origin, _ = synthetic_scene()
        cameras = [camera.resized(320) for camera in scene.cameras]
        model = root/"output_3dgs"
        model.mkdir()
        write_json(model/"cameras.json", [camera.as_dict() for camera in cameras])
        text = ("ply\nformat ascii 1.0\ncomment fixture %s\nelement vertex 8\n"
                "property float x\nproperty float y\nproperty float z\nend_header\n") % name
        text += "\n".join("%.8f %.8f %.8f" % tuple(origin+np.array([x, y, z]))
                          for x in [-.2, .2] for y in [-.2, .2] for z in [-.2, .2])+"\n"
        for iteration in (7000, 30000):
            ply = model/("point_cloud/iteration_%d/point_cloud.ply" % iteration)
            ply.parent.mkdir(parents=True)
            ply.write_text(text)
        for camera in cameras:
            Image.new("RGB", (camera.width, camera.height), (80, 100, 120)).save(str(root/images/camera.name))
        return root

    def run_cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            cli.main(list(args))
        return output.getvalue()

    def test_init_records_relative_dataset_and_reuses_latest_model(self):
        root = self.scene("scene_alpha")
        self.run_cli("init", "--dataset", "data/scene_alpha")
        saved = config.load_config()
        self.assertEqual(saved["dataset"], "data/scene_alpha")
        self.assertIsNone(saved["model"])
        self.assertEqual(saved["images"], "images")
        self.assertEqual(saved["python"], os.path.abspath(sys.executable))
        dataset = cli._dataset(SimpleNamespace())
        self.assertEqual(dataset.path, root)
        self.assertEqual(dataset.model.parent.name, "iteration_30000")
        output = self.run_cli("inspect")
        self.assertIn(str(root), output)
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args(["web"]).port, 18080)
        self.assertEqual(cli._annotations_path(parser.parse_args(["web"])),
                         self.root/"outputs/scene_alpha/prepare/annotations.json")

    def test_init_accepts_one_positional_dataset_and_rejects_duplicate_paths(self):
        root = self.scene("scene_alpha")
        self.run_cli("init", "data/scene_alpha")
        self.assertEqual(cli._dataset(SimpleNamespace()).path, root)
        before = config.CONFIG_PATH.read_bytes()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli.main(["init", "data/scene_alpha", "--dataset", "data/another_scene"])
        self.assertEqual(raised.exception.code, 2)
        self.assertEqual(config.CONFIG_PATH.read_bytes(), before)

    def test_first_interactive_web_start_initializes_and_then_uses_the_scene(self):
        self.scene("scene_alpha")
        with patch("sys.stdin", SimpleNamespace(isatty=lambda: True)), \
                patch("builtins.input", return_value="data/scene_alpha") as prompt, \
                patch("axis_calibration.web_server.serve") as serve:
            self.run_cli("web")
        prompt.assert_called_once()
        self.assertEqual(config.load_config()["dataset"], "data/scene_alpha")
        self.assertEqual(serve.call_args[0][0].annotations,
                         self.root/"outputs/scene_alpha/prepare/annotations.json")

    def test_failed_reinitialization_preserves_the_previous_local_configuration(self):
        self.scene("scene_alpha")
        self.run_cli("init", "--dataset", "data/scene_alpha")
        before = config.CONFIG_PATH.read_bytes()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["init", "--dataset", "data/missing_scene"])
        self.assertEqual(config.CONFIG_PATH.read_bytes(), before)

    def test_no_dataset_has_actionable_error_and_noninteractive_init_does_not_prompt(self):
        with self.assertRaisesRegex(ValueError, "init"):
            cli._dataset(SimpleNamespace())
        with patch("sys.stdin", io.StringIO("")):
            with contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as raised:
                cli.main(["init"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--dataset", error.getvalue())
        self.assertFalse(config.CONFIG_PATH.exists())

    def test_explicit_dataset_never_inherits_another_scenes_model_or_rgb_directory(self):
        alpha, beta = self.scene("scene_alpha", "rgb"), self.scene("scene_beta")
        self.run_cli("init", "--dataset", "data/scene_alpha", "--model", "data/scene_alpha/output_3dgs", "--images", "rgb")
        doc = {"dataset": str(alpha), "model": str(Dataset(alpha, images="rgb").model), "images": str(alpha/"rgb")}
        selected = cli._dataset(SimpleNamespace(dataset="data/scene_beta"), doc, self.root/"annotations.json")
        self.assertEqual(selected.path, beta)
        self.assertEqual(selected.images, beta/"images")
        self.assertTrue(str(selected.model).startswith(str(beta)))
        self.assertEqual(config.load_config()["dataset"], "data/scene_alpha")

    def test_relative_paths_in_an_export_are_resolved_from_the_document(self):
        root = self.scene("scene_alpha")
        document = {"dataset": "../data/scene_alpha",
                    "model": "../data/scene_alpha/output_3dgs", "images": "../data/scene_alpha/images"}
        selected = cli._dataset(SimpleNamespace(), document, self.root/"exports/selection.json")
        self.assertEqual(selected.path, root)
        self.assertEqual(selected.images, root/"images")

    def test_web_creates_scene_specific_annotations_without_local_configuration(self):
        self.scene("scene_beta")
        with patch("axis_calibration.web_server.serve") as serve:
            self.run_cli("web", "--dataset", "data/scene_beta")
        state = serve.call_args[0][0]
        self.assertEqual(state.annotations, self.root/"outputs/scene_beta/prepare/annotations.json")
        self.assertEqual(state.output, self.root/"outputs/scene_beta/calibration")
        self.assertTrue(state.annotations.is_file())
        self.assertFalse(config.CONFIG_PATH.exists())

    def test_render_finds_latest_web_batch_and_rejects_path_traversal_in_pointer(self):
        self.scene("scene_alpha")
        self.run_cli("init", "--dataset", "data/scene_alpha")
        output = self.root/"outputs/scene_alpha/calibration"
        standalone, browser = output/"result.json", output/"web_runs/run_001/result.json"
        write_json(standalone, {})
        write_json(browser, {})
        os.utime(str(standalone), (100, 100))
        os.utime(str(browser), (200, 200))
        write_json(output/"latest_web_result.json", {"run": "run_001"})
        args = cli.build_parser().parse_args(["render"])
        self.assertEqual(cli._result_path(args), browser)
        write_json(output/"latest_web_result.json", {"run": "../../other_scene"})
        self.assertEqual(cli._result_path(args), standalone)

    def test_offline_spatial_export_uses_document_without_init_and_keeps_transform_units(self):
        root = self.scene("scene_alpha")
        dataset = Dataset(root)
        selection = {"schema_version": 1, "mode": "spatial", "dataset": str(root),
                     "model": str(dataset.model), "model_fingerprint": file_fingerprint(dataset.model),
                     "images": str(dataset.images), "points_model": {
                         "origin": [.25, -.15, .35], "x": [1.25, -.15, .35], "y": [.25, .85, .35], "z": None},
                     "axis_pair": "xy", "axis_signs": dict.fromkeys("xyz", 1), "axis_length_model": None, "views": []}
        write_json(self.root/"exports/selection.json", selection)
        self.run_cli("solve", "--annotations", "exports/selection.json")
        result_path = self.root/"outputs/scene_alpha/calibration/result.json"
        result = json.loads(result_path.read_text())
        self.assertEqual(result["mode"], "spatial")
        np.testing.assert_allclose(result["R_model_from_axis"], np.eye(3))
        np.testing.assert_allclose(result["origin_model"], selection["points_model"]["origin"])
        self.assertTrue(result_path.with_name("transforms.npz").is_file())
        self.scene("scene_beta")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli.main(["solve", "--annotations", "exports/selection.json", "--dataset", "data/scene_beta"])
        self.assertEqual(raised.exception.code, 2)
        self.assertFalse((self.root/"outputs/scene_beta/calibration/result.json").exists())

    def test_invalid_local_config_is_reported_before_using_any_dataset(self):
        config.CONFIG_PATH.write_text('{"dataset": 42}')
        with self.assertRaisesRegex(ValueError, "dataset"):
            config.load_config()


class LauncherTests(unittest.TestCase):
    def test_local_interpreter_and_project_root_work_from_another_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/"project with spaces"
            root.mkdir()
            source = Path(__file__).resolve().parents[1]
            shutil.copyfile(str(source/"run.sh"), str(root/"run.sh"))
            (root/"axis_tool.py").write_text(
                "import json,os,sys\nprint(json.dumps({'cwd':os.getcwd(),'args':sys.argv[1:]}))\n")
            (root/"axis-tool.local.json").write_text(json.dumps({"python": sys.executable}))
            env = dict(os.environ)
            env.pop("AXIS_TOOL_PYTHON", None)
            command = ["bash", str(root/"run.sh"), "inspect", "--dataset", "data/example_scene"]
            completed = subprocess.run(command, cwd=temporary, env=env, capture_output=True, text=True, check=True)
            result = json.loads(completed.stdout)
            self.assertEqual(result["cwd"], str(root))
            self.assertEqual(result["args"], ["inspect", "--dataset", "data/example_scene"])
            (root/"axis-tool.local.json").write_text(json.dumps({"python": str(root/"missing-python")}))
            env["AXIS_TOOL_PYTHON"] = sys.executable
            override = subprocess.run(command, cwd=temporary, env=env, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(override.stdout)["cwd"], str(root))
            ssh = subprocess.run(["bash", str(root/"run.sh"), "ssh", "--port", "18765"],
                                 cwd=temporary, env=env, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(ssh.stdout)["args"], ["web", "--open-browser", "--port", "18765"])


if __name__ == "__main__":
    unittest.main()
