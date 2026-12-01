"""Independent synthetic cameras/frames exercise the geometry and data contract."""
import copy
import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from axis_calibration.dataset import Camera, Dataset, read_colmap, select_views
from axis_calibration.renderer import native_projection
from axis_calibration.solver import solve, validate_result
from axis_calibration.workflow import annotate, overlay_axes, prepare, save_result, verify, write_json


def look_at(center, target):
    center, target = np.asarray(center, dtype=float), np.asarray(target, dtype=float)
    forward = target - center
    forward /= np.linalg.norm(forward)
    right = np.cross([0., 1., 0.], forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.column_stack([right, down, forward])


def synthetic_scene():
    origin = np.array([.25, -.15, .35])
    rotation = Rotation.from_euler("xyz", [15, 25, -12], degrees=True).as_matrix()
    positions = [[3, 2, -5], [-3, 1, -4], [2, -2, -4], [-2, -1, -5], [0, 3, -5], [0, -3, -4]]
    K = np.array([[850., 0., 633.], [0., 820., 353.], [0., 0., 1.]])
    cameras = [Camera("%02d.jpg" % i, 1280, 720, K, look_at(p, origin), p) for i, p in enumerate(positions)]
    dataset = SimpleNamespace(cameras=cameras, by_name={c.name: c for c in cameras}, notes=[])
    return dataset, origin, rotation


def synthetic_annotations(dataset, origin, rotation, mode="directions", noise=0., edges=False):
    rng = np.random.RandomState(7)
    document = {"schema_version": 1, "mode": mode, "views": []}
    for i, camera in enumerate(dataset.cameras):
        view = {"image": camera.name, "origin": (camera.project(origin)[0] + rng.normal(0, noise, 2)).tolist()}
        for j, axis in enumerate("xyz"):
            length = [.7, .8, .9][j] if mode == "endpoints" else .65 + i * .09 + j * .1
            if edges:
                start_model = origin + np.array([.22, -.17, .13])
                start = camera.project(start_model)[0] + rng.normal(0, noise, 2)
                end = camera.project(start_model + rotation[:, j] * length)[0] + rng.normal(0, noise, 2)
                view[axis] = {"start": start.tolist(), "end": end.tolist()}
            else:
                end = camera.project(origin + rotation[:, j] * length)[0] + rng.normal(0, noise, 2)
                view[axis] = end.tolist()
        document["views"].append(view)
    return document


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.dataset, self.origin, self.rotation = synthetic_scene()

    def assert_frame(self, result, position_atol=1e-7, angle_atol=1e-5):
        np.testing.assert_allclose(result["origin_model"], self.origin, atol=position_atol)
        fitted = np.asarray(result["R_model_from_axis"])
        angle = np.rad2deg(Rotation.from_matrix(fitted.T @ self.rotation).magnitude())
        self.assertLess(angle, angle_atol)
        validate_result(result)

    def test_directions_allow_different_endpoints_in_each_view(self):
        document = synthetic_annotations(self.dataset, self.origin, self.rotation)
        self.assert_frame(solve(document, self.dataset))

    def test_parallel_edges_need_not_go_through_origin(self):
        document = synthetic_annotations(self.dataset, self.origin, self.rotation, edges=True)
        self.assert_frame(solve(document, self.dataset))

    def test_common_endpoints_joint_orthogonal_refinement(self):
        document = synthetic_annotations(self.dataset, self.origin, self.rotation, mode="endpoints")
        result = solve(document, self.dataset)
        self.assert_frame(result)
        np.testing.assert_allclose([result["endpoint_lengths_model"][a] for a in "xyz"], [.7, .8, .9], atol=1e-7)

    def test_noisy_observations(self):
        for mode in ("directions", "endpoints"):
            with self.subTest(mode=mode):
                document = synthetic_annotations(self.dataset, self.origin, self.rotation, mode=mode, noise=.4)
                result = solve(document, self.dataset)
                self.assert_frame(result, position_atol=.006, angle_atol=.6)

    def test_any_two_axes_infer_the_third_with_correct_sign(self):
        for missing in "xyz":
            with self.subTest(missing=missing):
                document = synthetic_annotations(self.dataset, self.origin, self.rotation)
                for view in document["views"]:
                    view[missing] = None
                result = solve(document, self.dataset)
                self.assert_frame(result)
                self.assertEqual(result["inferred_axes"], [missing])

    def test_endpoint_mode_infers_an_unmarked_axis(self):
        document = synthetic_annotations(self.dataset, self.origin, self.rotation, mode="endpoints")
        for view in document["views"]:
            view["z"] = None
        self.assert_frame(solve(document, self.dataset))

    def test_resized_pixel_coordinates_are_converted_back(self):
        document = synthetic_annotations(self.dataset, self.origin, self.rotation, edges=True)
        for view in document["views"]:
            view["image_size"] = [800, 450]
            view["origin"] = ((np.array(view["origin"]) + .5) * .625 - .5).tolist()
            for axis in "xyz":
                for key in ("start", "end"):
                    view[axis][key] = ((np.array(view[axis][key]) + .5) * .625 - .5).tolist()
        self.assert_frame(solve(document, self.dataset))

    def test_origin_outlier_has_limited_influence(self):
        document = synthetic_annotations(self.dataset, self.origin, self.rotation, edges=True)
        document["views"][0]["origin"] = (np.array(document["views"][0]["origin"]) + [30, -25]).tolist()
        result = solve(document, self.dataset)
        self.assert_frame(result, position_atol=.02)
        self.assertGreater(result["diagnostics"]["origin"]["max_error_px"], 25)

    def test_left_handed_labels_are_rejected(self):
        document = synthetic_annotations(self.dataset, self.origin, self.rotation)
        for view, camera in zip(document["views"], self.dataset.cameras):
            view["z"] = camera.project(self.origin - self.rotation[:, 2] * .8)[0].tolist()
        with self.assertRaisesRegex(ValueError, "左手"):
            solve(document, self.dataset)

    def test_one_reversed_positive_direction_is_rejected(self):
        document = synthetic_annotations(self.dataset, self.origin, self.rotation)
        first = document["views"][0]
        first["x"] = self.dataset.cameras[0].project(self.origin - self.rotation[:, 0] * .8)[0].tolist()
        with self.assertRaises(ValueError):
            solve(document, self.dataset)

    def test_coincident_camera_centers_are_rejected(self):
        camera = self.dataset.cameras[0]
        other = Camera("duplicate.jpg", camera.width, camera.height, camera.K, camera.rotation, camera.center)
        dataset = SimpleNamespace(cameras=[camera, other], by_name={c.name: c for c in (camera, other)}, notes=[])
        document = synthetic_annotations(dataset, self.origin, self.rotation)
        with self.assertRaisesRegex(ValueError, "基线"):
            solve(document, dataset)

    def test_parallel_direction_planes_cannot_determine_an_axis(self):
        origin, rotation = np.zeros(3), np.eye(3)
        K = np.array([[800., 0, 640.], [0, 800., 360.], [0, 0, 1.]])
        cameras = [Camera("%d.jpg" % i, 1280, 720, K, np.eye(3), [i * .6, 0, -4]) for i in range(3)]
        dataset = SimpleNamespace(cameras=cameras, by_name={c.name: c for c in cameras}, notes=[])
        document = synthetic_annotations(dataset, origin, rotation)
        for view in document["views"]:
            view["z"] = None
        with self.assertRaisesRegex(ValueError, "方向平面"):
            solve(document, dataset)

    def test_too_few_origins_and_bad_numbers_are_rejected(self):
        document = synthetic_annotations(self.dataset, self.origin, self.rotation)
        document["views"] = document["views"][:1]
        with self.assertRaisesRegex(ValueError, "origin"):
            solve(document, self.dataset)
        document = synthetic_annotations(self.dataset, self.origin, self.rotation)
        document["views"][0]["origin"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "非有限"):
            solve(document, self.dataset)

    def test_forward_inverse_transform_maps_frame_points(self):
        result = solve(synthetic_annotations(self.dataset, self.origin, self.rotation), self.dataset)
        forward, inverse = np.array(result["T_model_from_axis"]), np.array(result["T_axis_from_model"])
        local = np.array([[0, 0, 0, 1], [1, 0, 0, 1], [0, 2, 0, 1], [0, 0, -3, 1.]])
        world = local @ forward.T
        np.testing.assert_allclose(world[0, :3], self.origin, atol=1e-8)
        np.testing.assert_allclose(world[1, :3] - self.origin, self.rotation[:, 0], atol=1e-8)
        np.testing.assert_allclose(world @ inverse.T, local, atol=1e-8)
        changed = copy.deepcopy(result)
        changed["axes_model"]["x"][0] += 1
        with self.assertRaises(ValueError):
            validate_result(changed)

    def test_native_cuda_pixel_mapping_matches_analytic_projection(self):
        camera = self.dataset.cameras[2].resized(777)
        points = self.origin + np.array([[.1, .2, .3], [-.2, 0, -.1], [.4, -.3, .2]])
        local = np.c_[points, np.ones(len(points))] @ camera.world_to_camera.T
        clip = local @ native_projection(camera).T
        ndc = clip[:, :2] / clip[:, 3:4]
        pixel = ((ndc + 1) * [camera.width, camera.height] - 1) / 2
        np.testing.assert_allclose(pixel, camera.project(points)[0], atol=2e-5, rtol=0)

    def test_overlay_metadata_uses_the_same_frame_as_the_export(self):
        result = solve(synthetic_annotations(self.dataset, self.origin, self.rotation), self.dataset)
        camera = self.dataset.cameras[0].resized(640)
        image, projection = overlay_axes(Image.new("RGB", (camera.width, camera.height)), camera, result)
        self.assertEqual(image.size, (640, 360))
        for index, axis in enumerate("xyz"):
            endpoint = self.origin + self.rotation[:, index] * result["axis_length_model"]
            np.testing.assert_allclose(projection["axes"][axis]["endpoint_model"], endpoint, atol=1e-8)
            np.testing.assert_allclose(projection["axes"][axis]["endpoint_pixel"], camera.project(endpoint)[0], atol=1e-7)

    def test_heldout_view_selection_excludes_annotation_views(self):
        excluded = [self.dataset.cameras[0].name, self.dataset.cameras[1].name]
        chosen = select_views(self.dataset.cameras, self.origin, 3, exclude=excluded)
        self.assertEqual(len(chosen), 3)
        self.assertFalse(set(excluded) & {c.name for c in chosen})


class IOTests(unittest.TestCase):
    def test_colmap_binary_and_text_pose_conventions_match(self):
        quaternion = Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_quat()
        q = quaternion[[3, 0, 1, 2]]
        translation = [.4, -.8, 2.]
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / "binary"
            text = Path(temporary) / "text"
            binary.mkdir()
            text.mkdir()
            (binary / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 7, 1, 1280, 720, 850, 820, 633, 353))
            (binary / "images.bin").write_bytes(
                struct.pack("<Qidddddddi", 1, 3, *q, *translation, 7) + "测试.jpg".encode("utf-8") + b"\0" + struct.pack("<Q", 0))
            (text / "cameras.txt").write_text("7 PINHOLE 1280 720 850 820 633 353\n", encoding="utf-8")
            (text / "images.txt").write_text(
                "3 " + " ".join(map(str, list(q) + translation)) + " 7 测试.jpg\n\n", encoding="utf-8")
            a, b = read_colmap(binary)[0], read_colmap(text)[0]
            self.assertEqual(a.name, "测试.jpg")
            np.testing.assert_allclose(a.world_to_camera, b.world_to_camera, atol=1e-12)
            np.testing.assert_allclose(a.world_to_camera[:3, :3], Rotation.from_quat(quaternion).as_matrix(), atol=1e-12)
            np.testing.assert_allclose(a.world_to_camera[:3, 3], translation, atol=1e-12)

    def test_distorted_camera_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "cameras.txt").write_text("1 OPENCV 100 100 80 80 50 50 .1 0 0 0\n")
            (root / "images.txt").write_text("")
            with self.assertRaisesRegex(ValueError, "去畸变"):
                read_colmap(root)

    def test_terminal_input_is_saved_before_quit(self):
        document = {"mode": "directions", "views": [{"image": "image.jpg", "origin": None, "x": None, "y": None, "z": None}]}
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            path = Path(temporary) / "annotations.json"
            write_json(path, document)
            answers = iter(["10,20", "30,40;50,60", "q"])
            completed = annotate(path, input_fn=lambda _: next(answers))
            self.assertFalse(completed)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["views"][0]["origin"], [10., 20.])
            self.assertEqual(saved["views"][0]["x"], {"start": [30., 40.], "end": [50., 60.]})

    def test_export_and_cpu_verification_and_fingerprint_guard(self):
        dataset, origin, rotation = synthetic_scene()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "images"
            model = root / "output_3dgs"
            images.mkdir()
            model.mkdir()
            # Model bytes need not be rendered in this CPU-only integration test.
            (model / "point_cloud.ply").write_text("synthetic fingerprint fixture")
            write_json(model / "cameras.json", [c.as_dict() for c in dataset.cameras])
            for camera in dataset.cameras:
                Image.new("RGB", (camera.width, camera.height), (30, 30, 30)).save(str(images / camera.name))
            actual = Dataset(root)
            document = synthetic_annotations(actual, origin, rotation, edges=True)
            document["views"] = document["views"][:3]
            result = solve(document, actual)
            path = save_result(result, document, actual, root / "calibration", width=320)
            self.assertTrue(path.is_file())
            self.assertTrue((path.parent / "axes.ply").is_file())
            with contextlib.redirect_stdout(io.StringIO()):
                sheet = verify(result, actual, root / "verification", count=2, rgb_only=True, width=320)
            self.assertTrue(sheet.is_file())
            manifest = json.loads((sheet.parent / "manifest.json").read_text())
            self.assertEqual(manifest["backend"], "original_rgb_only")
            self.assertEqual(len(manifest["views"]), 2)
            self.assertFalse(set(result["used_images"]) & {v["source_image"] for v in manifest["views"]})
            (model / "point_cloud.ply").write_text("changed model")
            with self.assertRaisesRegex(ValueError, "模型不一致"):
                verify(result, actual, root / "bad", count=2, rgb_only=True)

    def test_gs_colmap_frame_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "images").mkdir()
            model = root / "output_3dgs"
            model.mkdir()
            (model / "point_cloud.ply").touch()
            sparse = root / "sparse/0"
            sparse.mkdir(parents=True)
            (sparse / "cameras.txt").write_text("1 PINHOLE 100 100 80 80 50 50\n")
            (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 im.jpg\n\n")
            saved = Camera("im.jpg", 100, 100, np.array([[80, 0, 50], [0, 80, 50], [0, 0, 1]]), np.eye(3), [1, 0, 0])
            write_json(model / "cameras.json", [saved.as_dict()])
            with self.assertRaisesRegex(ValueError, "位姿不一致"):
                Dataset(root)


if __name__ == "__main__":
    unittest.main()
