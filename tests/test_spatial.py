"""Model-space axis construction and unnormalized GS depth picking."""
import copy
import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image

from axis_calibration.dataset import Camera
from axis_calibration.model_viewer import ModelViewer, pick_surface, reference_bounds, sample_attributes
from axis_calibration.solver import validate_result
from axis_calibration.spatial import SpatialSelection, solve_spatial, spatial_signature
from axis_calibration.workflow import save_result


def document(origin, rotation, pair="xy"):
    return {"points_model": {"origin": origin.tolist(), **{
        axis: (origin+rotation[:, i]*(i+1)).tolist() if axis in pair else None
        for i, axis in enumerate("xyz")}},
        "axis_pair": pair, "axis_signs": dict.fromkeys("xyz", 1), "axis_length_model": None}


class SpatialGeometryTests(unittest.TestCase):
    def setUp(self):
        self.origin = np.array([1.2, -.7, 4.3])
        self.rotation = Rotation.from_euler("xyz", [23, -31, 17], degrees=True).as_matrix()

    def test_every_ordered_reference_pair_recovers_the_same_right_handed_frame(self):
        for pair in map("".join, itertools.permutations("xyz", 2)):
            with self.subTest(pair=pair):
                result = solve_spatial(document(self.origin, self.rotation, pair))
                validate_result(result)
                np.testing.assert_allclose(result["origin_model"], self.origin)
                np.testing.assert_allclose(result["R_model_from_axis"], self.rotation, atol=1e-12)
                self.assertIsNone(result["diagnostics"]["origin"]["rmse_px"])

    def test_primary_axis_is_preserved_and_secondary_is_orthogonalized(self):
        doc = document(np.zeros(3), np.eye(3))
        doc["points_model"]["y"] = [.7, 2., 0.]
        result = solve_spatial(doc)
        np.testing.assert_allclose(result["R_model_from_axis"], np.eye(3), atol=1e-12)
        self.assertGreater(result["diagnostics"]["axes"]["secondary_correction_deg"], 10)

    def test_sign_changes_keep_a_right_handed_frame(self):
        doc = document(np.zeros(3), np.eye(3))
        doc["axis_signs"]["x"] = -1
        result = solve_spatial(doc)
        np.testing.assert_allclose(result["R_model_from_axis"], np.diag([-1, 1, -1]))
        validate_result(result)

    def test_inconsistent_optional_check_point_is_reported_and_rejected_on_apply(self):
        doc = document(np.zeros(3), np.eye(3))
        doc["points_model"]["z"] = [0, 0, -2]
        preview = solve_spatial(doc, strict=False)
        self.assertAlmostEqual(preview["diagnostics"]["axes"]["check_axis_error_deg"], 180)
        with self.assertRaisesRegex(ValueError, "校验点"):
            solve_spatial(doc)
        doc["axis_signs"]["z"] = -1
        validate_result(solve_spatial(doc))

    def test_degenerate_and_nonfinite_reference_points_are_rejected(self):
        doc = document(np.zeros(3), np.eye(3))
        doc["points_model"]["y"] = [2, 0, 0]
        with self.assertRaisesRegex(ValueError, "共线"):
            solve_spatial(doc)
        doc["points_model"]["y"] = [0, float("nan"), 1]
        with self.assertRaisesRegex(ValueError, "非有限"):
            solve_spatial(doc)

    def test_origin_and_both_transforms_remain_in_original_model_units(self):
        result = solve_spatial(document(self.origin, self.rotation))
        forward, inverse = np.asarray(result["T_model_from_axis"]), np.asarray(result["T_axis_from_model"])
        np.testing.assert_allclose(forward @ inverse, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(forward @ [0, 0, 0, 1], np.r_[self.origin, 1.])
        point = np.array([.3, -.5, .8])
        np.testing.assert_allclose((forward @ np.r_[point, 1])[:3], self.rotation @ point+self.origin)

    def test_showing_axis_length_does_not_change_orientation(self):
        doc = document(self.origin, self.rotation)
        first = solve_spatial(doc)
        doc["axis_length_model"] = 1.7
        second = solve_spatial(doc)
        np.testing.assert_allclose(first["R_model_from_axis"], second["R_model_from_axis"])
        self.assertEqual(second["axis_length_model"], 1.7)
        self.assertNotEqual(spatial_signature(doc), spatial_signature(document(self.origin, self.rotation)))


class DepthPickingTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera("test", 160, 120, [[100, 0, 79.5], [0, 100, 59.5], [0, 0, 1]],
                             Rotation.from_euler("xyz", [12, 25, -7], degrees=True).as_matrix(), [1., -2., 3.])
        self.attributes = np.empty((3, 120, 160), dtype=np.float32)
        self.attributes[0], self.attributes[1], self.attributes[2] = 3*.8, 9*.8, .8

    def test_off_center_ray_uses_camera_z_instead_of_normalized_ray_distance(self):
        pixel = [112.2, 83.7]
        point, source = pick_surface(self.camera, self.attributes, pixel)
        expected = self.camera.center + self.camera.rotation @ (np.linalg.solve(self.camera.K, [*pixel, 1])*3)
        np.testing.assert_allclose(point, expected, atol=1e-6)
        projected, z = self.camera.project(point)
        np.testing.assert_allclose(projected, pixel, atol=1e-7)
        self.assertAlmostEqual(float(z), 3., places=6)
        self.assertGreater(source["ray_distance_model"], source["camera_z"])

    def test_interpolate_unnormalized_depth_moments_before_dividing_by_alpha(self):
        values = np.array([[[1.8, 1.0]], [[3.6, 10.0]], [[.9, .1]]])
        sampled = sample_attributes(values, [.5, 0])
        self.assertAlmostEqual(sampled[0]/sampled[2], 2.8)
        self.assertAlmostEqual(sampled[2], .5)

    def test_transparent_or_out_of_view_samples_are_rejected(self):
        self.attributes[2] = .1
        with self.assertRaisesRegex(ValueError, "覆盖不足"):
            pick_surface(self.camera, self.attributes, [50, 50])
        with self.assertRaisesRegex(ValueError, "之外"):
            pick_surface(self.camera, self.attributes, [-1, 50])

    def test_frame_identity_prevents_picking_with_a_later_camera(self):
        class FakeRenderer:
            def render(self, camera, **kwargs):
                values = np.empty((3, camera.height, camera.width), dtype=np.float32)
                values[0], values[1], values[2] = 2.4, 7.2, .8
                image = Image.new("RGB", (camera.width, camera.height), (110, 110, 110))
                return (image, values) if kwargs.get("with_depth") else image
        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary)/"point_cloud.ply"
            model.write_text("fixture")
            viewer = ModelViewer(SimpleNamespace(model=model))
            viewer.renderer = FakeRenderer()
            _, first, _, _ = viewer.render({"camera": self.camera.as_dict()})
            moved = copy.deepcopy(self.camera.as_dict())
            moved["position"] = [4., 5., 6.]
            viewer.render({"camera": moved})
            point, source = viewer.pick({"frame_id": first, "pixel": [79.5, 59.5]})
            np.testing.assert_allclose(point, self.camera.center+self.camera.rotation[:, 2]*3, atol=1e-6)
            self.assertEqual(source["camera"]["position"], self.camera.center.tolist())

    def test_inspection_only_changes_rgb_and_cannot_replace_surface_depth_picks(self):
        calls = []

        class FakeRenderer:
            def render(self, camera, **kwargs):
                calls.append(kwargs)
                image = Image.new("RGB", (camera.width, camera.height), (110, 110, 110))
                return (image, attributes) if kwargs.get("with_depth") else image

        attributes = self.attributes
        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary)/"point_cloud.ply"
            model.write_text("fixture")
            viewer = ModelViewer(SimpleNamespace(model=model))
            viewer.renderer = FakeRenderer()
            _, solid, _, _ = viewer.render({"camera": self.camera.as_dict()})
            _, inspection, _, _ = viewer.render({
                "camera": self.camera.as_dict(), "appearance": "inspect", "opacity": .08})
            self.assertEqual(calls[:2], [{}, {"inspection_opacity": .08}])
            with self.assertRaisesRegex(ValueError, "切回"):
                viewer.pick({"frame_id": inspection, "pixel": [79.5, 59.5]})
            point, _ = viewer.pick({"frame_id": solid, "pixel": [79.5, 59.5]})
            np.testing.assert_allclose(point, self.camera.center+self.camera.rotation[:, 2]*3, atol=1e-6)
            self.assertEqual(calls[-1], {"with_depth": True, "foreground_depth": True})

    def test_center_reference_excludes_black_background_and_low_opacity_outliers(self):
        from plyfile import PlyElement
        dtype = [(key, "f4") for key in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity")]
        values = np.zeros(11, dtype=dtype)
        foreground = np.array(list(itertools.product([-1., 1.], [-2., 2.], [3., 5.])))
        values["x"][:8], values["y"][:8], values["z"][:8] = foreground.T
        values["x"][8:] = [1000, -1000, 900]
        values["opacity"] = 10
        for i in range(3):
            values["f_dc_%d" % i] = 1
            values["f_dc_%d" % i][8:10] = -.5/.28209479177387814
        values["opacity"][10] = -20
        bounds = reference_bounds(PlyElement.describe(values, "vertex"))
        np.testing.assert_allclose(bounds["minimum"], [-1, -2, 3])
        np.testing.assert_allclose(bounds["maximum"], [1, 2, 5])
        np.testing.assert_allclose(bounds["center"], [0, 0, 4])
        self.assertEqual(bounds["gaussians"], 8)
        self.assertFalse(bounds["is_exact_center"])


class SpatialPersistenceTests(unittest.TestCase):
    def test_picks_edits_reload_and_model_fingerprint_protection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root/"point_cloud.ply"
            model.write_text("original model")
            dataset = SimpleNamespace(model=model, path=root, notes=[])
            path = root/"axes_3d.json"
            session = SpatialSelection(dataset, path)
            session.set_pick("origin", [1, 2, 3], {"method": "test_pick"}, 0)
            self.assertTrue(path.is_file())
            payload = session.public()["document"]
            payload["points_model"]["x"] = [2, 2, 3]
            payload["points_model"]["y"] = [1, 4, 3]
            payload["revision"] = 1
            saved = session.update(payload)
            self.assertIsNotNone(saved["preview"])
            self.assertEqual(saved["document"]["pick_sources"]["origin"]["method"], "test_pick")
            with self.assertRaisesRegex(ValueError, "另一个页面"):
                session.update(payload)
            restored = SpatialSelection(dataset, path)
            np.testing.assert_allclose(restored.public()["preview"]["R_model_from_axis"], np.eye(3))
            model.write_text("different model")
            with self.assertRaisesRegex(ValueError, "另一个模型"):
                SpatialSelection(dataset, path)


if __name__ == "__main__":
    unittest.main()
