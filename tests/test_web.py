"""Exercise the headless HTTP workflow, persisted drafts and async solving."""
import copy
import json
from io import BytesIO
from http.client import HTTPConnection
from pathlib import Path
import tempfile
import threading
import time
import unittest
import numpy as np

from PIL import Image

from axis_calibration.dataset import Dataset
from axis_calibration.web_server import AnnotationState, create_server
from axis_calibration.workflow import write_json
from tests.test_calibration import synthetic_scene, synthetic_annotations


class BrowserServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        scene, self.origin, self.rotation = synthetic_scene()
        (self.root / "images").mkdir()
        model = self.root / "output_3dgs"
        model.mkdir()
        (model / "point_cloud.ply").write_text("CPU-only model fingerprint fixture")
        write_json(model / "cameras.json", [camera.as_dict() for camera in scene.cameras])
        for camera in scene.cameras:
            Image.new("RGB", (camera.width, camera.height), (35, 38, 42)).save(str(self.root / "images" / camera.name))
        self.dataset = Dataset(self.root)
        self.annotations = self.root / "annotations.json"
        self.document = {"schema_version": 1, "mode": "directions", "dataset": str(self.root),
                         "model": str(self.dataset.model), "images": str(self.dataset.images), "views": [
            {"image": camera.name, "image_size": [camera.width, camera.height],
             "origin": None, "x": None, "y": None, "z": None} for camera in scene.cameras[:3]]}
        write_json(self.annotations, self.document)
        self.state = AnnotationState(self.annotations, self.dataset, self.root / "results",
                                     width=320, views=2, novel_views=0, rgb_only=True)
        self.server = create_server(self.state, port=0)
        self.thread = threading.Thread(target=lambda: self.server.serve_forever(poll_interval=.01), daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        if self.state.worker:
            self.state.worker.join(timeout=10)
        self.temporary.cleanup()

    def request(self, path, payload=None, headers=None):
        options = dict(headers or {})
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            options.setdefault("Content-Type", "application/json")
        connection = HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=10)
        try:
            connection.request("POST" if payload is not None else "GET", path, body=data, headers=options)
            response = connection.getresponse()
            body = response.read()
            return response.status, response.headers, body
        finally:
            connection.close()

    def json_request(self, path, payload=None, headers=None):
        status, _, body = self.request(path, payload, headers)
        return status, json.loads(body.decode("utf-8"))

    def payload(self):
        _, current = self.json_request("/api/state")
        return {"revision": current["revision"], "mode": current["document"]["mode"],
                "views": current["document"]["views"]}

    def test_ui_assets_and_resized_rgb_are_served_without_a_display(self):
        for path in ("/", "/photos", "/app.js", "/model.js", "/model_math.mjs", "/style.css", "/geometry.mjs"):
            status, headers, body = self.request(path)
            self.assertEqual(status, 200)
            self.assertTrue(body)
        self.assertIn(b"sp-canvas", self.request("/")[2])
        self.assertIn(b"image-canvas", self.request("/photos")[2])
        status, headers, body = self.request("/api/image/0")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "image/png")
        self.assertEqual(Image.open(BytesIO(body)).size, (1280, 720))
        self.assertEqual(self.request("/api/image/99")[0], 404)

    def test_save_incomplete_draft_backup_and_stale_revision_protection(self):
        payload = self.payload()
        payload["views"][0]["origin"] = [100.5, 200.2]
        payload["model"] = "/should/not/replace/server/path.ply"
        status, saved = self.json_request("/api/annotations", payload)
        self.assertEqual(status, 200)
        document = json.loads(self.annotations.read_text(encoding="utf-8"))
        self.assertEqual(document["views"][0]["origin"], [100.5, 200.2])
        self.assertEqual(document["model"], str(self.dataset.model))
        backup = list(self.root.glob("annotations.before_web_*.json"))
        self.assertEqual(len(backup), 1)
        self.assertIsNone(json.loads(backup[0].read_text(encoding="utf-8"))["views"][0]["origin"])
        self.assertEqual(self.json_request("/api/annotations", payload)[0], 409)
        self.assertEqual(saved["revision"], 1)

    def test_invalid_coordinates_and_mutated_image_size_are_rejected(self):
        payload = self.payload()
        payload["views"][0]["origin"] = [float("nan"), 20]
        self.assertEqual(self.json_request("/api/annotations", payload)[0], 400)
        payload = self.payload()
        payload["views"][0]["image_size"] = [640, 360]
        self.assertEqual(self.json_request("/api/annotations", payload)[0], 409)
        self.assertEqual(json.loads(self.annotations.read_text())["views"], self.document["views"])

    def test_external_terminal_edits_are_not_silently_overwritten(self):
        payload = self.payload()
        modified = copy.deepcopy(self.document)
        modified["views"][0]["origin"] = [300, 400]
        write_json(self.annotations, modified)
        self.assertEqual(self.json_request("/api/annotations", payload)[0], 409)
        self.assertEqual(json.loads(self.annotations.read_text())["views"][0]["origin"], [300, 400])

    def test_add_an_acquisition_view_and_reuse_existing_view(self):
        status, added = self.json_request("/api/add-view", {"revision": 0, "image": self.dataset.cameras[4].name})
        self.assertEqual(status, 200)
        self.assertEqual(added["index"], 3)
        self.assertEqual(len(added["document"]["views"]), 4)
        self.assertEqual(self.request("/api/image/3")[0], 200)
        status, reused = self.json_request("/api/add-view", {"revision": added["revision"], "image": self.dataset.cameras[4].name})
        self.assertEqual(status, 200)
        self.assertEqual(reused["index"], 3)
        self.assertEqual(len(reused["document"]["views"]), 4)

    def test_loopback_host_origin_and_result_file_scope(self):
        self.assertEqual(self.request("/api/state", headers={"Host": "outside.example"})[0], 403)
        self.assertEqual(self.json_request("/api/annotations", self.payload(), {"Origin": "https://outside.example"})[0], 403)
        self.assertEqual(self.request("/api/annotations", {}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("/../../README.md")[0], 404)
        self.assertEqual(self.request("/results/unknown/result.json")[0], 404)

    def test_async_solve_verification_download_restart_and_stale_result(self):
        labels = synthetic_annotations(self.dataset, self.origin, self.rotation)
        payload = self.payload()
        for target, source in zip(payload["views"], labels["views"]):
            target.update({key: source[key] for key in ("origin", "x", "y", "z")})
        status, saved = self.json_request("/api/annotations", payload)
        self.assertEqual(status, 200)
        status, job = self.json_request("/api/solve", {"revision": saved["revision"], "render": True})
        self.assertEqual(status, 202)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            _, current = self.json_request("/api/state")
            if current["job"]["status"] != "running":
                break
            time.sleep(.02)
        self.assertEqual(current["job"]["status"], "complete", current["job"])
        self.assertEqual(len(current["result"]["views"]), 2)
        self.assertFalse(current["result"]["stale"])
        result_url = current["result"]["files"]["result.json"]
        self.assertEqual(self.json_request(result_url)[1]["used_images"], [c.name for c in self.dataset.cameras[:3]])
        self.assertEqual(self.request("/results/" + job["run"] + "/%2e%2e/%2e%2e/annotations.json")[0], 404)
        restarted = AnnotationState(self.annotations, self.dataset, self.root / "results")
        self.assertEqual(restarted.public_state()["result"]["run"], job["run"])
        payload = self.payload()
        payload["views"][0]["origin"][0] += 1
        self.json_request("/api/annotations", payload)
        self.assertTrue(self.json_request("/api/state")[1]["result"]["stale"])
        self.dataset.model.write_text("replaced model in another reconstruction")
        replaced = AnnotationState(self.annotations, self.dataset, self.root / "results")
        self.assertIsNone(replaced.public_state()["result"])

    def mock_model_renderer(self, color=(110, 110, 110)):
        class FakeRenderer:
            def render(self, camera, **kwargs):
                attributes = np.empty((3, camera.height, camera.width), dtype=np.float32)
                attributes[0], attributes[1], attributes[2] = 2.4, 7.2, .8
                image = Image.new("RGB", (camera.width, camera.height), color)
                return (image, attributes) if kwargs.get("with_depth") else image
        self.state.viewer.renderer = FakeRenderer()
        self.state.viewer.info = {"name": "fixture", "gaussians": 3}

    def test_spatial_frame_locked_pick_apply_export_and_independence_from_rgb_annotations(self):
        self.mock_model_renderer()
        camera = self.dataset.cameras[0].resized(320)
        status, headers, jpeg = self.request("/api/model/render", {"camera": camera.as_dict()})
        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "image/jpeg")
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        frame_id = headers["X-Frame-Id"]
        moved = camera.as_dict()
        moved["position"] = (camera.center + [2, 1, 0]).tolist()
        self.request("/api/model/render", {"camera": moved})
        revision = 0
        for key, pixel in [("origin", [160, 90]), ("x", [200, 90]), ("y", [160, 130])]:
            status, selected = self.json_request("/api/model/pick", {
                "revision": revision, "frame_id": frame_id, "pixel": pixel, "key": key})
            self.assertEqual(status, 200, selected)
            revision = selected["revision"]
            expected = camera.center + camera.rotation @ (np.linalg.solve(camera.K, [*pixel, 1]) * 3)
            np.testing.assert_allclose(selected["document"]["points_model"][key], expected, atol=1e-6)
        np.testing.assert_allclose(selected["preview"]["R_model_from_axis"], camera.rotation, atol=1e-6)
        self.assertIsNone(selected["preview"]["diagnostics"]["origin"]["rmse_px"])
        self.assertEqual(self.json_request("/api/model/state")[1]["scene"]["gaussians"], 3)
        status, job = self.json_request("/api/model/solve", {"revision": revision, "render": False})
        self.assertEqual(status, 202)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            _, current = self.json_request("/api/state")
            if current["job"]["status"] != "running":
                break
            time.sleep(.02)
        self.assertEqual(current["job"]["status"], "complete", current["job"])
        self.assertEqual(current["result"]["data"]["mode"], "spatial")
        self.assertFalse(current["result"]["stale"])
        self.assertIn("selection_3d.json", current["result"]["files"])
        self.assertEqual(self.json_request(current["result"]["files"]["selection_3d.json"])[1]["mode"], "spatial")
        self.assertIsNone(json.loads(self.annotations.read_text())["views"][0]["origin"])
        selected["document"]["points_model"]["x"][0] += .1
        status, changed = self.json_request("/api/model/selection", {**selected["document"], "revision": revision})
        self.assertEqual(status, 200, changed)
        self.assertTrue(self.json_request("/api/state")[1]["result"]["stale"])

    def test_spatial_black_background_opt_in_and_expired_frame_protection(self):
        self.mock_model_renderer(color=(0, 0, 0))
        camera = self.dataset.cameras[0].resized(320).as_dict()
        _, headers, _ = self.request("/api/model/render", {"camera": camera})
        payload = {"revision": 0, "key": "origin", "frame_id": headers["X-Frame-Id"], "pixel": [160, 90]}
        self.assertEqual(self.json_request("/api/model/pick", payload)[0], 400)
        payload["allow_dark"] = True
        status, selected = self.json_request("/api/model/pick", payload)
        self.assertEqual(status, 200, selected)
        self.assertTrue(selected["document"]["pick_sources"]["origin"]["allow_dark_surface"])
        for _ in range(6):
            self.request("/api/model/render", {"camera": camera})
        payload["revision"] = selected["revision"]
        self.assertEqual(self.json_request("/api/model/pick", payload)[0], 400)

    def test_inspection_render_options_do_not_change_saved_points(self):
        self.mock_model_renderer()
        camera = self.dataset.cameras[0].resized(320).as_dict()
        before = self.json_request("/api/model/state")[1]
        for options in [{"appearance": "unknown"}, {"appearance": "inspect", "opacity": 0},
                        {"opacity": True}, {"opacity": 1.1}, {"opacity": "0.2"}]:
            self.assertEqual(self.request("/api/model/render", {"camera": camera, **options})[0], 400)
        status, headers, _ = self.request("/api/model/render", {
            "camera": camera, "appearance": "inspect", "opacity": .08})
        self.assertEqual(status, 200)
        status, value = self.json_request("/api/model/pick", {
            "revision": before["revision"], "key": "origin", "frame_id": headers["X-Frame-Id"], "pixel": [160, 90]})
        self.assertEqual(status, 400)
        self.assertIn("切回", value["error"])
        after = self.json_request("/api/model/state")[1]
        self.assertEqual(after["revision"], before["revision"])
        self.assertEqual(after["document"], before["document"])


if __name__ == "__main__":
    unittest.main()
