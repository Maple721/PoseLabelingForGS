"""Live GS camera rendering and camera-depth picking in original model coordinates."""
from __future__ import annotations

from collections import OrderedDict
from io import BytesIO
import math
import threading
import time
import uuid

import numpy as np

from .dataset import Camera, file_fingerprint, select_views


def reference_bounds(vertices):
    """Robust foreground extent for visual guidance, never a calibrated center."""
    points = np.column_stack([vertices[key] for key in "xyz"])
    valid = np.isfinite(points).all(axis=1)
    names = set(vertices.data.dtype.names)
    if all("f_dc_%d" % i in names for i in range(3)) and "opacity" in names:
        colors = np.column_stack([vertices["f_dc_%d" % i] for i in range(3)]) * .28209479177387814 + .5
        valid &= np.isfinite(colors).all(axis=1) & (colors.max(axis=1) > .025)
        valid &= np.isfinite(vertices["opacity"]) & (vertices["opacity"] > math.log(.1/.9))
    points = points[valid]
    if len(points) < 8:
        return None
    minimum, maximum = np.percentile(points, [2, 98], axis=0)
    return {"minimum": minimum.tolist(), "maximum": maximum.tolist(),
            "center": ((minimum+maximum)/2).tolist(), "gaussians": len(points),
            "method": "foreground_axis_aligned_percentile_2_98", "is_exact_center": False}


def sample_attributes(attributes, pixel):
    """Bilinear sample of unnormalized [sum(w Z), sum(w Z²), sum(w)]."""
    values = np.asarray(attributes)
    if values.ndim != 3 or values.shape[0] != 3:
        raise ValueError("无效的 GS 深度属性图")
    u, v = map(float, pixel)
    height, width = values.shape[1:]
    if not np.isfinite([u, v]).all() or not (0 <= u <= width-1 and 0 <= v <= height-1):
        raise ValueError("选点位于视图之外")
    x, y = int(math.floor(u)), int(math.floor(v))
    x1, y1 = min(x+1, width-1), min(y+1, height-1)
    a, b = u-x, v-y
    sampled = ((1-a)*(1-b)*values[:, y, x] + a*(1-b)*values[:, y, x1]
               + (1-a)*b*values[:, y1, x] + a*b*values[:, y1, x1]).astype(float)
    if not np.isfinite(sampled).all():
        raise ValueError("该位置的 GS 深度无效，请重新选择")
    return sampled


def pick_surface(camera, attributes, pixel, minimum_alpha=.5):
    z_sum, z2_sum, alpha = sample_attributes(attributes, pixel)
    if alpha < minimum_alpha:
        raise ValueError("此处高斯覆盖不足或是背景，请选择更清晰的不透明物体表面")
    z = z_sum / alpha
    if z <= .01 or not np.isfinite(z):
        raise ValueError("该位置没有有效的可见模型深度")
    variance = max(0., z2_sum / alpha - z*z)
    ray = camera.rotation @ np.linalg.solve(camera.K, [pixel[0], pixel[1], 1.])
    point = camera.center + z * ray  # Z is camera depth, NOT unit-ray distance.
    unit = ray / np.linalg.norm(ray)
    source = {
        "method": "gs_alpha_weighted_depth", "pixel": list(map(float, pixel)),
        "camera": camera.as_dict(), "camera_z": float(z), "alpha": float(min(1., alpha)),
        "depth_std_model": float(math.sqrt(variance)),
        "ray_direction_model": unit.tolist(), "ray_distance_model": float(z*np.linalg.norm(ray)),
    }
    if source["depth_std_model"] / z > .025:
        source["warning"] = "此处深度较分散，建议旋转模型检查选点，必要时微调三维坐标。"
    return point.tolist(), source


class ModelViewer:
    def __init__(self, dataset, backend="auto", gpu="auto", fingerprint=None):
        self.dataset, self.backend, self.gpu = dataset, backend, gpu
        self.fingerprint = fingerprint or file_fingerprint(dataset.model)
        self.lock = threading.RLock()
        self.renderer = None
        self.frames = OrderedDict()
        self.info = None

    def scene_info(self):
        with self.lock:
            if self.info is not None:
                return self.info
            from plyfile import PlyData
            vertices = PlyData.read(str(self.dataset.model))["vertex"]
            points = np.column_stack([vertices[key] for key in "xyz"])
            points = points[np.isfinite(points).all(axis=1)]
            if not len(points):
                raise ValueError("模型中没有有效的三维高斯中心")
            center = np.median(points, axis=0).astype(float)
            choices = select_views(self.dataset.cameras, center, 1)
            seed = (choices or self.dataset.cameras)[0]
            distance = float(np.linalg.norm(seed.center-center))
            radius = min(float(np.percentile(np.linalg.norm(points-center, axis=1), 65)), distance*.55)
            self.info = {
                "name": self.dataset.path.name, "gaussians": len(points), "center_model": center.tolist(),
                "radius_model": max(radius, .01), "seed_camera": seed.as_dict(),
                "initial_distance": max(distance, .01),
                "fov_y_degrees": float(np.rad2deg(2*np.arctan(seed.height/(2*seed.K[1, 1])))),
                "model_fingerprint": self.fingerprint,
                "coordinates": "original_model_units", "rendering": "native_3d_gaussian_splatting",
                "reference_bounds_model": reference_bounds(vertices),
            }
            return self.info

    @staticmethod
    def camera(payload):
        value = payload.get("camera")
        if not isinstance(value, dict):
            raise ValueError("缺少三维相机参数")
        for key in ("width", "height"):
            if isinstance(value.get(key), bool) or not isinstance(value.get(key), int) or not 120 <= value[key] <= 1440:
                raise ValueError("交互视图的宽高需在 120–1440 像素之间")
        camera = Camera.from_dict(dict(value, img_name="interactive_model"))
        # Extremely wide or tiny focal lengths are not needed for this orbit UI.
        if not (.05*camera.width < camera.K[0, 0] < 20*camera.width
                and .05*camera.height < camera.K[1, 1] < 20*camera.height):
            raise ValueError("三维相机焦距无效")
        return camera

    def render(self, payload):
        camera = self.camera(payload)
        appearance = payload.get("appearance", "solid")
        if appearance not in ("solid", "inspect"):
            raise ValueError("未知的模型显示方式")
        opacity = payload.get("opacity", .12)
        if (isinstance(opacity, bool) or not isinstance(opacity, (int, float))
                or not math.isfinite(opacity) or not .01 <= opacity <= 1.):
            raise ValueError("检查视图的不透明度需在 0.01–1 之间")
        with self.lock:
            if self.renderer is None:
                from .renderer import GaussianRenderer
                if file_fingerprint(self.dataset.model)["sha256"] != self.fingerprint["sha256"]:
                    raise ValueError("GS 模型文件已改变，请重启服务后重新选点")
                self.renderer = GaussianRenderer(self.dataset.model, backend=self.backend, gpu=self.gpu)
            started = time.monotonic()
            # Orbit updates only need RGB. Compute the matching depth lazily on
            # first click, using this immutable frame's camera, then cache it.
            options = {"inspection_opacity": opacity} if appearance == "inspect" else {}
            image = self.renderer.render(camera, **options)
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=88)
            frame_id = uuid.uuid4().hex
            self.frames[frame_id] = {"camera": camera, "rgb": np.asarray(image),
                                     "appearance": appearance, "opacity": opacity}
            while len(self.frames) > 6:
                self.frames.popitem(last=False)
            return buffer.getvalue(), frame_id, camera.as_dict(), (time.monotonic()-started)*1000

    def pick(self, payload):
        frame_id = payload.get("frame_id")
        pixel = payload.get("pixel")
        if (not isinstance(pixel, list) or len(pixel) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pixel)):
            raise ValueError("缺少有效的选点位置")
        with self.lock:
            frame = self.frames.get(frame_id)
            if frame is None:
                raise ValueError("该三维视图已更新，请等待当前画面稳定后重新点击")
            if frame["appearance"] == "inspect":
                raise ValueError("半透明视图用于检查和微调；请切回“实体选点”后选择新的表面点")
            allow_dark = payload.get("allow_dark", False)
            if not isinstance(allow_dark, bool):
                raise ValueError("深色表面选项必须为布尔值")
            u, v = map(float, pixel)
            if not np.isfinite([u, v]).all():
                raise ValueError("选点坐标无效")
            rgb = frame["rgb"]
            if not (0 <= u <= rgb.shape[1]-1 and 0 <= v <= rgb.shape[0]-1):
                raise ValueError("选点位于视图之外")
            color = rgb[int(round(v)), int(round(u))]
            if not allow_dark and int(color.max()) < 8:
                raise ValueError("此处接近黑色背景，请选物体表面；确需选择深色部件时，可开启“允许近黑表面”。")
            attribute_key = "all_attributes" if allow_dark else "attributes"
            if attribute_key not in frame:
                _, frame[attribute_key] = self.renderer.render(frame["camera"], with_depth=True, foreground_depth=not allow_dark)
            attributes = frame[attribute_key]
            point, source = pick_surface(frame["camera"], attributes, pixel)
            source["frame_id"] = frame_id
            source["rgb"] = color.tolist()
            source["allow_dark_surface"] = allow_dark
            source["depth_filter"] = "all_gaussians" if allow_dark else "nonblack_dc_foreground"
            return point, source
