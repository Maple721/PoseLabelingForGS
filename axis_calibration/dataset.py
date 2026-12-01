"""Pinhole cameras in the *saved GS model's* coordinate system.

COLMAP exports world-to-camera poses; Graphdeco cameras.json stores camera-to-world
rotation and camera center. All public projections here use original image pixels
(u right, v down). Resizing follows Pillow's pixel-center convention.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image


@dataclass
class Camera:
    name: str
    width: int
    height: int
    K: np.ndarray
    rotation: np.ndarray  # camera-to-model, columns = camera basis vectors
    center: np.ndarray

    def __post_init__(self):
        self.K = np.asarray(self.K, dtype=float)
        self.rotation = np.asarray(self.rotation, dtype=float)
        self.center = np.asarray(self.center, dtype=float)
        if self.K.shape != (3, 3) or self.rotation.shape != (3, 3) or self.center.shape != (3,):
            raise ValueError("Invalid camera matrix dimensions: " + self.name)
        if not all(np.isfinite(a).all() for a in (self.K, self.rotation, self.center)):
            raise ValueError("Nonfinite camera parameters: " + self.name)
        if (self.width <= 0 or self.height <= 0 or self.K[0, 0] <= 0 or self.K[1, 1] <= 0
                or not np.allclose(self.K[2], [0, 0, 1])
                or abs(self.K[0, 1]) > 1e-10 or abs(self.K[1, 0]) > 1e-10):
            raise ValueError("Invalid pinhole intrinsics: " + self.name)
        if (not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(self.rotation), 1., atol=1e-5)):
            raise ValueError("Camera rotation is not in SO(3): " + self.name)

    @property
    def world_to_camera(self):
        matrix = np.eye(4)
        matrix[:3, :3] = self.rotation.T
        matrix[:3, 3] = -self.rotation.T @ self.center
        return matrix

    def project(self, points):
        points = np.asarray(points, dtype=float)
        local = (points - self.center) @ self.rotation
        homogeneous = local @ self.K.T
        z = local[..., 2]
        # Preserve the sign for optimizer cheirality diagnostics.
        denominator = np.where(np.abs(z) < 1e-12, np.where(z < 0, -1e-12, 1e-12), z)
        return homogeneous[..., :2] / denominator[..., None], z

    def ray(self, pixel):
        direction = self.rotation @ np.linalg.solve(self.K, np.r_[pixel, 1.])
        return direction / np.linalg.norm(direction)

    def resized(self, width):
        width = int(width)
        if width < 16:
            raise ValueError("Image width must be >= 16")
        height = max(1, int(round(width * self.height / self.width)))
        sx, sy = width / self.width, height / self.height
        K = self.K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        K[0, 2] += (sx - 1) / 2
        K[1, 2] += (sy - 1) / 2
        return replace(self, width=width, height=height, K=K)

    def as_dict(self):
        return {"img_name": self.name, "width": self.width, "height": self.height,
                "K": self.K.tolist(), "rotation": self.rotation.tolist(),
                "position": self.center.tolist(), "rotation_convention": "camera_to_model"}

    @classmethod
    def from_dict(cls, entry):
        K = entry.get("K")
        if K is None:
            K = [[entry["fx"], 0., entry.get("cx", entry["width"] / 2)],
                 [0., entry["fy"], entry.get("cy", entry["height"] / 2)], [0., 0., 1.]]
        return cls(str(entry["img_name"]), int(entry["width"]), int(entry["height"]),
                   K, entry["rotation"], entry["position"])


def _unpack(stream, fmt):
    size = struct.calcsize("<" + fmt)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated COLMAP binary file")
    return struct.unpack("<" + fmt, data)


def _intrinsics(model, params):
    if model == "PINHOLE":
        fx, fy, cx, cy = params
    elif model == "SIMPLE_PINHOLE":
        fx, cx, cy = params
        fy = fx
    else:
        raise ValueError("请先对 RGB 去畸变并使用对应的 PINHOLE/SIMPLE_PINHOLE 相机；当前为 " + str(model))
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])


def _quaternion_rotation(q):
    q = np.asarray(q, dtype=float)
    if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-10:
        raise ValueError("Invalid COLMAP quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*y*y-2*z*z, 2*x*y-2*w*z, 2*x*z+2*w*y],
                     [2*x*y+2*w*z, 1-2*x*x-2*z*z, 2*y*z-2*w*x],
                     [2*x*z-2*w*y, 2*y*z+2*w*x, 1-2*x*x-2*y*y]])


def read_colmap(directory):
    directory = Path(directory)
    intrinsics, poses = {}, []
    if (directory / "cameras.bin").is_file() and (directory / "images.bin").is_file():
        with (directory / "cameras.bin").open("rb") as stream:
            for _ in range(_unpack(stream, "Q")[0]):
                camera_id, model_id, width, height = _unpack(stream, "iiQQ")
                if model_id not in (0, 1):
                    raise ValueError("COLMAP camera model %s has distortion; use undistorted RGB/pinhole cameras" % model_id)
                params = _unpack(stream, "d" * (3 if model_id == 0 else 4))
                intrinsics[camera_id] = (width, height, _intrinsics("SIMPLE_PINHOLE" if model_id == 0 else "PINHOLE", params))
        with (directory / "images.bin").open("rb") as stream:
            for _ in range(_unpack(stream, "Q")[0]):
                fields = _unpack(stream, "idddddddi")
                name_bytes = bytearray()
                while True:
                    char = stream.read(1)
                    if char == b"\0":
                        break
                    if not char:
                        raise ValueError("Truncated COLMAP image name")
                    name_bytes.extend(char)
                name = name_bytes.decode("utf-8")
                count = _unpack(stream, "Q")[0]
                # Skip observations: only camera extrinsics are needed.
                end = stream.tell() + count * 24
                stream.seek(0, 2)
                if end > stream.tell():
                    raise ValueError("Truncated COLMAP observations")
                stream.seek(end)
                poses.append((name, fields[8], fields[1:5], fields[5:8]))
    elif (directory / "cameras.txt").is_file() and (directory / "images.txt").is_file():
        for line in (directory / "cameras.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split()
            intrinsics[int(fields[0])] = (int(fields[2]), int(fields[3]),
                                         _intrinsics(fields[1], list(map(float, fields[4:]))))
        # Each image record is followed by a (possibly empty) points2D line.
        with (directory / "images.txt").open(encoding="utf-8") as stream:
            while True:
                line = stream.readline()
                if not line:
                    break
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                fields = line.strip().split(maxsplit=9)
                if len(fields) != 10:
                    raise ValueError("Invalid COLMAP images.txt pose record")
                poses.append((fields[9], int(fields[8]), list(map(float, fields[1:5])), list(map(float, fields[5:8]))))
                stream.readline()
    else:
        return None
    cameras = []
    for name, camera_id, quaternion, translation in poses:
        width, height, K = intrinsics[camera_id]
        world_to_cam = _quaternion_rotation(quaternion)
        cameras.append(Camera(name, width, height, K, world_to_cam.T,
                              -world_to_cam.T @ np.asarray(translation)))
    return sorted(cameras, key=lambda camera: camera.name)


def resolve_dataset(value=None):
    if value:
        path = Path(value).expanduser().resolve()
        if not path.is_dir():
            raise ValueError("数据目录不存在: " + str(path))
        return path
    raise ValueError("缺少数据目录；请运行 ./run.sh init，或使用 --dataset data/example_scene")


def resolve_model(dataset, value=None):
    directory = Path(value).expanduser().resolve() if value else Path(dataset) / "output_3dgs"
    if directory.is_file():
        if directory.suffix.lower() != ".ply":
            raise ValueError("--model 必须是 GS PLY 或包含 point_cloud 的目录")
        return directory
    choices = []
    for path in directory.glob("point_cloud/iteration_*/point_cloud.ply"):
        try:
            iteration = int(path.parent.name.split("_")[-1])
        except ValueError:
            continue
        choices.append((iteration, path))
    if choices:
        return max(choices)[1].resolve()
    if (directory / "point_cloud.ply").is_file():
        return (directory / "point_cloud.ply").resolve()
    raise ValueError("没有找到保存的 GS point_cloud.ply: " + str(directory))


def model_directory(model):
    model = Path(model)
    return model.parents[2] if model.parent.name.startswith("iteration_") else model.parent


def camera_fingerprint(cameras):
    payload = json.dumps([c.as_dict() for c in sorted(cameras, key=lambda c: c.name)],
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_fingerprint(path):
    path = Path(path).resolve()
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": stat.st_size, "sha256": digest.hexdigest()}


class Dataset:
    def __init__(self, path=None, model=None, images="images"):
        self.path = resolve_dataset(path)
        self.model = resolve_model(self.path, model)
        self.images = Path(images).expanduser()
        if not self.images.is_absolute():
            self.images = self.path / self.images
        self.images = self.images.resolve()
        self.notes = []
        cameras = None
        for sparse in (self.path / "sparse/0", self.path / "sparse"):
            cameras = read_colmap(sparse)
            if cameras is not None:
                self.camera_source = str(sparse)
                break
        exported_path = model_directory(self.model) / "cameras.json"
        exported = None
        if exported_path.is_file():
            entries = json.loads(exported_path.read_text(encoding="utf-8"))
            exported = [Camera.from_dict(e) for e in entries]
            if len({c.name for c in exported}) != len(exported):
                raise ValueError("cameras.json 中存在重复图像名称")
        if cameras is None:
            if not exported:
                raise ValueError("需要 COLMAP sparse/0/{cameras,images}.{bin,txt} 或模型 cameras.json")
            cameras = exported
            self.camera_source = str(exported_path)
            self.notes.append("使用 cameras.json 内参；未提供 cx/cy 时按图像中心推定。")
        elif exported:
            # Refuse to silently mix a transformed model and original COLMAP cameras.
            by_name = {c.name: c for c in cameras}
            common = [(by_name[e.name], e) for e in exported if e.name in by_name]
            if not common:
                raise ValueError("GS cameras.json 和 COLMAP 没有同名图像，无法确认模型坐标系")
            extent = max(float(np.linalg.norm(np.ptp([c.center for c in cameras], axis=0))), 1e-9)
            for original, saved in common:
                if (np.linalg.norm(original.center - saved.center) > 1e-5 * extent
                        or not np.allclose(original.rotation, saved.rotation, atol=1e-5, rtol=0)):
                    raise ValueError("GS 与 COLMAP 位姿不一致，不能混用不同坐标系: " + original.name)
            self.notes.append("已核对 COLMAP 与 GS cameras.json 的同名位姿一致；使用 COLMAP 精确主点。")
        if not cameras or len({c.name for c in cameras}) != len(cameras):
            raise ValueError("没有相机或相机图像名称重复")
        for camera in cameras:
            path = self.image_path(camera.name)
            if not path.is_file():
                raise ValueError("缺少对应 RGB: " + str(path))
            with Image.open(path) as image:
                if image.size != (camera.width, camera.height):
                    raise ValueError("RGB 大小与相机不一致: %s，图像 %s / 相机 %s。请使用重建时的图像。" %
                                     (camera.name, image.size, (camera.width, camera.height)))
        self.cameras = sorted(cameras, key=lambda camera: camera.name)
        self.by_name = {camera.name: camera for camera in self.cameras}

    def image_path(self, name):
        path = (self.images / name).resolve()
        if self.images not in path.parents:
            raise ValueError("图像名称必须位于 images 目录内: " + name)
        return path

    def center(self):
        # Robust GS center, used only for view suggestions / illustrative scale.
        from plyfile import PlyData
        vertices = PlyData.read(str(self.model))["vertex"]
        points = np.column_stack([vertices[axis] for axis in "xyz"])
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            raise ValueError("GS 中没有有效的三维中心")
        return np.median(points, axis=0)


def select_views(cameras, target, count, exclude=()):
    """Spread acquisition views around target; reject views facing away from it."""
    if count < 1:
        return []
    eligible, scores = [], []
    for camera in cameras:
        if camera.name in exclude:
            continue
        pixel, z = camera.project(target)
        if z <= 1e-8 or not (0 <= pixel[0] < camera.width and 0 <= pixel[1] < camera.height):
            continue
        eligible.append(camera)
        scores.append(np.linalg.norm((pixel - [camera.width / 2, camera.height / 2]) /
                                     [camera.width, camera.height]))
    if not eligible:
        return []
    positions = np.array([camera.center for camera in eligible])
    directions = positions - target
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    extent = max(float(np.linalg.norm(np.ptp(positions, axis=0))), 1e-9)
    spatial = np.linalg.norm(positions[:, None] - positions[None, :], axis=2) / extent
    angular = np.arccos(np.clip(directions @ directions.T, -1, 1)) / np.pi
    distance = angular + .2 * spatial
    chosen = [int(np.argmin(scores))]
    while len(chosen) < min(count, len(eligible)):
        separations = distance[:, chosen].min(axis=1)
        separations[chosen] = -1
        chosen.append(int(np.argmax(separations)))
    return [eligible[i] for i in chosen]
