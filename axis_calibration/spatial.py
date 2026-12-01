"""A model-space frame from directly selected 3D points, with no triangulation."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import threading
import uuid

import numpy as np

from .dataset import file_fingerprint
from .workflow import write_json

POINT_KEYS = ("origin", "x", "y", "z")


def vector3(value, label):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value)):
        raise ValueError(label + " 需要三个模型坐标 [x,y,z]")
    point = np.asarray(value, dtype=float)
    if not np.isfinite(point).all():
        raise ValueError(label + " 包含非有限坐标")
    return point


def spatial_signature(document):
    values = {key: document.get(key) for key in ("points_model", "axis_pair", "axis_signs", "axis_length_model")}
    return hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def solve_spatial(document, dataset=None, strict=True):
    points = document.get("points_model", {})
    pair = document.get("axis_pair", "xy")
    if pair not in ("xy", "xz", "yx", "yz", "zx", "zy"):
        raise ValueError("请选择两个不同的主轴和参考轴")
    primary, secondary = pair
    missing = (set("xyz") - set(pair)).pop()
    if any(points.get(key) is None for key in ("origin", primary, secondary)):
        raise ValueError("请先在三维模型中选择原点、%s 方向点和 %s 参考点" % (primary.upper(), secondary.upper()))
    origin = vector3(points["origin"], "原点")
    signs = document.get("axis_signs", {})
    directions, lengths = {}, {}
    for key in "xyz":
        sign = signs.get(key, 1)
        if isinstance(sign, bool) or sign not in (-1, 1):
            raise ValueError("轴的正反向必须是 +1 或 -1")
        if points.get(key) is None:
            continue
        delta = vector3(points[key], key.upper() + " 点") - origin
        length = float(np.linalg.norm(delta))
        if length <= 1e-8:
            raise ValueError(key.upper() + " 参考点与原点过近，请重新选点")
        directions[key], lengths[key] = sign * delta / length, length
    a, b = directions[primary], directions[secondary]
    raw_angle = float(np.rad2deg(np.arccos(np.clip(a @ b, -1, 1))))
    perpendicular = b - a * (a @ b)
    if np.linalg.norm(perpendicular) < .05:
        raise ValueError("两条参考方向接近共线，请选择分离更明显的参考点")
    b = perpendicular / np.linalg.norm(perpendicular)
    vectors = {primary: a, secondary: b}
    cyclic = pair in ("xy", "yz", "zx")
    vectors[missing] = np.cross(a, b) if cyclic else np.cross(b, a)
    rotation = np.column_stack([vectors[key] for key in "xyz"])
    warnings = list(dataset.notes) if dataset else []
    correction = abs(raw_angle - 90.)
    if correction > 3:
        warnings.append("%s 参考方向已相对 %s 主轴正交化，调整 %.2f°；可旋转模型检查。" %
                        (secondary.upper(), primary.upper(), correction))
    check_angle = None
    if missing in directions:
        check_angle = float(np.rad2deg(np.arccos(np.clip(directions[missing] @ vectors[missing], -1, 1))))
        if check_angle > 35 and strict:
            raise ValueError("%s 校验点与推导的 +%s 相差 %.1f°；请检查正反向、重新选点，或清除该可选校验点" %
                             (missing.upper(), missing.upper(), check_angle))
        if check_angle > 5:
            warnings.append("%s 校验方向与推导轴相差 %.2f°，请核对该轴正方向。" % (missing.upper(), check_angle))
    warnings.append("三维拾取基于 GS 可见性加权深度；玻璃、半透明或漂浮高斯区域应从不同视角检查选点位置。")
    length = document.get("axis_length_model")
    if length is None:
        length = float(np.median([lengths[primary], lengths[secondary]]) * .65)
    if isinstance(length, bool) or not isinstance(length, (int, float)) or not np.isfinite(length) or length <= 0:
        raise ValueError("显示轴长必须为正的模型单位长度")
    forward, inverse = np.eye(4), np.eye(4)
    forward[:3, :3], forward[:3, 3] = rotation, origin
    inverse[:3, :3], inverse[:3, 3] = rotation.T, -rotation.T @ origin
    return {
        "schema_version": 1, "mode": "spatial", "handedness": "right",
        "origin_model": origin.tolist(), "axes_model": {key: vectors[key].tolist() for key in "xyz"},
        "R_model_from_axis": rotation.tolist(), "T_model_from_axis": forward.tolist(),
        "T_axis_from_model": inverse.tolist(), "axis_length_model": float(length),
        "endpoint_lengths_model": {}, "reference_distances_model": lengths,
        "length_unit": "original_model_unit", "scale_is_metric": False,
        "used_images": [], "inferred_axes": [missing], "points_model": copy.deepcopy(points),
        "axis_pair": pair, "axis_signs": {key: signs.get(key, 1) for key in "xyz"},
        "convention": {"vectors": "column", "R_columns": ["+X_model", "+Y_model", "+Z_model"],
                       "axis_to_model": "p_model = R_model_from_axis @ p_axis + origin_model",
                       "model_to_axis": "p_axis = R_model_from_axis.T @ (p_model - origin_model)"},
        "diagnostics": {"origin": {"source": "direct_model_coordinates", "rmse_px": None},
                        "origin_observations": [], "axis_observations": [],
                        "axes": {"primary": primary, "secondary": secondary, "inferred": missing,
                                 "reference_angle_deg": raw_angle, "secondary_correction_deg": correction,
                                 "check_axis_error_deg": check_angle},
                        "orthogonality_error": float(np.linalg.norm(rotation.T @ rotation - np.eye(3))),
                        "determinant": float(np.linalg.det(rotation)), "warnings": warnings}}


class SpatialSelection:
    def __init__(self, dataset, path, axis_length=None):
        self.dataset = dataset
        self.path = Path(path).resolve()
        self.lock = threading.RLock()
        self.revision = 0
        self.backup = None
        self.model_fingerprint = file_fingerprint(dataset.model)
        self.document = {
            "schema_version": 1, "mode": "spatial", "dataset": str(dataset.path), "model": str(dataset.model),
            "model_fingerprint": self.model_fingerprint, "points_model": {key: None for key in POINT_KEYS},
            "pick_sources": {}, "axis_pair": "xy", "axis_signs": {key: 1 for key in "xyz"},
            "axis_length_model": axis_length, "views": [],
        }
        self.disk_digest = None
        if self.path.is_file():
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if loaded.get("model_fingerprint", {}).get("sha256") != self.model_fingerprint["sha256"]:
                raise ValueError("三维标注属于另一个模型，请用 --spatial-file 指定新的三维标注文件")
            self.document = self._validated(loaded)
            self.disk_digest = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def _validated(self, payload):
        document = copy.deepcopy(self.document)
        if payload.get("axis_pair", document["axis_pair"]) not in ("xy", "xz", "yx", "yz", "zx", "zy"):
            raise ValueError("主轴与参考轴必须不同")
        document["axis_pair"] = payload.get("axis_pair", document["axis_pair"])
        signs = payload.get("axis_signs", document["axis_signs"])
        if not isinstance(signs, dict) or any(isinstance(signs.get(k), bool) or signs.get(k) not in (-1, 1) for k in "xyz"):
            raise ValueError("轴正反向设置无效")
        document["axis_signs"] = {key: signs[key] for key in "xyz"}
        points = payload.get("points_model", document["points_model"])
        if not isinstance(points, dict) or set(points) != set(POINT_KEYS):
            raise ValueError("需要原点及 X/Y/Z 三维参考点字段，未选择的点可为 null")
        for key, point in points.items():
            if point is not None:
                vector3(point, key)
            if point != document["points_model"].get(key):
                old_source = document["pick_sources"].get(key, {})
                reference = (dict(old_source, point_model=copy.deepcopy(document["points_model"].get(key)))
                             if old_source.get("method") == "gs_alpha_weighted_depth"
                             else old_source.get("reference_pick"))
                document["pick_sources"][key] = {"method": "manual_model_coordinates"}
                if reference:
                    document["pick_sources"][key]["reference_pick"] = copy.deepcopy(reference)
            document["points_model"][key] = copy.deepcopy(point)
            if point is None:
                document["pick_sources"].pop(key, None)
        length = payload.get("axis_length_model", document["axis_length_model"])
        if length is not None and (isinstance(length, bool) or not isinstance(length, (int, float))
                                   or not np.isfinite(length) or length <= 0):
            raise ValueError("轴长必须是正数或 null")
        document["axis_length_model"] = length
        if payload.get("purpose"):
            document["purpose"] = str(payload["purpose"])
        # Only persisted, server-produced pick metadata is restored on startup.
        if self.disk_digest is None and self.path.is_file() and payload.get("mode") == "spatial":
            document["pick_sources"] = copy.deepcopy(payload.get("pick_sources", {}))
        return document

    def public(self):
        with self.lock:
            preview, error = None, None
            try:
                preview = solve_spatial(self.document, self.dataset, strict=False)
            except ValueError as failure:
                error = str(failure)
            return {"document": copy.deepcopy(self.document), "revision": self.revision,
                    "preview": preview, "preview_error": error}

    def _save(self, document, revision):
        if revision != self.revision:
            raise ValueError("三维标注已在另一个页面更新，请刷新后继续")
        current = hashlib.sha256(self.path.read_bytes()).hexdigest() if self.path.is_file() else None
        if current != self.disk_digest:
            raise ValueError("三维标注文件被其他进程修改，请重启服务后继续")
        if self.path.is_file() and self.backup is None:
            self.backup = self.path.with_name(self.path.stem + ".before_edit_" + uuid.uuid4().hex[:8] + ".json")
            shutil.copy2(str(self.path), str(self.backup))
        document["updated_at"] = datetime.now(timezone.utc).isoformat()
        write_json(self.path, document)
        self.disk_digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.document = document
        self.revision += 1
        return self.public()

    def update(self, payload):
        with self.lock:
            return self._save(self._validated(payload), payload.get("revision"))

    def set_pick(self, key, point, source, revision):
        if key not in POINT_KEYS:
            raise ValueError("未知的三维选点类型")
        vector3(point, key)
        with self.lock:
            document = copy.deepcopy(self.document)
            document["points_model"][key] = list(map(float, point))
            document["pick_sources"][key] = copy.deepcopy(source)
            return self._save(document, revision)
