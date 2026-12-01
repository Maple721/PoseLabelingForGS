"""Multi-view triangulation and robust, right-handed SO(3) frame fitting."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .dataset import Camera

AXES = "xyz"


@dataclass
class PointObservation:
    camera: Camera
    pixel: np.ndarray


@dataclass
class DirectionObservation:
    camera: Camera
    start: np.ndarray
    end: np.ndarray

    @property
    def length(self):
        return float(np.linalg.norm(self.end - self.start))

    @property
    def unit(self):
        return (self.end - self.start) / self.length

    @property
    def plane_normal(self):
        line = np.cross(np.r_[self.start, 1.], np.r_[self.end, 1.])
        normal = self.camera.rotation @ (self.camera.K.T @ line)
        return normal / np.linalg.norm(normal)

    def projected_direction(self, model_direction):
        # Derivative of perspective projection at the marked segment's start.
        # Works for an arrow at O and for an arbitrary parallel physical edge.
        homogeneous = self.camera.K @ self.camera.rotation.T @ model_direction
        direction = homogeneous[:2] - self.start * homogeneous[2]
        return direction / max(float(np.linalg.norm(direction)), 1e-12)


def read_document(path, allow_spatial=False):
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("标注 JSON 格式错误: " + str(error)) from error
    if not isinstance(document, dict):
        raise ValueError("标注文件顶层必须是 JSON 对象")
    if document.get("schema_version", 1) != 1:
        raise ValueError("不支持的标注 schema_version")
    modes = ("directions", "endpoints", "spatial") if allow_spatial else ("directions", "endpoints")
    if document.get("mode", "directions") not in modes:
        raise ValueError("mode 必须是 " + " 或 ".join(modes))
    if not isinstance(document.get("views"), list):
        raise ValueError("标注文件需要 views 数组")
    return document


def _pixel(value, camera, image_size, label):
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)):
        raise ValueError(label + " 必须是 [u, v] 数字数组")
    point = np.asarray(value, dtype=float)
    if not np.isfinite(point).all():
        raise ValueError(label + " 包含非有限坐标")
    return (point + .5) * np.array([camera.width, camera.height]) / image_size - .5


def parse_observations(document, dataset):
    mode = document.get("mode", "directions")
    origins, axes, seen, used = [], {axis: [] for axis in AXES}, set(), []
    for view in document["views"]:
        if not isinstance(view, dict) or view.get("image") not in dataset.by_name:
            raise ValueError("标注中存在未知图像: " + str(view.get("image") if isinstance(view, dict) else view))
        name = view["image"]
        if name in seen:
            raise ValueError("同一图像不能重复填写；请合并标注: " + name)
        seen.add(name)
        camera = dataset.by_name[name]
        image_size = np.asarray(view.get("image_size", [camera.width, camera.height]), dtype=float)
        if image_size.shape != (2,) or not np.isfinite(image_size).all() or np.any(image_size <= 0):
            raise ValueError(name + ": image_size 必须是 [width, height] 正数")
        origin = None
        if view.get("origin") is not None:
            origin = _pixel(view["origin"], camera, image_size, name + ": origin")
            if np.any(origin < -.5) or np.any(origin > np.array([camera.width, camera.height]) - .5):
                raise ValueError(name + ": 原点超出图像；检查坐标及 image_size（未支持裁剪图坐标）")
            origins.append(PointObservation(camera, origin))
        has_data = origin is not None
        for axis in AXES:
            value = view.get(axis)
            if value is None:
                continue
            has_data = True
            label = name + ": +" + axis.upper()
            if mode == "endpoints":
                if isinstance(value, dict):
                    raise ValueError(label + ": endpoints 模式只能填写同一物理端点 [u,v]")
                axes[axis].append(PointObservation(camera, _pixel(value, camera, image_size, label)))
            else:
                if isinstance(value, dict):
                    start = _pixel(value.get("start"), camera, image_size, label + ".start")
                    end = _pixel(value.get("end"), camera, image_size, label + ".end")
                else:
                    if origin is None:
                        raise ValueError(label + ": 点形式需要本图的 origin；也可用 {start:[u,v],end:[u,v]} 标平行边")
                    start, end = origin, _pixel(value, camera, image_size, label)
                observation = DirectionObservation(camera, start, end)
                if observation.length < 5:
                    raise ValueError(label + ": 方向线段在原图中少于 5 像素，请标长一些")
                axes[axis].append(observation)
        if has_data:
            used.append(name)
    if len(origins) < 2:
        raise ValueError("至少在两张有位移的图中标记同一个 origin；只有轴方向无法确定原点位置")
    return mode, origins, axes, used


def _ray_intersection(observations):
    rays = np.array([o.camera.ray(o.pixel) for o in observations])
    matrices = np.eye(3)[None] - rays[:, :, None] * rays[:, None, :]
    lhs = matrices.sum(axis=0)
    rhs = np.einsum("nij,nj->i", matrices, np.array([o.camera.center for o in observations]))
    return np.linalg.lstsq(lhs, rhs, rcond=None)[0]


def triangulate(observations, label):
    if len(observations) < 2:
        raise ValueError(label + " 至少需要两张图的对应点")
    rays = np.array([o.camera.ray(o.pixel) for o in observations])
    cosines = np.clip(np.abs(rays @ rays.T), 0, 1)
    max_parallax = float(np.rad2deg(np.arccos(cosines.min())))
    centers = np.array([o.camera.center for o in observations])
    if np.linalg.norm(np.ptp(centers, axis=0)) < 1e-8 or max_parallax < .5:
        raise ValueError(label + " 三角化退化：视角基线太小（视线夹角 %.3f°），请选位移更大的 RGB" % max_parallax)

    def residual(point):
        return np.concatenate([o.camera.project(point)[0] - o.pixel for o in observations])

    candidates = [_ray_intersection(observations)]
    for pair in list(combinations(observations, 2))[:120]:
        if abs(np.dot(pair[0].camera.ray(pair[0].pixel), pair[1].camera.ray(pair[1].pixel))) < .99999:
            candidates.append(_ray_intersection(pair))
    valid = [p for p in candidates if np.isfinite(p).all() and all(o.camera.project(p)[1] > 1e-8 for o in observations)]
    if not valid:
        raise ValueError(label + " 无法三角化到相机前方；请检查对应点、相机位姿和坐标尺寸")
    initial = min(valid, key=lambda p: np.sum(np.sqrt(1 + (residual(p) / 3.) ** 2) - 1))
    fit = least_squares(residual, initial, loss="soft_l1", f_scale=3., x_scale="jac", max_nfev=500,
                        ftol=1e-11, xtol=1e-11, gtol=1e-11)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(label + " 三角化优化未收敛: " + str(fit.message))
    if any(o.camera.project(fit.x)[1] <= 1e-8 for o in observations):
        raise ValueError(label + " 出现在相机后方；请检查标注")
    errors = [float(np.linalg.norm(o.camera.project(fit.x)[0] - o.pixel)) for o in observations]
    return fit.x, {"max_parallax_deg": max_parallax, "rmse_px": float(np.sqrt(np.mean(np.square(errors)))),
                   "max_error_px": max(errors), "views": len(observations)}


def _initial_frame(directions):
    if len(directions) < 2:
        raise ValueError("至少需要两个可独立求解的轴：每个轴请在两个非退化视角中标记；第三轴可留空，按右手规则补齐")
    vectors = dict(directions)
    if len(vectors) == 3:
        raw = np.column_stack([vectors[axis] for axis in AXES])
        if np.linalg.det(raw) < 0:
            raise ValueError("X/Y/Z 的正方向构成左手系。请修改一根轴的正方向，使 X × Y = Z；工具不会静默翻转用户轴")
    elif "x" not in vectors:
        vectors["x"] = np.cross(vectors["y"], vectors["z"])
    elif "y" not in vectors:
        vectors["y"] = np.cross(vectors["z"], vectors["x"])
    else:
        vectors["z"] = np.cross(vectors["x"], vectors["y"])
    raw = np.column_stack([vectors[axis] for axis in AXES])
    if abs(np.linalg.det(raw)) < .2:
        raise ValueError("所标轴接近平行或共面，无法构成稳定的正交坐标系")
    U, _, Vt = np.linalg.svd(raw)
    return U @ np.diag([1., 1., np.linalg.det(U @ Vt)]) @ Vt


def _direction_seed(observations):
    if len(observations) < 2:
        return None, {"views": len(observations), "independently_solved": False}
    normals = np.array([o.plane_normal for o in observations])
    _, singular, Vt = np.linalg.svd(normals, full_matrices=True)
    separation = float(singular[1] / max(singular[0], 1e-12))
    diagnostics = {"views": len(observations), "plane_independence": separation,
                   "independently_solved": separation >= .005}
    if separation < .005:
        return None, diagnostics
    direction = Vt[-1]
    agreement = sum(float(np.dot(o.projected_direction(direction), o.unit)) for o in observations)
    if agreement < 0:
        direction = -direction
    return direction, diagnostics


def _fit_directions(axes):
    seeds, diagnostics = {}, {}
    for axis in AXES:
        seed, diagnostics[axis] = _direction_seed(axes[axis])
        if seed is not None:
            seeds[axis] = seed
    try:
        initial = _initial_frame(seeds)
    except ValueError as error:
        if len(seeds) < 2:
            raise ValueError(str(error) + "；方向平面接近平行时，应增加不同位置/角度的视图") from error
        raise

    def residual(rotvec):
        rotation = Rotation.from_rotvec(rotvec).as_matrix()
        parts = []
        for index, axis in enumerate(AXES):
            for observation in axes[axis]:
                predicted = observation.projected_direction(rotation[:, index])
                parts.extend(min(observation.length, 500.) * .5 * (predicted - observation.unit))
        return np.asarray(parts)

    fit = least_squares(residual, Rotation.from_matrix(initial).as_rotvec(), loss="soft_l1", f_scale=3.,
                        max_nfev=800, ftol=1e-11, xtol=1e-11, gtol=1e-11)
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    if not fit.success or len(singular) < 3 or singular[-1] < singular[0] * 1e-6:
        raise ValueError("轴方向优化未收敛或约束退化，请增加视角差更大的标注")
    rotation = Rotation.from_rotvec(fit.x).as_matrix()
    rows = []
    for index, axis in enumerate(AXES):
        for observation in axes[axis]:
            predicted = observation.projected_direction(rotation[:, index])
            dot = float(np.clip(np.dot(predicted, observation.unit), -1, 1))
            angle = float(np.rad2deg(np.arccos(dot)))
            cross = float(predicted[0] * observation.unit[1] - predicted[1] * observation.unit[0])
            rows.append({"image": observation.camera.name, "axis": axis, "angle_error_deg": angle,
                         "line_residual_px": abs(cross) * observation.length,
                         "segment_length_px": observation.length, "positive_direction_agrees": dot > 0,
                         "start_original_px": observation.start.tolist(), "end_original_px": observation.end.tolist()})
    if any(row["angle_error_deg"] > 35 for row in rows):
        worst = max(rows, key=lambda row: row["angle_error_deg"])
        raise ValueError("方向标注不一致: %s 的 +%s 偏差 %.1f°。请检查正负方向、右手规则，或标记更长的平行边" %
                         (worst["image"], worst["axis"].upper(), worst["angle_error_deg"]))
    return rotation, diagnostics, rows


def _fit_endpoints(origins, axes, initial_origin):
    seeds, triangulations, points = {}, {}, {}
    for axis in AXES:
        if len(axes[axis]) >= 2:
            points[axis], triangulations[axis] = triangulate(axes[axis], "+" + axis.upper() + " 端点")
            delta = points[axis] - initial_origin
            if np.linalg.norm(delta) < 1e-7:
                raise ValueError(axis + " 端点与原点过近")
            seeds[axis] = delta / np.linalg.norm(delta)
    initial_frame = _initial_frame(seeds)
    present = [axis for axis in AXES if axes[axis]]
    initial_lengths = []
    for axis in present:
        if axis in points:
            length = np.linalg.norm(points[axis] - initial_origin)
        else:
            # A single endpoint view can determine length along an otherwise known axis.
            observation = axes[axis][0]
            ray = observation.camera.ray(observation.pixel)
            direction = initial_frame[:, AXES.index(axis)]
            coefficient = np.linalg.lstsq(np.column_stack([direction, -ray]),
                                         observation.camera.center - initial_origin, rcond=None)[0]
            length = float(coefficient[0])
            if length <= 1e-8:
                raise ValueError("单视图 +%s 端点无法确定正长度，请再标一个视角" % axis.upper())
        initial_lengths.append(length)
    initial = np.r_[initial_origin, Rotation.from_matrix(initial_frame).as_rotvec(), np.log(initial_lengths)]

    def unpack(parameters):
        return parameters[:3], Rotation.from_rotvec(parameters[3:6]).as_matrix(), np.exp(parameters[6:])

    def residual(parameters):
        origin, rotation, lengths = unpack(parameters)
        parts = [o.camera.project(origin)[0] - o.pixel for o in origins]
        for axis, length in zip(present, lengths):
            point = origin + rotation[:, AXES.index(axis)] * length
            parts.extend(o.camera.project(point)[0] - o.pixel for o in axes[axis])
        return np.concatenate(parts)

    lower, upper = np.full(len(initial), -np.inf), np.full(len(initial), np.inf)
    lower[6:], upper[6:] = np.log(initial_lengths) - 8., np.log(initial_lengths) + 8.
    fit = least_squares(residual, initial, bounds=(lower, upper), loss="soft_l1", f_scale=3., x_scale="jac",
                        max_nfev=1200, ftol=1e-11, xtol=1e-11, gtol=1e-11)
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    if not fit.success or len(singular) < len(initial) or singular[-1] < singular[0] * 1e-8:
        raise ValueError("端点联合优化未收敛或退化，请增加视角与对应点")
    origin, rotation, lengths = unpack(fit.x)
    rows = []
    for axis, length in zip(present, lengths):
        point = origin + rotation[:, AXES.index(axis)] * length
        for observation in axes[axis]:
            pixel, depth = observation.camera.project(point)
            if depth <= 1e-8:
                raise ValueError("拟合的 +%s 端点出现在 %s 相机后方" % (axis.upper(), observation.camera.name))
            rows.append({"image": observation.camera.name, "axis": axis,
                         "error_px": float(np.linalg.norm(pixel - observation.pixel)),
                         "observed_original_px": observation.pixel.tolist(), "predicted_original_px": pixel.tolist()})
    return origin, rotation, dict(zip(present, map(float, lengths))), triangulations, rows


def solve(document, dataset, axis_length=None):
    mode, origins, axes, used = parse_observations(document, dataset)
    origin, origin_diagnostics = triangulate(origins, "原点")
    if mode == "directions":
        rotation, axis_diagnostics, rows = _fit_directions(axes)
        lengths = {}
    else:
        origin, rotation, lengths, axis_diagnostics, rows = _fit_endpoints(origins, axes, origin)
    origin_rows = []
    for observation in origins:
        pixel, z = observation.camera.project(origin)
        if z <= 1e-8:
            raise ValueError("拟合原点出现在相机后方")
        origin_rows.append({"image": observation.camera.name, "error_px": float(np.linalg.norm(pixel - observation.pixel)),
                            "observed_original_px": observation.pixel.tolist(), "predicted_original_px": pixel.tolist()})
    errors = np.array([row["error_px"] for row in origin_rows])
    origin_diagnostics.update(rmse_px=float(np.sqrt(np.mean(errors ** 2))), max_error_px=float(errors.max()))
    warnings = list(dataset.notes)
    if errors.max() > 5:
        warnings.append("原点最大重投影误差 %.2f 原图像素；请检查逐图诊断，必要时重新标注。" % errors.max())
    if errors.max() > 50:
        raise ValueError("原点最大重投影误差 %.1f 原图像素，不能作为可靠标定，请检查对应点/相机/图像尺寸" % errors.max())
    if origin_diagnostics["max_parallax_deg"] < 3:
        warnings.append("原点视线夹角小于 3°，深度敏感，建议增加位移更大的视图。")
    if mode == "directions":
        bad = [row for row in rows if row["angle_error_deg"] > 3]
        if bad:
            warnings.append("有 %d 个轴方向的投影夹角误差大于 3°；请查看 axis_observations。" % len(bad))
    elif rows:
        max_endpoint_error = max(row["error_px"] for row in rows)
        if max_endpoint_error > 50:
            raise ValueError("轴端点最大重投影误差 %.1f 像素，请确认每根轴标的是同一个物理端点且轴互相垂直" % max_endpoint_error)
        if max_endpoint_error > 5:
            warnings.append("轴端点最大重投影误差 %.2f 原图像素。" % max_endpoint_error)
    missing = [axis for axis in AXES if not axes[axis]]
    if missing:
        warnings.append("未标注的 %s 轴由正交与右手约束推定，请用验证图确认正方向。" % "/".join(missing).upper())
    if axis_length is None:
        distances = [np.linalg.norm(o.camera.center - origin) for o in origins]
        axis_length = float(np.median(list(lengths.values()))) if lengths else float(np.median(distances) * .15)
    if not np.isfinite(axis_length) or axis_length <= 0:
        raise ValueError("--axis-length 必须是正的模型单位长度")
    forward = np.eye(4)
    forward[:3, :3], forward[:3, 3] = rotation, origin
    inverse = np.eye(4)
    inverse[:3, :3], inverse[:3, 3] = rotation.T, -rotation.T @ origin
    return {"schema_version": 1, "mode": mode, "origin_model": origin.tolist(),
            "axes_model": {axis: rotation[:, index].tolist() for index, axis in enumerate(AXES)},
            "R_model_from_axis": rotation.tolist(), "T_model_from_axis": forward.tolist(),
            "T_axis_from_model": inverse.tolist(), "axis_length_model": float(axis_length),
            "endpoint_lengths_model": lengths, "length_unit": "original_model_unit",
            "scale_is_metric": False, "handedness": "right", "used_images": used, "inferred_axes": missing,
            "convention": {"vectors": "column", "R_columns": ["+X_model", "+Y_model", "+Z_model"],
                           "axis_to_model": "p_model = R_model_from_axis @ p_axis + origin_model",
                           "model_to_axis": "p_axis = T_axis_from_model[:3,:3] @ p_model + T_axis_from_model[:3,3]",
                           "pixels": "original RGB, u right, v down, top-left pixel center=(0,0)"},
            "diagnostics": {"origin": origin_diagnostics, "origin_observations": origin_rows,
                            "axes": axis_diagnostics, "axis_observations": rows,
                            "orthogonality_error": float(np.linalg.norm(rotation.T @ rotation - np.eye(3))),
                            "determinant": float(np.linalg.det(rotation)), "warnings": warnings}}


def validate_result(result):
    try:
        if result["schema_version"] != 1 or result["handedness"] != "right":
            raise ValueError("不支持的标定结果格式")
        origin = np.asarray(result["origin_model"], dtype=float)
        rotation = np.asarray(result["R_model_from_axis"], dtype=float)
        forward = np.asarray(result["T_model_from_axis"], dtype=float)
        inverse = np.asarray(result["T_axis_from_model"], dtype=float)
        if origin.shape != (3,) or rotation.shape != (3, 3) or forward.shape != (4, 4) or inverse.shape != (4, 4):
            raise ValueError("标定结果矩阵尺寸错误")
        if not all(np.isfinite(v).all() for v in (origin, rotation, forward, inverse)):
            raise ValueError("标定结果包含非有限值")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7):
            raise ValueError("标定结果旋转不是右手正交矩阵")
        expected = np.eye(4)
        expected[:3, :3], expected[:3, 3] = rotation, origin
        if not np.allclose(expected, forward, atol=1e-7) or not np.allclose(forward @ inverse, np.eye(4), atol=1e-7):
            raise ValueError("标定结果中变换矩阵不一致")
        for index, axis in enumerate(AXES):
            if not np.allclose(result["axes_model"][axis], rotation[:, index], atol=1e-7):
                raise ValueError("axes_model 与 R 的列不一致")
        if not np.isfinite(result["axis_length_model"]) or result["axis_length_model"] <= 0:
            raise ValueError("标定结果的轴长度无效")
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("标定结果缺少必要字段或字段类型错误") from error
    return result
