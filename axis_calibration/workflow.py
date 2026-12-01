"""Image preparation, terminal annotation, reproducible exports and verification."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from .dataset import camera_fingerprint, file_fingerprint, model_directory, select_views
from .solver import AXES, validate_result

COLORS = {"x": (255, 72, 72), "y": (71, 225, 118), "z": (78, 150, 255)}
RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def font(size=20):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _label(draw, xy, text, color=(255, 255, 255), size=20):
    draw.text(tuple(xy), text, fill=color, font=font(size), stroke_width=2, stroke_fill=(0, 0, 0))


def grid_image(image, step=100):
    result = image.copy().convert("RGBA")
    overlay = Image.new("RGBA", result.size)
    draw = ImageDraw.Draw(overlay)
    for u in range(0, image.width, step):
        draw.line((u, 0, u, image.height), fill=(255, 255, 255, 65), width=1)
        _label(draw, (u + 3, 3), str(u), size=15)
    for v in range(0, image.height, step):
        draw.line((0, v, image.width, v), fill=(255, 255, 255, 65), width=1)
        _label(draw, (3, v + 3), str(v), size=15)
    return Image.alpha_composite(result, overlay).convert("RGB")


def contact_sheet(entries, path, cell_width=560, columns=2):
    if not entries:
        return
    rows = int(math.ceil(len(entries) / columns))
    max_ratio = max(image.height / image.width for image, _ in entries)
    cell_height = int(math.ceil(cell_width * max_ratio)) + 40
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), (23, 28, 36))
    draw = ImageDraw.Draw(sheet)
    for index, (image, label) in enumerate(entries):
        thumb = image.copy()
        thumb.thumbnail((cell_width, cell_height - 40), RESAMPLE)
        x, y = (index % columns) * cell_width, (index // columns) * cell_height
        sheet.paste(thumb, (x + (cell_width - thumb.width) // 2, y))
        _label(draw, (x + 10, y + cell_height - 33), label, size=16)
    sheet.save(str(path))


def prepare(dataset, output, count=6, width=1600, names=None, mode="directions", force=False):
    output = Path(output).resolve()
    annotation_path = output / "annotations.json"
    if annotation_path.exists() and not force:
        raise ValueError("已有标注文件，避免覆盖: %s。请换 --out；确需重建时使用 --force。" % annotation_path)
    if names:
        unknown = set(names) - dataset.by_name.keys()
        if unknown or len(set(names)) != len(names):
            raise ValueError("图像名称不存在或重复: " + ", ".join(sorted(unknown or set(names))))
        cameras = [dataset.by_name[name] for name in names]
    else:
        cameras = select_views(dataset.cameras, dataset.center(), count)
    if len(cameras) < 2:
        raise ValueError("至少需要两个有效 RGB 视图，请使用 --image-names 指定")
    for directory in ("rgb", "grid"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    views, sheet = [], []
    for index, camera in enumerate(cameras):
        preview = camera.resized(width)
        with Image.open(dataset.image_path(camera.name)) as source:
            image = source.convert("RGB").resize((preview.width, preview.height), RESAMPLE)
        basename = "%02d_%s.png" % (index, re.sub(r"[^a-zA-Z0-9_.-]", "_", camera.name))
        image.save(str(output / "rgb" / basename))
        grid_image(image).save(str(output / "grid" / basename))
        views.append({"image": camera.name, "image_size": [preview.width, preview.height],
                      "preview": "grid/" + basename, "origin": None, "x": None, "y": None, "z": None})
        sheet.append((image, "%s | %dx%d" % (camera.name, preview.width, preview.height)))
    document = {"schema_version": 1, "mode": mode, "dataset": str(dataset.path), "model": str(dataset.model),
                "images": str(dataset.images),
                "pixel_convention": "Use pixels in the listed preview / image_size; u right, v down. No crop.",
                "views": views}
    write_json(annotation_path, document)
    write_json(output / "cameras.json", [c.as_dict() for c in dataset.cameras])
    contact_sheet(sheet, output / "contact_sheet.jpg")
    return annotation_path


def _parse_input(text, allow_segment):
    text = text.strip()
    if text.lower() in ("-", "null", "none"):
        return None
    if text.startswith("[") or text.startswith("{"):
        value = json.loads(text)
    else:
        halves = text.split(";")
        points = [list(map(float, re.split(r"[\s,]+", half.strip()))) for half in halves]
        if len(points) == 1:
            value = points[0]
        elif len(points) == 2 and allow_segment:
            value = {"start": points[0], "end": points[1]}
        else:
            raise ValueError("输入 u,v；平行边用 u1,v1;u2,v2")
    points = [value.get("start"), value.get("end")] if isinstance(value, dict) else [value]
    if isinstance(value, dict) and not allow_segment:
        raise ValueError("这里需要一个点 u,v")
    for point in points:
        if (not isinstance(point, list) or len(point) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in point)
                or not np.isfinite(point).all()):
            raise ValueError("每个点必须是两个有限数字 u,v")
    return value


def annotate(path, input_fn=input):
    from .solver import read_document
    path = Path(path).resolve()
    document = read_document(path)
    direction_mode = document.get("mode", "directions") == "directions"
    print("坐标按各图 image_size；u 向右，v 向下。Enter 保留，- 清空，s 跳过本图，q 保存退出。")
    print("原点须为同一物理点；" + ("轴点只表示正方向，也可输入平行边 u1,v1;u2,v2。" if direction_mode else "每根轴须在各图中标记同一个物理端点。"))
    for index, view in enumerate(document["views"]):
        print("\n[%d/%d] %s，坐标图大小 %s" % (index + 1, len(document["views"]), view["image"], view.get("image_size", "原图")))
        if view.get("preview"):
            print("查看图像: " + str(path.parent / view["preview"]))
        for key in ("origin", "x", "y", "z"):
            while True:
                try:
                    text = input_fn("%s 当前 %s > " % (key, view.get(key))).strip()
                except (EOFError, KeyboardInterrupt):
                    write_json(path, document)
                    print("\n已保存: " + str(path))
                    return False
                if text.lower() == "q":
                    write_json(path, document)
                    print("已保存: " + str(path))
                    return False
                if text.lower() == "s":
                    break
                if not text:
                    break
                try:
                    view[key] = _parse_input(text, direction_mode and key != "origin")
                    write_json(path, document)  # Persist each answer, including clears.
                    break
                except (ValueError, TypeError) as error:
                    print("输入无效: " + str(error))
            if text.lower() == "s":
                break
    write_json(path, document)
    print("\n标注已保存: " + str(path))
    return True


def _clip_line(start, end, width, height):
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    delta = end - start
    lower, upper = 0., 1.
    for p, q in zip((-delta[0], delta[0], -delta[1], delta[1]),
                    (start[0], width - 1 - start[0], start[1], height - 1 - start[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            ratio = q / p
            if p < 0:
                lower = max(lower, ratio)
            else:
                upper = min(upper, ratio)
    if lower > upper:
        return None
    return start + lower * delta, start + upper * delta


def _arrow(draw, start, end, color, width=4, label=None, canvas=None):
    if canvas is not None:
        clipped = _clip_line(start, end, *canvas)
        if clipped is None:
            return False
        start, end = clipped
    start, end = np.asarray(start), np.asarray(end)
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length < 2:
        return False
    coords = tuple(start) + tuple(end)
    draw.line(coords, fill=(0, 0, 0), width=width + 3)
    draw.line(coords, fill=color, width=width)
    direction = delta / length
    side = np.array([-direction[1], direction[0]])
    tip_size = min(15., length * .3)
    base = end - direction * tip_size
    triangle = [tuple(end), tuple(base + side * tip_size * .45), tuple(base - side * tip_size * .45)]
    draw.polygon(triangle, fill=color)
    if label:
        position = end + [7, -22]
        if canvas:
            position = np.clip(position, [4, 4], [canvas[0] - 45, canvas[1] - 30])
        _label(draw, position, label, color, size=22)
    return True


def overlay_axes(image, camera, result, axis_length=None, annotation=None):
    output = image.copy().convert("RGB")
    if output.size != (camera.width, camera.height):
        raise ValueError("Overlay image and camera dimensions differ")
    draw = ImageDraw.Draw(output)
    origin = np.asarray(result["origin_model"])
    rotation = np.asarray(result["R_model_from_axis"])
    length = result["axis_length_model"] if axis_length is None else axis_length
    origin_pixel, origin_z = camera.project(origin)
    in_frame = bool(origin_z > .01 and 0 <= origin_pixel[0] < camera.width and 0 <= origin_pixel[1] < camera.height)
    projections = {"origin": {"pixel": origin_pixel.tolist(), "camera_z": float(origin_z), "in_frame": in_frame}, "axes": {}}
    for index, axis in enumerate(AXES):
        endpoint = origin + rotation[:, index] * length
        pixel, z = camera.project(endpoint)
        start, end = origin.copy(), endpoint.copy()
        _, depths = camera.project(np.array([start, end]))
        visible = False
        if max(depths) > .01:
            if depths[0] <= .01:
                start += (end - start) * ((.01 - depths[0]) / (depths[1] - depths[0]))
            elif depths[1] <= .01:
                end = start + (end - start) * ((.01 - depths[0]) / (depths[1] - depths[0]))
            pixels, _ = camera.project(np.array([start, end]))
            visible = _arrow(draw, pixels[0], pixels[1], COLORS[axis], label="+" + axis.upper(), canvas=output.size)
        projections["axes"][axis] = {"endpoint_model": endpoint.tolist(), "endpoint_pixel": pixel.tolist(),
                                      "endpoint_camera_z": float(z), "line_visible_in_frame": visible}
    if in_frame:
        u, v = origin_pixel
        draw.ellipse((u-5, v-5, u+5, v+5), fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        _label(draw, (max(4, min(camera.width-60, u+8)), max(4, min(camera.height-28, v+5))), "O", size=20)
    if annotation:
        # Hollow markers show what was supplied; solid arrows show the fitted frame.
        source_size = np.asarray(annotation.get("image_size", [camera.width, camera.height]), dtype=float)
        def resize_pixel(point):
            return (np.asarray(point) + .5) * [camera.width, camera.height] / source_size - .5
        for key in ("origin", "x", "y", "z"):
            value = annotation.get(key)
            if value is None:
                continue
            if isinstance(value, dict):
                point, start = resize_pixel(value["end"]), resize_pixel(value["start"])
                clipped = _clip_line(start, point, *output.size)
                if clipped is not None:
                    draw.line(tuple(clipped[0]) + tuple(clipped[1]), fill=COLORS[key], width=1)
            else:
                point = resize_pixel(value)
            if np.all(np.isfinite(point)) and 0 <= point[0] < output.width and 0 <= point[1] < output.height:
                u, v = point
                color = (255, 255, 255) if key == "origin" else COLORS[key]
                draw.ellipse((u-7, v-7, u+7, v+7), outline=color, width=2)
    _label(draw, (12, image.height - 30), "X red   Y green   Z blue | axes overlay (always visible)", size=16)
    return output, projections


def save_result(result, document, dataset, output, width=1280):
    validate_result(result)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result.update(dataset=str(dataset.path), images=str(dataset.images), model=str(dataset.model),
                  camera_source=dataset.camera_source, camera_fingerprint=camera_fingerprint(dataset.cameras),
                  model_fingerprint=file_fingerprint(dataset.model),
                  solved_at=datetime.now(timezone.utc).isoformat(),
                  annotated_cameras=[dataset.by_name[name].as_dict() for name in result["used_images"]])
    if document.get("purpose"):
        result["purpose"] = document["purpose"]
    write_json(output / "result.json", result)
    write_json(output / "annotations_used.json", document)
    if result.get("mode") == "spatial":
        write_json(output / "selection_3d.json", document)
    np.savez_compressed(str(output / "transforms.npz"), origin_model=result["origin_model"],
                        R_model_from_axis=result["R_model_from_axis"], T_model_from_axis=result["T_model_from_axis"],
                        T_axis_from_model=result["T_axis_from_model"], axis_length_model=result["axis_length_model"])
    origin, rotation = np.asarray(result["origin_model"]), np.asarray(result["R_model_from_axis"])
    points = [origin] + [origin + rotation[:, index] * result["axis_length_model"] for index in range(3)]
    lines = ["ply", "format ascii 1.0", "comment Original GS model coordinates, right-handed frame",
             "element vertex 4", "property float x", "property float y", "property float z",
             "property uchar red", "property uchar green", "property uchar blue",
             "element edge 3", "property int vertex1", "property int vertex2",
             "property uchar red", "property uchar green", "property uchar blue", "end_header"]
    for point, color in zip(points, [(255, 255, 255)] + [COLORS[a] for a in AXES]):
        lines.append(" ".join("%.12g" % x for x in point) + " " + " ".join(map(str, color)))
    for index, axis in enumerate(AXES):
        lines.append("0 %d %s" % (index + 1, " ".join(map(str, COLORS[axis]))))
    (output / "axes.ply").write_text("\n".join(lines) + "\n", encoding="ascii")
    report = ["模型坐标系中的标定轴（原模型未做平移、旋转或缩放）",
              "model = " + str(dataset.model), "origin_model = " + str(result["origin_model"])]
    report.extend("+" + axis.upper() + " = " + str(result["axes_model"][axis]) for axis in AXES)
    report.extend(["", "列向量约定: p_model = R_model_from_axis @ p_axis + origin_model",
                   "T_model_from_axis:\n" + np.array2string(np.asarray(result["T_model_from_axis"]), precision=10),
                   "T_axis_from_model:\n" + np.array2string(np.asarray(result["T_axis_from_model"]), precision=10),
                   "", "长度单位为模型单位；未标定物理尺度。显示轴长 = %.8g" % result["axis_length_model"],
                   ("原点直接取自模型三维坐标；无多视图重投影误差指标。"
                    if result["diagnostics"]["origin"]["rmse_px"] is None
                    else "origin RMSE = %.4f original pixels" % result["diagnostics"]["origin"]["rmse_px"])])
    report.extend(result["diagnostics"]["warnings"])
    (output / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    checks = output / "input_checks"
    checks.mkdir(exist_ok=True)
    sheet, projections = [], []
    by_name = {view["image"]: view for view in document["views"]}
    for index, name in enumerate(result["used_images"]):
        camera = dataset.by_name[name].resized(width)
        with Image.open(dataset.image_path(name)) as source:
            rgb = source.convert("RGB").resize((camera.width, camera.height), RESAMPLE)
        image, projection = overlay_axes(rgb, camera, result, annotation=by_name[name])
        filename = "%02d_%s.png" % (index, re.sub(r"[^a-zA-Z0-9_.-]", "_", name))
        image.save(str(checks / filename))
        sheet.append((image, name + " | annotation view"))
        projections.append({"image": name, "camera": camera.as_dict(), "projection": projection, "file": filename})
    contact_sheet(sheet, checks / "contact_sheet.jpg")
    write_json(checks / "projections.json", projections)
    return output / "result.json"


def verify(result, dataset, output, count=6, novel_count=3, width=1280, backend="auto", gpu="auto",
           rgb_only=False, axis_length=None, progress=None):
    validate_result(result)
    if camera_fingerprint(dataset.cameras) != result.get("camera_fingerprint"):
        raise ValueError("相机与标定时不一致；请使用相同的数据/相机，或重新标定")
    fingerprint = file_fingerprint(dataset.model)
    recorded = result.get("model_fingerprint", {})
    if any(fingerprint.get(key) != recorded.get(key) for key in ("sha256", "bytes")):
        raise ValueError("GS PLY 与标定时的模型不一致，不能把轴直接套用到另一个坐标系")
    if axis_length is not None and (not np.isfinite(axis_length) or axis_length <= 0):
        raise ValueError("--axis-length 必须为正的模型单位长度")
    origin = np.asarray(result["origin_model"])
    heldout = select_views(dataset.cameras, origin, count, exclude=set(result["used_images"]))
    notes = []
    if len(heldout) < count:
        notes.append("仅有 %d 个未标注且原点在画内的采集视角（请求 %d）。" % (len(heldout), count))
    renderer = None
    if rgb_only:
        novel_count = 0
        notes.append("rgb-only: 仅对其他原始 RGB 做投影验证，未生成 GS 新视角图。")
    else:
        from .renderer import GaussianRenderer
        renderer = GaussianRenderer(dataset.model, backend=backend, gpu=gpu)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cameras = [(c.resized(width), "heldout_rgb_pose", c.name) for c in heldout]
    if novel_count:
        anchors = heldout or select_views(dataset.cameras, origin, 1)
        if not anchors:
            raise ValueError("没有适合生成新视角的锚定相机")
        frame = np.asarray(result["R_model_from_axis"])
        for index in range(novel_count):
            anchor = anchors[index % len(anchors)].resized(width)
            yaw = np.deg2rad(((-1) ** index) * (8 + 3 * (index // len(anchors))))
            pitch = np.deg2rad(((-1) ** (index // 2)) * 4)
            # Rotate camera center and basis together about the calibrated origin.
            orbit = Rotation.from_rotvec(frame[:, 1] * yaw).as_matrix() @ Rotation.from_rotvec(frame[:, 0] * pitch).as_matrix()
            camera = replace(anchor, name="novel_%02d_from_%s" % (index, anchor.name),
                             center=origin + orbit @ (anchor.center - origin), rotation=orbit @ anchor.rotation)
            cameras.append((camera, "novel_orbit_pose", anchor.name))
    if not cameras:
        raise ValueError("没有可用的验证视角；请减少标注视图或开启新视角渲染")
    white_background = False
    cfg = model_directory(dataset.model) / "cfg_args"
    if cfg.is_file():
        white_background = bool(re.search(r"\bwhite_background\s*=\s*True\b", cfg.read_text(encoding="utf-8")))
    rows, sheet = [], []
    for index, (camera, kind, source_name) in enumerate(cameras):
        key = "%02d_%s" % (index, "heldout" if kind == "heldout_rgb_pose" else "novel")
        print("验证 [%d/%d]: %s (%s)" % (index + 1, len(cameras), camera.name, kind), flush=True)
        if progress:
            progress(index + 1, len(cameras), camera.name)
        row = {"kind": kind, "source_image": source_name, "camera": camera.as_dict(), "files": {}}
        original_axes = None
        if kind == "heldout_rgb_pose":
            with Image.open(dataset.image_path(source_name)) as source:
                original = source.convert("RGB").resize((camera.width, camera.height), RESAMPLE)
            original_axes, projection = overlay_axes(original, camera, result, axis_length)
            filename = key + "_rgb_axes.png"
            original_axes.save(str(output / filename))
            row["files"]["rgb_axes"] = filename
            row["projection"] = projection
        if renderer is not None:
            rgb = renderer.render(camera, white_background=white_background)
            with_axes, projection = overlay_axes(rgb, camera, result, axis_length)
            rgb.save(str(output / (key + "_gs_rgb.png")))
            with_axes.save(str(output / (key + "_gs_axes.png")))
            row["files"].update(gs_rgb=key + "_gs_rgb.png", gs_axes=key + "_gs_axes.png")
            row["projection"] = projection
            if original_axes is not None:
                comparison = Image.new("RGB", (camera.width * 2, camera.height + 32), (23, 28, 36))
                comparison.paste(original_axes, (0, 32))
                comparison.paste(with_axes, (camera.width, 32))
                draw = ImageDraw.Draw(comparison)
                _label(draw, (10, 5), "Original RGB + calibrated axes", size=18)
                _label(draw, (camera.width + 10, 5), "GS render + calibrated axes", size=18)
                comparison.save(str(output / (key + "_comparison.jpg")))
                row["files"]["comparison"] = key + "_comparison.jpg"
            sheet.append((with_axes, camera.name + " | " + kind))
        else:
            sheet.append((original_axes, camera.name + " | original RGB"))
        if not row["projection"]["origin"]["in_frame"]:
            notes.append(camera.name + ": 原点不在画内。")
        for axis in AXES:
            if not row["projection"]["axes"][axis]["line_visible_in_frame"]:
                notes.append(camera.name + ": +" + axis.upper() + " 投影过短或位于画外。")
        rows.append(row)
    contact_sheet(sheet, output / "contact_sheet.jpg")
    manifest = {"schema_version": 1, "rendered_at": datetime.now(timezone.utc).isoformat(),
                "backend": renderer.backend if renderer else "original_rgb_only",
                "heldout_means": "not used for manual axis fitting; acquisition views may have been used to train GS",
                "overlay": "Always-visible positive XYZ arrows, no depth occlusion; red X, green Y, blue Z",
                "axis_length_model": axis_length if axis_length is not None else result["axis_length_model"],
                "model_fingerprint": fingerprint, "camera_fingerprint": result["camera_fingerprint"],
                "frame": {"origin_model": result["origin_model"], "R_model_from_axis": result["R_model_from_axis"]},
                "purpose": result.get("purpose", "user supplied calibration"),
                "notes": notes, "views": rows}
    write_json(output / "manifest.json", manifest)
    return output / "contact_sheet.jpg"
