"""Chinese CLI for the complete prepare -> annotate -> solve -> render workflow."""
from __future__ import annotations

import argparse
import json
import re
import sys

import numpy as np

from .config import (CONFIG_PATH, dataset_from_options, default_output, load_config,
                     project_path, save_config)
from .dataset import file_fingerprint
from .solver import read_document, solve, validate_result
from .workflow import annotate, prepare, save_result, verify


def _integer_at_least(minimum):
    def parse(value):
        value = int(value)
        if value < minimum:
            raise argparse.ArgumentTypeError("必须 >= %d" % minimum)
        return value
    return parse


def _data_options(parser):
    parser.add_argument("--dataset", help="场景根目录；相对路径从项目根目录解析，默认读取本地配置")
    parser.add_argument("--model", help="GS PLY 或含 point_cloud 的模型目录，相对项目根目录；默认取最高 iteration")
    parser.add_argument("--images", help="RGB 目录；相对路径从场景根目录解析，默认 images")


def _render_options(parser):
    parser.add_argument("--views", type=_integer_at_least(0), default=6, help="未参与手工标定的采集视角数（默认 6）")
    parser.add_argument("--novel-views", type=_integer_at_least(0), default=3, help="绕标定原点生成的新相机视角数（默认 3）")
    parser.add_argument("--backend", choices=("auto", "native"), default="auto")
    parser.add_argument("--gpu", default="auto", help="GPU 编号/UUID；默认尊重已有 CUDA_VISIBLE_DEVICES，或选空闲显存最多的卡")
    parser.add_argument("--rgb-only", action="store_true", help="只在其他原始 RGB 上投影轴，无需 CUDA，不生成 GS 新视角")


def _solve_options(parser):
    _data_options(parser)
    parser.add_argument("--annotations", help="标注 JSON，默认 outputs/<场景名>/prepare/annotations.json")
    parser.add_argument("--out", help="标定输出目录，默认 outputs/<数据名>/calibration")
    parser.add_argument("--axis-length", type=float, help="验证图中轴的长度，单位为原模型单位；不改变标定旋转")
    parser.add_argument("--width", type=_integer_at_least(16), default=1280, help="验证图宽度")
    parser.add_argument("--render", action="store_true", help="求解后立即用其他视角生成验证图")
    _render_options(parser)


def _dataset(args, document=None, document_path=None):
    return dataset_from_options(args, document, document_path)


def _initialize(args):
    if getattr(args, "dataset_path", None):
        if args.dataset:
            raise ValueError("场景路径只需提供一次：init <路径> 或 init --dataset <路径>")
        args.dataset = args.dataset_path
    previous = load_config()
    if not args.dataset and sys.stdin.isatty():
        default = previous.get("dataset", "")
        value = input("场景根目录（相对项目根目录）%s > " % (" ["+default+"]" if default else "")).strip()
        args.dataset = value or default or None
    if not args.dataset and not previous.get("dataset"):
        raise ValueError("请提供场景根目录：./run.sh init --dataset data/example_scene")
    dataset = _dataset(args)
    model = args.model
    if not model and previous.get("dataset") and project_path(previous["dataset"]) == dataset.path:
        model = previous.get("model")
    save_config(dataset, model=model, python=getattr(args, "python", None))
    print("本地配置已保存: " + CONFIG_PATH.name)
    print("场景: " + str(dataset.path))
    print("GS 模型: " + str(dataset.model))
    print("RGB: " + str(dataset.images))
    print("相机: %d，来源 %s" % (len(dataset.cameras), dataset.camera_source))
    print("下一步: bash run.sh ssh（VS Code Remote SSH），或 bash run.sh web（普通启动）")
    return dataset


def _annotations_path(args):
    if args.annotations:
        return project_path(args.annotations)
    return default_output(_dataset(args), "prepare") / "annotations.json"


def _result_path(args):
    if args.result:
        return project_path(args.result)
    output = default_output(_dataset(args), "calibration")
    candidates = [output / "result.json"]
    pointer = output / "latest_web_result.json"
    if pointer.is_file():
        try:
            run = json.loads(pointer.read_text(encoding="utf-8"))["run"]
            if isinstance(run, str) and re.fullmatch(r"[A-Za-z0-9_-]+", run):
                candidates.append(output / "web_runs" / run / "result.json")
        except (ValueError, KeyError, TypeError):
            pass
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        raise ValueError("未找到当前场景的标定结果；请先在网页应用坐标轴，或使用 --result 指定 result.json")
    return max(existing, key=lambda path: path.stat().st_mtime)


def _print_result(result, path):
    print("\n标定结果: " + str(path))
    print("原点 O（原模型坐标）: " + np.array2string(np.asarray(result["origin_model"]), precision=8))
    for axis in "xyz":
        print("+%s（单位向量）: %s" % (axis.upper(), np.array2string(np.asarray(result["axes_model"][axis]), precision=8)))
    rmse = result["diagnostics"]["origin"]["rmse_px"]
    print("原点重投影 RMSE: %.4f 原图像素" % rmse if rmse is not None else "原点直接取自模型三维坐标。")
    print("R 的三列依次为 X/Y/Z；p_model = R @ p_axis + O")
    for note in result["diagnostics"]["warnings"]:
        print("说明: " + note)


def _solve(args):
    document = read_document(args.annotations, allow_spatial=True)
    dataset = _dataset(args, document, args.annotations)
    if document.get("mode") == "spatial":
        from .spatial import solve_spatial
        recorded = document.get("model_fingerprint")
        if recorded and recorded.get("sha256") != file_fingerprint(dataset.model)["sha256"]:
            raise ValueError("三维选点对应的 GS 模型与当前模型不同，不能直接复用这些空间坐标")
        if args.axis_length is not None:
            document["axis_length_model"] = args.axis_length
        result = solve_spatial(document, dataset)
    else:
        result = solve(document, dataset, axis_length=args.axis_length)
    output = project_path(args.out) if args.out else default_output(dataset, "calibration")
    result_path = save_result(result, document, dataset, output, width=args.width)
    _print_result(result, result_path)
    if args.render:
        sheet = verify(result, dataset, result_path.parent / "verification", count=args.views,
                       novel_count=args.novel_views, width=args.width, backend=args.backend, gpu=args.gpu,
                       rgb_only=args.rgb_only)
        print("验证图总览: " + str(sheet))
    return result_path


def build_parser():
    parser = argparse.ArgumentParser(description="在 GS 三维模型或多张 RGB 中标定原点和坐标轴，并渲染其他视角验证。")
    parser.add_argument("--debug", action="store_true", help="出错时显示 Python 堆栈")
    commands = parser.add_subparsers(dest="command", required=True)
    initialization = commands.add_parser("init", help="输入场景路径并保存本地配置，供后续命令使用")
    initialization.add_argument("dataset_path", nargs="?", help="场景根目录，相对项目根目录；也支持 --dataset")
    _data_options(initialization)
    initialization.add_argument("--python", help="后续启动使用的 Python 解释器，默认当前解释器")
    inspect = commands.add_parser("inspect", help="检查 RGB、COLMAP 相机及 GS 模型")
    _data_options(inspect)
    preparation = commands.add_parser("prepare", help="选取不同视角，生成像素网格图和空白标注模板")
    _data_options(preparation)
    preparation.add_argument("--out", help="默认 outputs/<数据名>/prepare")
    preparation.add_argument("--views", type=_integer_at_least(2), default=6)
    preparation.add_argument("--width", type=_integer_at_least(16), default=1600)
    preparation.add_argument("--image-names", nargs="+", help="手动指定原始 RGB 文件名，可代替自动选图")
    preparation.add_argument("--mode", choices=("directions", "endpoints"), default="directions")
    preparation.add_argument("--force", action="store_true", help="允许覆盖已有标注模板")
    browser = commands.add_parser("web", help="浏览器加载 GS 三维选点和 RGB 辅助标注；适用于无桌面 SSH 服务器",
                                  epilog="VS Code Remote SSH：在服务器运行 bash run.sh ssh，可同时启动服务并请求当前 VS Code 会话打开网页。")
    _data_options(browser)
    browser.add_argument("--annotations", help="RGB 标注 JSON，默认 outputs/<场景名>/prepare/annotations.json")
    browser.add_argument("--out", help="结果目录，默认 outputs/<数据名>/calibration")
    browser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    browser.add_argument("--port", type=_integer_at_least(1), default=18080, help="服务端口（默认 18080）")
    browser.add_argument("--open-browser", action="store_true", help="通过当前 VS Code 会话请求转发并打开网页；run.sh ssh 的默认行为")
    browser.add_argument("--width", type=_integer_at_least(16), default=1280, help="验证图宽度")
    browser.add_argument("--axis-length", type=float, help="显示轴长，单位为原模型单位")
    browser.add_argument("--spatial-file", help="三维选点 JSON，默认标注目录下的 axes_3d.json")
    _render_options(browser)
    annotation = commands.add_parser("annotate", help="在终端逐图输入像素坐标，每次输入后自动保存")
    _solve_options(annotation)
    annotation.add_argument("--solve", dest="solve_after", action="store_true", help="输入完成后立即求解；--render 也会求解")
    calibration = commands.add_parser("solve", help="从已填写的标注 JSON 求解并导出坐标系")
    _solve_options(calibration)
    rendering = commands.add_parser("render", help="用已有 result.json 重新渲染验证图")
    _data_options(rendering)
    rendering.add_argument("--result", help="标定结果 JSON，默认使用当前场景最新导出的结果")
    rendering.add_argument("--out", help="默认 result.json 同目录的 verification")
    rendering.add_argument("--axis-length", type=float, help="仅改变显示轴长（模型单位）")
    rendering.add_argument("--width", type=_integer_at_least(16), default=1280)
    _render_options(rendering)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            _initialize(args)
        elif args.command == "inspect":
            dataset = _dataset(args)
            print("数据: " + str(dataset.path))
            print("模型: " + str(dataset.model))
            print("相机: %d，来源 %s" % (len(dataset.cameras), dataset.camera_source))
            print("RGB: " + str(dataset.images))
            print("图像大小: " + str(sorted(set((c.width, c.height) for c in dataset.cameras))))
            for note in dataset.notes:
                print(note)
        elif args.command == "prepare":
            dataset = _dataset(args)
            output = project_path(args.out) if args.out else default_output(dataset, "prepare")
            path = prepare(dataset, output, count=args.views, width=args.width, names=args.image_names,
                           mode=args.mode, force=args.force)
            print("标注模板: " + str(path))
            print("RGB 总览: " + str(path.parent / "contact_sheet.jpg"))
            print("坐标图: " + str(path.parent / "grid"))
            print("下一步: ./run.sh web --annotations " + str(path))
        elif args.command == "web":
            from .web_server import AnnotationState, serve, vscode_browser_command
            if args.open_browser:
                vscode_browser_command()
            if not args.dataset and not args.annotations and not load_config().get("dataset") and sys.stdin.isatty():
                _initialize(args)
            annotations = _annotations_path(args)
            document = read_document(annotations) if annotations.is_file() else None
            dataset = _dataset(args, document, annotations)
            if document is None:
                prepare(dataset, annotations.parent)
                generated = annotations.parent / "annotations.json"
                if generated != annotations:
                    generated.replace(annotations)
            output = project_path(args.out) if args.out else default_output(dataset, "calibration")
            state = AnnotationState(annotations, dataset, output, width=args.width, views=args.views,
                                    novel_views=args.novel_views, backend=args.backend, gpu=args.gpu,
                                    rgb_only=args.rgb_only, axis_length=args.axis_length,
                                    spatial_file=project_path(args.spatial_file) if args.spatial_file else None)
            serve(state, host=args.host, port=args.port, open_browser=args.open_browser)
        elif args.command == "annotate":
            args.annotations = _annotations_path(args)
            completed = annotate(args.annotations)
            if completed and (args.solve_after or args.render):
                _solve(args)
        elif args.command == "solve":
            args.annotations = _annotations_path(args)
            _solve(args)
        elif args.command == "render":
            result_path = _result_path(args)
            result = validate_result(json.loads(result_path.read_text(encoding="utf-8")))
            dataset = _dataset(args, result, result_path)
            sheet = verify(result, dataset, project_path(args.out) if args.out else result_path.parent / "verification", count=args.views,
                           novel_count=args.novel_views, width=args.width, backend=args.backend, gpu=args.gpu,
                           rgb_only=args.rgb_only, axis_length=args.axis_length)
            print("验证图总览: " + str(sheet))
    except (ValueError, RuntimeError, OSError, ImportError, EOFError) as error:
        if args.debug:
            raise
        parser.exit(2, "错误: %s\n" % error)
