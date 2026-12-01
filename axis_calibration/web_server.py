"""Loopback-only annotation UI, served with Python's standard HTTP library."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import errno
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import traceback
from urllib.parse import unquote, urlsplit
import uuid

from PIL import Image

from .dataset import camera_fingerprint, file_fingerprint
from .solver import parse_observations, read_document, solve, validate_result
from .workflow import RESAMPLE, save_result, verify, write_json
from .spatial import SpatialSelection, solve_spatial, spatial_signature
from .model_viewer import ModelViewer

STATIC = Path(__file__).parent / "web_ui" / "dist"


class RequestError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def signature(document):
    values = {"mode": document.get("mode", "directions"), "views": [
        {key: view.get(key) for key in ("image", "image_size", "origin", "x", "y", "z")}
        for view in document["views"]]}
    payload = json.dumps(values, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def check_point(point, label):
    if (not isinstance(point, list) or len(point) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in point)):
        raise RequestError(label + " 需要两个有限数字 [u,v]")


class AnnotationState:
    def __init__(self, annotations, dataset, output, width=1280, views=6, novel_views=3,
                 backend="auto", gpu="auto", rgb_only=False, axis_length=None, spatial_file=None):
        self.annotations = Path(annotations).resolve()
        self.dataset = dataset
        self.output = Path(output).resolve()
        self.options = dict(width=width, count=views, novel_count=novel_views,
                            backend=backend, gpu=gpu, rgb_only=rgb_only)
        self.axis_length = axis_length
        self.spatial = SpatialSelection(dataset, spatial_file or self.annotations.parent / "axes_3d.json", axis_length)
        self.viewer = ModelViewer(dataset, backend, gpu, self.spatial.model_fingerprint)
        self.lock = threading.RLock()
        self.document = read_document(self.annotations)
        self.revision = 0
        self.backup = None
        self.disk_digest = hashlib.sha256(self.annotations.read_bytes()).hexdigest()
        self.image_cache = {}
        self.runs = {}
        self.last_result = None
        self.worker = None
        self.job = {"status": "idle", "message": "可在三维模型中选择原点和参考方向，再保存并验证。"}
        self.saved_at = None
        self._validate_initial()
        self._load_last_result()

    def _validate_initial(self):
        names = []
        for view in self.document["views"]:
            name = view.get("image")
            if name not in self.dataset.by_name or name in names:
                raise RequestError("标注文件包含未知或重复图像: " + str(name))
            names.append(name)
            camera = self.dataset.by_name[name]
            view.setdefault("image_size", [camera.width, camera.height])
            size = view["image_size"]
            if (not isinstance(size, list) or len(size) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) or not 16 <= v <= 12000 for v in size)):
                raise RequestError(name + ": image_size 需要有效的整数图像大小")
        if not names:
            raise RequestError("没有可标注的图像，请先运行 prepare")

    def _draft(self, payload):
        mode = payload.get("mode", self.document.get("mode", "directions"))
        if mode not in ("directions", "endpoints"):
            raise RequestError("未知的标定模式")
        views = payload.get("views")
        if not isinstance(views, list) or len(views) != len(self.document["views"]):
            raise RequestError("视图数量已变更，请刷新页面", 409)
        document = copy.deepcopy(self.document)
        document["mode"] = mode
        for old, new, target in zip(self.document["views"], views, document["views"]):
            if not isinstance(new, dict) or new.get("image") != old["image"] or new.get("image_size") != old["image_size"]:
                raise RequestError("不能修改图像名称或坐标尺寸，请刷新页面", 409)
            for key in ("origin", "x", "y", "z"):
                value = new.get(key)
                if value is not None:
                    label = old["image"] + ": " + key
                    if isinstance(value, dict):
                        if key == "origin" or mode == "endpoints" or set(value) != {"start", "end"}:
                            raise RequestError("平行边只适用于方向标定中的 X/Y/Z")
                        check_point(value["start"], label + ".start")
                        check_point(value["end"], label + ".end")
                        if math.hypot(value["end"][0]-value["start"][0], value["end"][1]-value["start"][1]) < 1:
                            raise RequestError("平行边的起点和终点过近")
                    else:
                        check_point(value, label)
                        if key == "origin":
                            w, h = old["image_size"]
                            if not (-.5 <= value[0] <= w-.5 and -.5 <= value[1] <= h-.5):
                                raise RequestError("原点位于画外，请检查坐标")
                target[key] = copy.deepcopy(value)
        return document

    def _check_disk(self):
        digest = hashlib.sha256(self.annotations.read_bytes()).hexdigest()
        if digest != self.disk_digest:
            raise RequestError("标注文件被其他进程修改。请先停止原来的终端标注命令，再重启浏览器服务；页面上的未保存标注可先导出。", 409)

    def public_state(self):
        with self.lock:
            return {"scene": self.dataset.path.name, "document": copy.deepcopy(self.document),
                    "revision": self.revision, "saved_at": self.saved_at,
                    "job": copy.deepcopy(self.job), "result": self._result_with_staleness(),
                    "cameras": [{"image": c.name, "width": c.width, "height": c.height}
                                for c in self.dataset.cameras]}

    def save(self, payload):
        with self.lock:
            self._check_disk()
            if payload.get("revision") != self.revision:
                raise RequestError("标注已在另一页面改变，请先导出未保存的标注，再刷新页面。", 409)
            document = self._draft(payload)
            if self.backup is None:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                self.backup = self.annotations.with_name(self.annotations.stem + ".before_web_" + stamp + "_" + uuid.uuid4().hex[:4] + ".json")
                shutil.copy2(str(self.annotations), str(self.backup))
            write_json(self.annotations, document)
            self.document = document
            self.disk_digest = hashlib.sha256(self.annotations.read_bytes()).hexdigest()
            self.revision += 1
            self.saved_at = datetime.now(timezone.utc).isoformat()
            return {"revision": self.revision, "saved_at": self.saved_at}

    def add_view(self, payload):
        with self.lock:
            self._check_disk()
            if payload.get("revision") != self.revision:
                raise RequestError("标注已改变，请刷新后添加视角", 409)
            name = payload.get("image")
            if name not in self.dataset.by_name:
                raise RequestError("未知的图像")
            for index, view in enumerate(self.document["views"]):
                if view["image"] == name:
                    return {"index": index, **self.public_state()}
            camera = self.dataset.by_name[name].resized(self.document["views"][0]["image_size"][0])
            document = copy.deepcopy(self.document)
            document["views"].append({"image": name, "image_size": [camera.width, camera.height],
                                      "origin": None, "x": None, "y": None, "z": None})
            if self.backup is None:
                self.backup = self.annotations.with_name(self.annotations.stem + ".before_web_" + uuid.uuid4().hex[:8] + ".json")
                shutil.copy2(str(self.annotations), str(self.backup))
            write_json(self.annotations, document)
            self.document = document
            self.disk_digest = hashlib.sha256(self.annotations.read_bytes()).hexdigest()
            self.revision += 1
            self.saved_at = datetime.now(timezone.utc).isoformat()
            return {"index": len(document["views"])-1, **self.public_state()}

    def image(self, index):
        with self.lock:
            if not 0 <= index < len(self.document["views"]):
                raise RequestError("图像不存在", 404)
            if index in self.image_cache:
                return self.image_cache[index]
            view = copy.deepcopy(self.document["views"][index])
        with Image.open(self.dataset.image_path(view["image"])) as source:
            image = source.convert("RGB").resize(tuple(view["image_size"]), RESAMPLE)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        value = buffer.getvalue()
        with self.lock:
            self.image_cache[index] = value
        return value

    def _result_with_staleness(self):
        if self.last_result is None:
            return None
        value = copy.deepcopy(self.last_result)
        current = spatial_signature(self.spatial.document) if value["data"].get("mode") == "spatial" else signature(self.document)
        value["stale"] = value["annotation_signature"] != current
        return value

    def model_state(self):
        return {**self.spatial.public(), "scene": self.viewer.scene_info()}

    def render_model(self, payload):
        with self.lock:
            if self.job["status"] == "running":
                raise RequestError("正在生成验证图，三维视图会在任务完成后恢复", 409)
        return self.viewer.render(payload)

    def pick_model(self, payload):
        key = payload.get("key")
        if key not in ("origin", "x", "y", "z"):
            raise RequestError("请选择原点或 X/Y/Z 参考点")
        if payload.get("revision") != self.spatial.revision:
            raise RequestError("三维标注已更新，请刷新后继续", 409)
        point, source = self.viewer.pick(payload)
        return self.spatial.set_pick(key, point, source, payload.get("revision"))

    def start_spatial_job(self, payload):
        with self.lock:
            if self.job["status"] == "running":
                raise RequestError("已有求解任务正在运行", 409)
            if payload.get("revision") != self.spatial.revision:
                raise RequestError("三维标注已更新，请刷新后继续", 409)
            render = payload.get("render", True)
            if not isinstance(render, bool):
                raise RequestError("render 必须是布尔值")
            with self.spatial.lock:
                snapshot = copy.deepcopy(self.spatial.document)
            if file_fingerprint(self.dataset.model)["sha256"] != self.spatial.model_fingerprint["sha256"]:
                raise RequestError("GS 模型已改变，请重启服务后重新选点")
            solve_spatial(snapshot, self.dataset)
            run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]
            self.runs[run_id] = self.output / "web_runs" / run_id
            self.job = {"status": "running", "message": "正在建立三维坐标轴并导出变换…",
                        "run": run_id, "completed": 0, "total": 0}
            self.worker = threading.Thread(target=self._run, args=(run_id, snapshot, render, True), daemon=True)
            self.worker.start()
            return copy.deepcopy(self.job)

    def _publish_result(self, run_id, result, annotation_signature):
        folder = self.runs[run_id]
        prefix = "/results/" + run_id + "/"
        files = {name: prefix + name for name in ("result.json", "transforms.npz", "axes.ply", "report.txt", "selection_3d.json",
                                                   "input_checks/contact_sheet.jpg") if (folder / name).is_file()}
        rendered = []
        manifest = folder / "verification/manifest.json"
        if manifest.is_file():
            for view in json.loads(manifest.read_text(encoding="utf-8"))["views"]:
                rendered.append({"image": view["camera"]["img_name"], "kind": view["kind"],
                                 "files": {key: prefix + "verification/" + name for key, name in view["files"].items()}})
            files["verification/contact_sheet.jpg"] = prefix + "verification/contact_sheet.jpg"
        self.last_result = {"run": run_id, "annotation_signature": annotation_signature,
                            "data": result, "files": files, "views": rendered,
                            "directory": str(folder)}
        try:
            write_json(self.output / "latest_web_result.json", {"run": run_id, "annotation_signature": annotation_signature})
        except OSError as error:
            print("结果文件已生成，但未能更新历史结果索引: " + str(error), flush=True)

    def _load_last_result(self):
        try:
            pointer = json.loads((self.output / "latest_web_result.json").read_text(encoding="utf-8"))
            run_id = pointer["run"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
                return
            folder = self.output / "web_runs" / run_id
            result = validate_result(json.loads((folder / "result.json").read_text(encoding="utf-8")))
            if result.get("camera_fingerprint") != camera_fingerprint(self.dataset.cameras):
                return
            if result.get("model_fingerprint", {}).get("sha256") != file_fingerprint(self.dataset.model)["sha256"]:
                return
            self.runs[run_id] = folder
            self._publish_result(run_id, result, pointer["annotation_signature"])
        except (OSError, ValueError, KeyError):
            pass

    def start_job(self, payload):
        with self.lock:
            self._check_disk()
            if payload.get("revision") != self.revision:
                raise RequestError("请先保存最新标注", 409)
            if self.job["status"] == "running":
                raise RequestError("已有求解任务正在运行", 409)
            render = payload.get("render", True)
            if not isinstance(render, bool):
                raise RequestError("render 必须是布尔值")
            snapshot = copy.deepcopy(self.document)
            parse_observations(snapshot, self.dataset)
            run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]
            self.runs[run_id] = self.output / "web_runs" / run_id
            self.job = {"status": "running", "message": "正在求解原点和正交坐标轴…", "run": run_id,
                        "completed": 0, "total": 0}
            self.worker = threading.Thread(target=self._run, args=(run_id, snapshot, render), daemon=True)
            self.worker.start()
            return copy.deepcopy(self.job)

    def _run(self, run_id, document, render, spatial=False):
        result = None
        folder = self.runs[run_id]
        digest = spatial_signature(document) if spatial else signature(document)
        try:
            result = solve_spatial(document, self.dataset) if spatial else solve(document, self.dataset, axis_length=self.axis_length)
            save_result(result, document, self.dataset, folder, width=self.options["width"])
            if render:
                with self.lock:
                    self.job["message"] = "坐标已求解，正在加载模型并生成其他视角…"
                def progress(index, total, name):
                    with self.lock:
                        self.job.update(message="正在生成验证图 %d / %d · %s" % (index, total, name),
                                        completed=index-1, total=total)
                verify(result, self.dataset, folder / "verification", progress=progress, **self.options)
            with self.lock:
                self._publish_result(run_id, result, digest)
                self.job.update(status="complete", message="标定和验证图已生成。" if render else "坐标系已求解，可查看回投影图。",
                                completed=self.job.get("total", 0))
        except Exception as error:
            traceback.print_exc()
            with self.lock:
                partial = result is not None and (folder / "result.json").is_file()
                if partial:
                    self._publish_result(run_id, result, digest)
                self.job.update(status="partial" if partial else "error",
                                message=("坐标已求解，但验证图生成失败：" if partial else "求解失败：") + str(error))

    def artifact(self, run_id, relative):
        with self.lock:
            folder = self.runs.get(run_id)
            if folder is None:
                raise RequestError("结果不存在", 404)
            path = (folder / relative).resolve()
            try:
                path.relative_to(folder.resolve())
            except ValueError:
                raise RequestError("无效的文件路径", 404)
            if not path.is_file():
                raise RequestError("文件不存在", 404)
            return path


class Handler(BaseHTTPRequestHandler):
    server_version = "AxisCalibration/1"

    def log_message(self, fmt, *args):
        if args and str(args[1] if len(args) > 1 else "") not in ("200", "204"):
            super().log_message(fmt, *args)

    def _guard_host(self):
        hostname = urlsplit("http://" + self.headers.get("Host", "")).hostname
        if hostname not in ("localhost", "127.0.0.1", "::1"):
            raise RequestError("请通过 SSH 端口转发后的 localhost 地址访问", 403)

    def _send(self, data, content_type, status=200, cache=False, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, max-age=3600" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        for name, value in (headers or {}).items():
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, value, status=200):
        self._send(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                   "application/json; charset=utf-8", status)

    def _file(self, path):
        content_type = "text/javascript" if path.suffix in (".js", ".mjs") else mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self._send(path.read_bytes(), content_type)

    def do_GET(self):
        try:
            self._guard_host()
            path = unquote(urlsplit(self.path).path)
            state = self.server.state
            if path == "/api/state":
                self._json(state.public_state())
            elif path == "/api/model/state":
                self._json(state.model_state())
            elif re.fullmatch(r"/api/image/\d+", path):
                self._send(state.image(int(path.rsplit("/", 1)[1])), "image/png", cache=True)
            elif path.startswith("/results/"):
                parts = path.split("/", 3)
                if len(parts) != 4:
                    raise RequestError("结果不存在", 404)
                self._file(state.artifact(parts[2], parts[3]))
            elif path in ("/", "/model", "/model.html"):
                self._file(STATIC / "model.html")
            elif path == "/photos":
                self._file(STATIC / "index.html")
            elif path in ("/index.html", "/app.js", "/model.js", "/style.css", "/geometry.mjs", "/model_math.mjs"):
                self._file(STATIC / path[1:])
            elif path == "/favicon.ico":
                self._send(b"", "image/x-icon", status=204)
            else:
                raise RequestError("页面不存在", 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, OSError, IndexError, RuntimeError) as error:
            self._json({"error": str(error)}, getattr(error, "status", 400))

    def do_POST(self):
        try:
            self._guard_host()
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                raise RequestError("请求来源不匹配", 403)
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
                raise RequestError("请求需要 application/json", 415)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2 * 1024 * 1024:
                raise RequestError("请求大小无效", 413)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise RequestError("请求需要 JSON 对象")
            route = urlsplit(self.path).path
            if route == "/api/annotations":
                self._json(self.server.state.save(payload))
            elif route == "/api/solve":
                self._json(self.server.state.start_job(payload), 202)
            elif route == "/api/add-view":
                self._json(self.server.state.add_view(payload))
            elif route == "/api/model/render":
                image, frame_id, camera, elapsed = self.server.state.render_model(payload)
                self._send(image, "image/jpeg", headers={
                    "X-Frame-Id": frame_id, "X-Frame-Camera": json.dumps(camera, separators=(",", ":")),
                    "X-Render-Ms": "%.1f" % elapsed})
            elif route == "/api/model/pick":
                self._json(self.server.state.pick_model(payload))
            elif route == "/api/model/selection":
                self._json(self.server.state.spatial.update(payload))
            elif route == "/api/model/solve":
                self._json(self.server.state.start_spatial_job(payload), 202)
            else:
                raise RequestError("接口不存在", 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
            self._json({"error": str(error)}, getattr(error, "status", 400))


def create_server(state, host="127.0.0.1", port=18080):
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("标注服务只绑定本机，请使用 SSH 或 VS Code 端口转发")
    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        alternative = port+1 if port < 65535 else 18080
        raise ValueError(
            "端口 %d 已被占用。\n"
            "若已有本项目服务，直接打开 http://127.0.0.1:%d 即可。\n"
            "需要重启时，先在旧服务终端按 Ctrl+C，待退出后再运行 ./run.sh web。\n"
            "也可改用 ./run.sh web --port %d，并同步转发端口 %d。"
            % (port, port, alternative, alternative)) from error
    server.state = state
    return server


def vscode_browser_command():
    command = shutil.which("code")
    hook = os.environ.get("VSCODE_IPC_HOOK_CLI")
    if not hook or not command:
        raise ValueError("请在 VS Code Remote SSH 的服务器终端运行 bash run.sh ssh；普通终端请使用 bash run.sh web")
    if os.name != "nt" and not Path(hook).is_socket():
        raise ValueError("当前终端的 VS Code 连接已失效；请在已连接的 VS Code 窗口新建终端后运行 bash run.sh ssh")
    return command


def open_vscode_browser(url):
    """Request the client opener; its return code does not prove browser access."""
    try:
        completed = subprocess.run([vscode_browser_command(), "--openExternal", url], check=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
        if completed.stderr:
            # The remote CLI can report IPC errors while still returning zero.
            print("VS Code 打开请求返回错误或提示，请从“端口 / Ports”面板打开本服务。", flush=True)
            return False
    except (ValueError, OSError, subprocess.SubprocessError):
        print("VS Code 打开请求未完成，请在“端口 / Ports”面板转发本服务端口并打开。", flush=True)
        return False
    print("已向当前 VS Code 会话发送打开请求；浏览器实际地址以“端口 / Ports”面板为准。", flush=True)
    return True


def serve(state, host="127.0.0.1", port=18080, open_browser=False):
    if open_browser:
        vscode_browser_command()
    with create_server(state, host, port) as server:
        port = server.server_address[1]
        url = "http://127.0.0.1:%d" % port
        print("GS 三维标注服务已启动（服务器本机）: " + url, flush=True)
        print("远程浏览器：VS Code“端口 / Ports”面板 → %d → 在浏览器中打开，以面板本地地址为准。" % port, flush=True)
        print("保持此终端运行；Ctrl+C 停止服务。高级功能和排错见 README 最下方。", flush=True)
        if open_browser:
            threading.Thread(target=open_vscode_browser, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n标注已自动保存，服务已停止。", flush=True)
