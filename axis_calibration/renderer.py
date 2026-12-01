"""Lazy CUDA rendering of standard Graphdeco GS PLYs, without importing a repo."""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image


def configure_gpu(gpu="auto"):
    if gpu != "auto":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        return str(gpu)
    # An explicit mask from the caller takes precedence over automatic selection.
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=8)
        devices = []
        for row in csv.reader(completed.stdout.splitlines()):
            if len(row) == 3:
                devices.append((int(row[1].strip()), -int(row[2].strip()), row[0].strip()))
        if devices:
            selected = max(devices)
            os.environ["CUDA_VISIBLE_DEVICES"] = selected[2]
            print("GPU: %s，空闲显存 %.1f GiB" % (selected[2], selected[0] / 1024), flush=True)
            return selected[2]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def native_projection(camera, near=.01, far=1000.):
    """Column-vector projection; CUDA ndc2Pix uses ((ndc+1)*size-1)/2."""
    matrix = np.zeros((4, 4), dtype=np.float32)
    matrix[0, 0] = 2 * camera.K[0, 0] / camera.width
    matrix[1, 1] = 2 * camera.K[1, 1] / camera.height
    matrix[0, 2] = 2 * (camera.K[0, 2] + .5) / camera.width - 1
    matrix[1, 2] = 2 * (camera.K[1, 2] + .5) / camera.height - 1
    matrix[2, 2] = far / (far - near)
    matrix[2, 3] = -far * near / (far - near)
    matrix[3, 2] = 1.
    return matrix


class GaussianRenderer:
    def __init__(self, model_path, backend="auto", gpu="auto"):
        configure_gpu(gpu)
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("GS 渲染需要 PyTorch/CUDA；请用 ./run.sh 或训练 GS 的 Python 环境运行") from error
        if not torch.cuda.is_available():
            raise RuntimeError("GS 新视角渲染需要 CUDA。可用 --rgb-only 先在其他原始 RGB 上验证轴。")
        self.torch = torch
        self.device = torch.device("cuda:0")
        if backend == "auto":
            backend = "native"
        self.backend = backend
        if backend == "native":
            try:
                from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
            except ImportError as error:
                raise RuntimeError("当前 Python 没有可用的 diff_gaussian_rasterization；请用 ./run.sh 或训练时的环境") from error
            self.Settings = GaussianRasterizationSettings
            self.Rasterizer = GaussianRasterizer
        else:
            raise ValueError("未知 GS 渲染后端: " + str(backend))
        self._load_ply(model_path)
        print("GS: %s，%d Gaussians，SH degree %d" % (self.backend, len(self.xyz), self.degree), flush=True)

    def _load_ply(self, path):
        from plyfile import PlyData
        torch = self.torch
        vertex = PlyData.read(str(Path(path)))["vertex"]
        names = set(vertex.data.dtype.names)

        def columns(keys):
            if any(key not in names for key in keys):
                raise ValueError("PLY 不是标准 3DGS，缺少属性: " + ", ".join(key for key in keys if key not in names))
            values = np.column_stack([vertex[key] for key in keys]).astype(np.float32)
            if not np.isfinite(values).all():
                raise ValueError("GS PLY 存在非有限属性")
            return values

        def tensor(values):
            return torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float32, device=self.device)

        xyz = columns(list("xyz"))
        if not len(xyz):
            raise ValueError("GS PLY 中没有高斯点")
        dc = columns(["f_dc_%d" % i for i in range(3)])[:, None, :]
        rest_names = sorted([key for key in names if key.startswith("f_rest_")], key=lambda key: int(key[7:]))
        coefficients = 1 + len(rest_names) // 3
        self.degree = int(round(math.sqrt(coefficients) - 1))
        if len(rest_names) % 3 or (self.degree + 1) ** 2 != coefficients or not 0 <= self.degree <= 3:
            raise ValueError("当前支持 SH degree 0..3 的标准 3DGS PLY")
        if rest_names:
            rest = columns(rest_names).reshape(len(xyz), 3, -1).transpose(0, 2, 1)
            features = np.concatenate([dc, rest], axis=1)
        else:
            features = dc
        log_scales = columns(["scale_%d" % i for i in range(3)])
        quaternions = columns(["rot_%d" % i for i in range(4)])
        if np.any(np.linalg.norm(quaternions, axis=1) < 1e-10):
            raise ValueError("GS 中存在零旋转四元数")
        self.xyz = tensor(xyz)
        self.shs = tensor(features)
        # Masked datasets often learn nearly opaque black background Gaussians.
        # Exclude those from the default *picking depth*, while keeping their
        # normal opacity/occlusion and leaving the rendered GS RGB unchanged.
        self.foreground_mask = ((self.shs[:, 0, :] * .28209479177387814 + .5).max(dim=1)[0] > .025).float()
        self.scales = torch.exp(tensor(log_scales))
        if not bool(torch.isfinite(self.scales).all()):
            raise ValueError("GS 高斯尺度溢出")
        self.quaternions = torch.nn.functional.normalize(tensor(quaternions), dim=1)
        self.opacity = torch.sigmoid(tensor(columns(["opacity"])))

    def render(self, camera, white_background=False, with_depth=False, foreground_depth=False,
               inspection_opacity=None):
        if inspection_opacity is not None:
            if (isinstance(inspection_opacity, bool)
                    or not isinstance(inspection_opacity, (int, float))
                    or not math.isfinite(inspection_opacity) or not .01 <= inspection_opacity <= 1.):
                raise ValueError("检查视图的不透明度需在 0.01–1 之间")
        torch = self.torch
        with torch.no_grad():
            # Inspection changes the displayed RGB only. Hide the learned black
            # background and lower foreground splat opacity to expose rear layers.
            # Canonical depth/occlusion below always uses the original opacity.
            display_opacity = self.opacity
            if inspection_opacity is not None:
                display_opacity = self.opacity * self.foreground_mask[:, None] * inspection_opacity
            background = torch.full((3,), float(white_background), dtype=torch.float32, device=self.device)
            view = torch.as_tensor(camera.world_to_camera, dtype=torch.float32, device=self.device)
            if self.backend == "native":
                projection = torch.as_tensor(native_projection(camera), device=self.device)
                kwargs = dict(image_height=camera.height, image_width=camera.width,
                              tanfovx=camera.width / (2 * camera.K[0, 0]),
                              tanfovy=camera.height / (2 * camera.K[1, 1]),
                              bg=background, scale_modifier=1., viewmatrix=view.T.contiguous(),
                              projmatrix=(view.T @ projection.T).contiguous(),
                              sh_degree=self.degree,
                              campos=torch.as_tensor(camera.center, dtype=torch.float32, device=self.device),
                              prefiltered=False, debug=False)
                if "antialiasing" in self.Settings._fields:
                    kwargs["antialiasing"] = False
                settings = self.Settings(**kwargs)
                output = self.Rasterizer(raster_settings=settings)(
                    means3D=self.xyz, means2D=torch.zeros_like(self.xyz), shs=self.shs,
                    colors_precomp=None, opacities=display_opacity, scales=self.scales,
                    rotations=self.quaternions, cov3D_precomp=None)
                pixels = output[0].permute(1, 2, 0)
                attributes = None
                if with_depth:
                    # Render unnormalized alpha-weighted [Z, Z^2, 1]. The native
                    # inverse-depth channel has different normalization semantics.
                    rotation = torch.as_tensor(camera.rotation, dtype=torch.float32, device=self.device)
                    center = torch.as_tensor(camera.center, dtype=torch.float32, device=self.device)
                    z = ((self.xyz - center) @ rotation)[:, 2]
                    mask = self.foreground_mask if foreground_depth else torch.ones_like(z)
                    values = torch.stack((z*mask, z*z*mask, mask), dim=1).contiguous()
                    depth_settings = settings._replace(bg=torch.zeros(3, device=self.device))
                    channels = self.Rasterizer(raster_settings=depth_settings)(
                        means3D=self.xyz, means2D=torch.zeros_like(self.xyz), shs=None,
                        colors_precomp=values, opacities=self.opacity, scales=self.scales,
                        rotations=self.quaternions, cov3D_precomp=None)[0]
                    if not bool(torch.isfinite(channels).all()):
                        raise RuntimeError("GS 深度渲染产生非有限数值")
                    attributes = channels.cpu().numpy()
            if not bool(torch.isfinite(pixels).all()):
                raise RuntimeError("GS 渲染产生非有限 RGB")
            array = (pixels.clamp(0, 1).cpu().numpy() * 255 + .5).astype(np.uint8)
        image = Image.fromarray(array, mode="RGB")
        return (image, attributes) if with_depth else image
