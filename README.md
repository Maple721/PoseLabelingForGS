# PoseLabelingForGS

在 3D Gaussian Splatting（3DGS）模型中标定原点和 XYZ 轴，导出模型与标定世界坐标之间的变换，并渲染其他视角供复核。

## 快速开始

项目、数据和渲染环境都在服务器上，自己的电脑只用浏览器。先通过 **VS Code Remote SSH** 连接服务器，打开本项目；下面的命令均在**服务器的项目根目录**执行。服务器需要已配置好的 GS Python/CUDA 环境，安装说明见文末。

**1. 指定数据集路径（首次使用或切换场景时执行）**

```bash
bash run.sh init data/example_scene
```

将路径替换成自己的场景根目录，也支持仓库外的绝对路径。配置保存在本机的 `axis-tool.local.json`，后续启动会自动读取。

**2. 普通启动**

```bash
bash run.sh web
```

适用于浏览器与服务在同一台机器上，或已经建立端口转发的情况。

**3. VS Code Remote SSH 启动（推荐你的电脑远程访问时使用）**

```bash
bash run.sh ssh
```

此命令会先启动服务，再请求**当前已登录的 VS Code 会话**转发并打开网页。仍然在服务器终端运行，无需在自己的电脑安装环境、下载脚本或另开 SSH 登录。

**`web` 和 `ssh` 二选一，不必都启动。** 保持启动终端运行，`Ctrl+C` 停止服务。默认服务器端口为 `18080`；如果没有自动打开，在 VS Code 底部 **端口 / Ports** 面板添加 `18080`，点击该行的“在浏览器中打开”。**浏览器地址以 Ports 面板显示的本地地址为准。**

## 数据目录

提供给 `init` 的路径应包含以下内容：

```text
data/example_scene/
├── images/                         # 重建时使用的 RGB
├── sparse/0/
│   ├── cameras.bin                 # 也支持 .txt
│   └── images.bin                  # 也支持 .txt
└── output_3dgs/
    └── point_cloud/iteration_30000/
        └── point_cloud.ply         # 标准 Graphdeco GS 模型
```

自动选择迭代编号最大的模型；相机也可来自 `output_3dgs/cameras.json`。不同目录布局的配置方法见文末。

## 标注与导出

1. 在三维视图中选择原点 O，再选择 X 方向点和 Y 平面参考点；工具建立右手正交坐标系。
2. 拖动 XYZ 滑条微调位置，参考移动箭头、其他视角和半透明检查确认原点。
3. 点击 **应用坐标轴并验证**，查看带轴的其他视角图。
4. 下载 **坐标系 JSON（`result.json`）**；需要 NumPy 数据时同时下载 `transforms.npz`。

选点自动保存在 `outputs/<场景名>/prepare/axes_3d.json`，重启后会恢复。每次应用的结果保存在 `outputs/<场景名>/calibration/web_runs/<批次>/`。

- `T_axis_from_model`：GS 模型坐标 → 标定世界坐标。
- `T_model_from_axis`：标定世界坐标 → GS 模型坐标。

坐标单位沿用原模型；本工具不自动标定米 / 厘米尺度。模型 PLY 保持原样。

## 高级与辅助功能

以下内容按需展开，日常使用只需上面的三个命令。

<details>
<summary>环境安装与完整数据要求</summary>

基础功能需要 Python 3.7+、NumPy、SciPy、Pillow 和 plyfile。激活所选环境后安装：

```bash
python -m pip install -r requirements.txt
```

三维视图和 GS 渲染还需要 NVIDIA GPU、可用的 PyTorch/CUDA 和 `diff_gaussian_rasterization`，可复用训练模型的环境。新建环境参考 [Graphdeco 官方安装说明](https://github.com/graphdeco-inria/gaussian-splatting#setup)。

```bash
python -c "import torch, diff_gaussian_rasterization; print(torch.cuda.is_available())"
```

最后应输出 `True`。本工具不自动安装或修改 CUDA 环境。

只使用 RGB 多视图求解及 RGB 验证时，可以单独创建 CPU 环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

客户端不需要 Python、Node.js、CUDA 或模型文件。静态前端无需构建。

数据要求：

- 默认查找 `images/`、`sparse/0/`（也支持 `sparse/`）及 `output_3dgs/`。
- 模型可位于 `point_cloud/iteration_*/point_cloud.ply`，或模型目录内直接保存 `point_cloud.ply`。
- 相机支持 COLMAP `PINHOLE` 和 `SIMPLE_PINHOLE`；有畸变时先去畸变，RGB 与相机内参须对应。
- 无 COLMAP 时可读取模型目录的 `cameras.json`。两种相机记录同时存在时会核对同名位姿。
- 不要求 `points3D.bin`。PLY 需要 Graphdeco 的位置、SH 颜色、不透明度、尺度和旋转属性，支持 SH degree 0–3。
- PLY、RGB 和相机须来自同一重建坐标系；本工具不重训、居中、归一化或缩放模型。

</details>

<details>
<summary>自定义路径、Python、端口与其他启动参数</summary>

旧的 `init --dataset` 写法继续支持。目录不符合默认布局时：

```bash
bash run.sh init --dataset data/example_scene --model data/example_scene/trained_model --images rgb
bash run.sh init data/example_scene --python path/to/gs-env/bin/python
bash run.sh inspect
```

`axis-tool.example.json` 提供配置格式示例；`model: null` 表示自动寻找最高迭代。

| 参数 / 配置 | 相对路径基准 |
| --- | --- |
| `--dataset`、`--model` | 项目根目录 |
| `--images` | 场景根目录 |
| `--annotations`、`--result`、`--out`、`--spatial-file` | 项目根目录 |
| 已导出 JSON 记录的相对数据路径 | 该 JSON 所在目录 |

读取标注或结果时，显式参数优先，其次采用文件记录的路径，再采用匹配场景的本地配置。切换场景不会继承另一场景的模型或 RGB 目录。

启动器依次选择 `AXIS_TOOL_PYTHON`、本地配置中的 `python`、项目内 `.venv/bin/python`、`PATH` 中的 `python3` / `python`：

```bash
AXIS_TOOL_PYTHON=path/to/gs-env/bin/python bash run.sh inspect
```

临时覆盖配置、使用其他端口或输出路径：

```bash
bash run.sh ssh --dataset data/another_scene --port 18081
bash run.sh web --spatial-file outputs/custom/axes_3d.json --out outputs/custom/results
bash run.sh web --help
```

自定义端口需在 Ports 面板转发对应的服务器端口。首次没有配置时，`web` / `ssh` 会在交互终端提示输入数据路径；非交互终端应先 `init` 或显式传入 `--dataset`。

`data/`、`outputs/`、本地配置和虚拟环境已被 Git 忽略。生成的标注 / 结果可能记录本机路径，分享时按需调整。

</details>

<details>
<summary>三维选点、滑条与参考中心的操作细节</summary>

- 左键拖动旋转；右键 / Shift 拖动平移；滚轮缩放。支持正视、侧视、俯视和斜视。
- 默认保留 X 方向，将 Y 正交化，以 `X × Y = Z` 推导 Z；可切换主轴 / 参考轴、反向或增加第三轴校验点。
- 滑条拖动即时预览、松手保存，一次拖动可一次撤销；缩小“范围 ±”可精调，“整机范围”可粗调，也支持数值输入及沿视线移动。
- 彩色虚线箭头表示**原模型** XYZ 正负移动方向；悬停滑条会突出对应方向。
- 点保存在真实模型三维坐标中；缩放移动的是相机。屏幕重叠的点深度可能不同，可查看位置面板并切换视角。
- GS 没有唯一网格表面，拾取使用可见性加权深度；玻璃、多层或漂浮区域可能需要手动调整。深色部件可开启“允许近黑表面”。
- 半透明只改变显示；新选点时切回“实体选点”。参考中心 C 和参考框来自前景高斯统计，不是精确质心或内部几何判定。
- 修改原点会保留其他参考点的位置并重新计算方向；选点修改后需重新应用坐标轴。

</details>

<details>
<summary>RGB 多视图、终端标定与离线验证</summary>

网页顶部“RGB 辅助标注”进入 `/photos`。无 CUDA 时：

```bash
bash run.sh web --rgb-only
# 浏览器访问转发地址下的 /photos
```

`--rgb-only` 只将验证改为原始 RGB 投影；三维页面仍需 CUDA。

终端流程：

```bash
bash run.sh prepare
bash run.sh annotate --render --rgb-only
# 或标注完成后单独求解：
bash run.sh solve --render --rgb-only
```

`prepare` 默认生成 6 个视角的网格图、RGB 和 `annotations.json`，保存在 `outputs/<场景名>/prepare/`；已有标注不会被静默覆盖。

各图原点须对应同一物理点。默认 `directions` 模式下，轴点只表示正方向，也可输入 `u1,v1;u2,v2` 标记有方向的平行边。推荐使用 3–4 张视角差明显的图，并至少约束两根轴。坐标按单张图的 `image_size` 输入，u 向右、v 向下，左上角像素中心为 `(0,0)`。Enter 保留，`-` 清空，`s` 跳过，`q` 保存退出。

```bash
bash run.sh prepare --image-names 0001.jpg 0008.jpg 0016.jpg --out outputs/custom_views
bash run.sh annotate --annotations outputs/custom_views/annotations.json --render --rgb-only
# 各图标记同一物理端点时：
bash run.sh prepare --mode endpoints --out outputs/endpoints
```

三维选点也可离线导出；重新渲染默认采用当前场景最近的结果，包括浏览器批次：

```bash
bash run.sh solve --annotations outputs/example_scene/prepare/axes_3d.json
bash run.sh render --axis-length 1.0
bash run.sh render --rgb-only
bash run.sh render --result "outputs/example_scene/calibration/web_runs/<run>/result.json"
```

`<run>` 替换为实际批次名。渲染前检查模型及相机指纹。轴图使用始终可见的叠加箭头；采集验证视角可能参与过 GS 训练，新相机视角由 GS 渲染。

</details>

<details>
<summary>导出文件与世界坐标换算</summary>

| 文件 | 内容 |
| --- | --- |
| `result.json` | 原点、单位轴、旋转、双向变换、诊断及数据指纹 |
| `transforms.npz` | NumPy 坐标变换 |
| `selection_3d.json` | 三维选点及拾取来源 |
| `annotations_used.json` | 本次标注副本 |
| `axes.ply`、`report.txt` | 彩色轴及数值报告 |
| `verification/contact_sheet.jpg` | 多视角验证总览 |
| `verification/manifest.json` | 验证相机及投影记录 |

终端 `solve` 默认输出到 `outputs/<场景名>/calibration/`；浏览器输出到该目录内的 `web_runs/<批次>/`，`--out` 可覆盖。

```python
import json
import numpy as np

# 填写下载的 result.json 或实际 web_runs/<批次>/result.json 路径
with open("outputs/example_scene/calibration/result.json", encoding="utf-8") as source:
    result = json.load(source)

origin = np.asarray(result["origin_model"])
rotation = np.asarray(result["R_model_from_axis"])  # 三列依次为 +X / +Y / +Z
point_model = np.array([0.1, 0.2, 0.3])
point_world = rotation.T @ (point_model - origin)
point_model_restored = rotation @ point_world + origin

# (N, 3) 行向量数组：points_world = (points_model - origin) @ rotation
```

这是人工标定的参考世界坐标系，单位仍是原 GS 模型单位；显示轴长不改变旋转或尺度。逐帧相机世界位姿还需结合原相机外参转换。

</details>

<details>
<summary>开发测试与源码入口</summary>

不需要真实数据或 CUDA 的测试：

```bash
python -m unittest discover -s tests -v
node tests/test_browser_geometry.mjs
node tests/test_model_math.mjs
```

真实场景测试需要至少 8 个采集视角和 GS 渲染环境，使用合成测试标注；输出不代表用户标定结果：

```bash
python scripts/smoke_scene.py
python scripts/smoke_scene.py --dataset data/example_scene
```

CLI 入口为 `axis_tool.py`；配置、数据、三维标定、RGB 求解、渲染和服务实现位于 `axis_calibration/`。静态前端在 `axis_calibration/web_ui/dist/`，测试在 `tests/`。Node.js 只用于开发测试。

格式参考：[COLMAP](https://colmap.github.io/format.html)、[Graphdeco 3DGS](https://github.com/graphdeco-inria/gaussian-splatting)、[diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization)。

</details>

<details>
<summary>连接排错与其他 SSH 访问方式</summary>

**VS Code Remote SSH：** 先确认启动终端仍运行。Ports 面板没有 `18080` 时添加它；旧转发失效时停止该条转发并重新添加。点击面板的“在浏览器中打开”，本地实际端口可能与服务器不同。打开请求发送成功并不等于浏览器连接已验证。[VS Code 官方说明](https://code.visualstudio.com/docs/remote/ssh#_forwarding-a-port--creating-ssh-tunnel)

可在工作区 `.vscode/settings.json` 中设置（本机编辑器配置默认不入库）：

```json
{
  "remote.autoForwardPorts": true,
  "remote.restoreForwardedPorts": true,
  "remote.portsAttributes": {
    "18080": { "label": "PoseLabelingForGS", "onAutoForward": "openBrowser" }
  }
}
```

如果服务已运行，只想另发一次 VS Code 打开请求：

```bash
bash run.sh open
```

**手动 SSH 转发：** 不使用 VS Code 时，服务器保持 `web` 运行，在**自己的电脑本地终端**执行：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18080:127.0.0.1:18080 user@server
```

使用平时登录服务器的目标或 SSH 配置别名，并保留所需的 `-p` / `-J` 参数。按提示完成密码 / authcode 认证。服务器通过 `SSH_CONNECTION` 看到的内网 IP 不一定是你本地登录的入口。[OpenSSH 文档](https://man.openbsd.org/ssh)

也可只将 `run.sh` 放到自己的电脑上，使用辅助转发命令：

```bash
bash run.sh tunnel user@server
bash run.sh tunnel user@server --local-port 18765
bash run.sh tunnel user@server --ssh-port 2222 -- -J jump-host
bash run.sh tunnel user@server --print
```

`tunnel` 只建立转发，需要服务器上的 `web` 已运行；此模式使用本地 Bash/OpenSSH，不需要本地 Python。

**连接检查：** 在服务器和自己的电脑各执行一次，使用各自的实际端口：

```bash
curl --noproxy '*' --max-time 5 -sS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:18080/
```

服务器返回 `200`、本地连接失败时检查转发、本地浏览器代理及 Ports 面板地址；服务器也无法连接时检查 `web` 是否仍在运行。网页能打开但模型加载失败时，再检查服务终端中的 GPU/CUDA 错误。

端口已占用时，检查现有服务；需要重启就在原启动终端按 Ctrl+C。也可使用 `bash run.sh ssh --port 18081` 并转发 `18081`。更新服务端 Python 后需重启；仅更新前端时刷新页面即可。

</details>
