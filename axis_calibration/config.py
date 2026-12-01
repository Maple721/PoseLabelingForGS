"""Project-local dataset settings; user paths never belong in source defaults."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "axis-tool.local.json"


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def load_config(path=None):
    path = Path(path) if path is not None else CONFIG_PATH
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("无法读取本地配置 %s: %s" % (path, error))
    if not isinstance(value, dict) or value.get("schema_version", 1) != 1:
        raise ValueError("本地配置需要 schema_version 为 1 的 JSON 对象: " + str(path))
    for key in ("dataset", "model", "images", "python"):
        if value.get(key) is not None and (not isinstance(value[key], str) or not value[key].strip()):
            raise ValueError("本地配置中的 %s 需要非空路径字符串或 null" % key)
    return value


def portable_path(value):
    path = project_path(value)
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def python_executable(value=None):
    value = str(value or sys.executable)
    if "/" in value or "\\" in value:
        # Keep a virtualenv's executable path, rather than resolving its symlink
        # to a base interpreter with a different set of installed packages.
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        executable = os.path.abspath(str(path))
    else:
        executable = shutil.which(value)
    if not executable or not os.path.isfile(executable) or not os.access(executable, os.X_OK):
        raise ValueError("Python 解释器不存在或不可执行: " + value)
    return executable


def save_config(dataset, model=None, python=None, path=None):
    path = Path(path) if path is not None else CONFIG_PATH
    try:
        images = dataset.images.relative_to(dataset.path).as_posix()
    except ValueError:
        # Images in the config are relative to the dataset, so an external
        # directory must remain absolute even when it is inside this project.
        images = str(dataset.images)
    value = {"schema_version": 1, "dataset": portable_path(dataset.path),
             "model": portable_path(model) if model else None, "images": images,
             "python": python_executable(python)}
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name+".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(json.dumps(value, ensure_ascii=False, indent=2)+"\n")
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return value


def dataset_from_options(args, document=None, document_path=None):
    """Explicit paths > matching document > matching local config > layout defaults."""
    from .dataset import Dataset
    config, document = load_config(), document or {}

    def recorded(key):
        value = document.get(key)
        if not value:
            return None
        path = Path(value).expanduser()
        if not path.is_absolute() and document_path:
            path = Path(document_path).resolve().parent / path
        return path.resolve()

    explicit_dataset = getattr(args, "dataset", None)
    dataset_path = (project_path(explicit_dataset) if explicit_dataset else recorded("dataset"))
    if dataset_path is None and config.get("dataset"):
        dataset_path = project_path(config["dataset"])
    if dataset_path is None:
        raise ValueError("尚未配置数据目录；请先运行 ./run.sh init，或使用 --dataset data/example_scene")

    document_matches = recorded("dataset") == dataset_path
    config_matches = bool(config.get("dataset")) and project_path(config["dataset"]) == dataset_path
    model = getattr(args, "model", None)
    if model:
        model = project_path(model)
    elif document_matches and document.get("model"):
        model = recorded("model")
    elif config_matches and config.get("model"):
        model = project_path(config["model"])
    images = getattr(args, "images", None)
    if not images and document_matches and document.get("images"):
        images = recorded("images")
    if not images and config_matches:
        images = config.get("images")
    return Dataset(dataset_path, model, images or "images")


def default_output(dataset, kind):
    return PROJECT_ROOT / "outputs" / dataset.path.name / kind
