#!/usr/bin/env python3
"""Real GS rendering with SYNTHETIC labels; never a user's ground-truth frame."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.spatial.transform import Rotation

from axis_calibration.cli import main
from axis_calibration.config import dataset_from_options, default_output, project_path
from axis_calibration.dataset import file_fingerprint, select_views
from axis_calibration.workflow import write_json


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset")
    parser.add_argument("--model")
    parser.add_argument("--images")
    parser.add_argument("--out")
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--backend", default="native", choices=("native", "auto"))
    args = parser.parse_args()
    dataset = dataset_from_options(args)
    before = file_fingerprint(dataset.model)
    output = project_path(args.out) if args.out else default_output(dataset, "smoke_test")
    output.mkdir(parents=True, exist_ok=True)
    purpose = "SYNTHETIC SOFTWARE TEST ONLY; this is NOT the user's calibrated coordinate frame."
    (output / "READ_ME.txt").write_text(purpose + "\n", encoding="utf-8")
    origin = dataset.center()
    chosen = select_views(dataset.cameras, origin, 4)
    if len(chosen) < 4 or len(dataset.cameras) < 8:
        raise ValueError("冒烟测试需要至少 8 个采集视角，其中至少 4 个能够看到模型中心")
    reference = chosen[0]
    rotation = reference.rotation @ Rotation.from_euler("xyz", [25., 35., 10.], degrees=True).as_matrix()
    document = {"schema_version": 1, "purpose": purpose, "mode": "directions",
                "dataset": str(dataset.path), "model": str(dataset.model), "views": []}
    for i, camera in enumerate(chosen):
        view = {"image": camera.name, "origin": camera.project(origin)[0].tolist()}
        for j, axis in enumerate("xyz"):
            view[axis] = camera.project(origin + rotation[:, j] * (.65 + i * .08))[0].tolist()
        document["views"].append(view)
    path = output / "synthetic_annotations.json"
    write_json(path, document)
    main(["--debug", "solve", "--annotations", str(path), "--out", str(output / "calibration"),
          "--render", "--views", "4", "--novel-views", "3", "--width", "960",
          "--axis-length", ".85", "--backend", args.backend, "--gpu", args.gpu])
    result = json.loads((output / "calibration/result.json").read_text(encoding="utf-8"))
    fitted = np.asarray(result["R_model_from_axis"])
    position_error = float(np.linalg.norm(np.asarray(result["origin_model"]) - origin))
    angle_error = float(np.rad2deg(Rotation.from_matrix(fitted.T @ rotation).magnitude()))
    if position_error > 1e-6 or angle_error > 1e-5:
        raise RuntimeError("Synthetic frame recovery failed")
    verification = json.loads((output / "calibration/verification/manifest.json").read_text(encoding="utf-8"))
    if len(verification["views"]) != 7:
        raise RuntimeError("Missing verification views")
    unchanged = file_fingerprint(dataset.model)["sha256"] == before["sha256"]
    if not unchanged:
        raise RuntimeError("Source GS PLY changed during test")
    write_json(output / "test_report.json", {
        "purpose": purpose, "origin_error_model": position_error, "rotation_error_deg": angle_error,
        "origin_reprojection_rmse_px": result["diagnostics"]["origin"]["rmse_px"],
        "original_model_unchanged": unchanged, "rendered_heldout_camera_poses": 4,
        "rendered_novel_camera_poses": 3, "backend": verification["backend"],
        "true_origin_model": origin.tolist(), "true_R_model_from_axis": rotation.tolist()})
    print("\nPASS: " + purpose)
    print("origin error %.3g model units; rotation error %.3g degrees" % (position_error, angle_error))


if __name__ == "__main__":
    run()
