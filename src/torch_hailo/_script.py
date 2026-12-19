"""DFC model-script (ALLS) helpers and calibration layout for optimize()."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

# Receives the DFC ``ClientRunner`` after ``translate_onnx_model`` and returns
# ALLS text to merge into the model script (e.g. NMS that needs HN layer names).
ModelScriptBuilder = Callable[[Any], str]

_DFC_DEFAULT_CALIBSET_SIZE = 64


def with_optimization_level(model_script: str | None, level: int | None) -> str | None:
    if level is None:
        return model_script
    if isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= 4:
        raise ValueError(f"optimization_level must be an integer from 0 to 4, got {level!r}.")
    script = model_script or ""
    if "model_optimization_flavor" in script:
        raise ValueError(
            "optimization_level conflicts with model_optimization_flavor in model_script; set only one."
        )
    line = f"model_optimization_flavor(optimization_level={level})\n"
    return line + script


def merge_model_scripts(base: str, extra: str) -> str:
    """Concatenate ALLS fragments, inserting a newline between non-empty parts."""

    base = base or ""
    extra = extra or ""
    if not extra:
        return base
    if not base:
        return extra if extra.endswith("\n") else extra + "\n"
    if not base.endswith("\n"):
        base += "\n"
    return base + (extra if extra.endswith("\n") else extra + "\n")


def with_calibset_size(model_script: str, calibration: Mapping[str, np.ndarray]) -> str:
    """Make the DFC use every recorded calibration sample.

    Without a GPU the DFC drops to optimization level 0, which reads only 64
    calibration entries however many are supplied. ``calibset_size`` raises that
    limit. A script that already configures calibration is left alone.
    """

    if "calibset_size" in model_script or "model_optimization_config(calibration" in model_script:
        return model_script
    count = sample_count(calibration)
    if count <= _DFC_DEFAULT_CALIBSET_SIZE:
        return model_script
    line = f"model_optimization_config(calibration, calibset_size={count})\n"
    return model_script + ("" if not model_script or model_script.endswith("\n") else "\n") + line


def sample_count(calibration: Mapping[str, np.ndarray]) -> int:
    return min((len(array) for array in calibration.values()), default=0)


def calibration_for_optimize(
    calibration: Mapping[str, np.ndarray],
    *,
    already_nhwc: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    # The DFC converts ONNX NCHW inputs to Hailo NHWC and expects calibration in that layout.
    if already_nhwc:
        aligned = {name: np.ascontiguousarray(array) for name, array in calibration.items()}
    else:
        aligned = {name: nchw_to_nhwc(array) for name, array in calibration.items()}
    if len(aligned) == 1:
        return next(iter(aligned.values()))
    return aligned


def nchw_to_nhwc(array: np.ndarray) -> np.ndarray:
    if array.ndim != 4:
        return array
    return np.ascontiguousarray(np.transpose(array, (0, 2, 3, 1)))
