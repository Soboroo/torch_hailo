"""Hailo Dataflow Compiler backend: translate, optimize, and compile."""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from torch_hailo._artifacts import HAR_NAME, as_hef_bytes
from torch_hailo._logs import DEFAULT_VERBOSITY, progress, sdk_session
from torch_hailo._script import (
    ModelScriptBuilder,
    calibration_for_optimize,
    merge_model_scripts,
    sample_count,
    with_calibset_size,
)
from torch_hailo.version import warn_if_untested_versions


@dataclass
class HailoCompileRequest:
    """FP32 ONNX and calibration inputs passed to the DFC."""

    onnx_path: str
    calibration: dict[str, np.ndarray]
    hw_arch: str
    net_name: str
    input_names: list[str]
    output_names: list[str]
    input_shapes: dict[str, list[int]]
    model_script: str | None = None
    end_node_names: list[str] | None = None
    model_script_builder: ModelScriptBuilder | None = None
    verbose: int = DEFAULT_VERBOSITY
    log_dir: str | None = None
    # Calibration arrays already in DFC NHWC layout (skip NCHW→NHWC).
    calibration_nhwc: bool = False


@dataclass
class CompileResult:
    """Binary artifacts produced by a Hailo compiler backend."""

    hef: bytes
    har: bytes | None = None


class HailoCompiler(Protocol):
    def compile(self, request: HailoCompileRequest) -> CompileResult | bytes: ...


class HailoDFCCompiler:
    """Build HEF and HAR bytes with the Hailo Dataflow Compiler.

    ``hailo_sdk_client`` is not on PyPI. Install the Developer Zone wheel on
    an x86_64 Linux compile host.
    """

    def compile(self, request: HailoCompileRequest) -> CompileResult:
        warn_if_untested_versions()
        # The import runs inside the session too: the SDK creates log files when it loads.
        with sdk_session(request.verbose, request.log_dir):
            try:
                from hailo_sdk_client import ClientRunner
            except ImportError as exc:
                raise ImportError(
                    "Hailo Dataflow Compiler (hailo_sdk_client) is not installed. "
                    "Install the Hailo Developer Zone DFC wheel on an x86_64 Linux "
                    "compile host, then call lower_to_hailo again. The convert_pt2e "
                    "reference model can be evaluated on CPU without the DFC."
                ) from exc
            return self._compile(request, ClientRunner)

    def _compile(self, request: HailoCompileRequest, ClientRunner) -> CompileResult:  # noqa: N803
        started = time.perf_counter()
        verbose = request.verbose
        progress(verbose, "Translating the ONNX model for %s", request.hw_arch)
        runner = ClientRunner(hw_arch=request.hw_arch)
        translate_kwargs: dict[str, Any] = {}
        if request.input_shapes:
            translate_kwargs["net_input_shapes"] = request.input_shapes
        if request.end_node_names:
            translate_kwargs["end_node_names"] = list(request.end_node_names)
        try:
            runner.translate_onnx_model(request.onnx_path, request.net_name, **translate_kwargs)
        except TypeError:
            # Older SDK stubs may not accept end_node_names / net_input_shapes.
            runner.translate_onnx_model(request.onnx_path, request.net_name)
        model_script = request.model_script or ""
        if request.model_script_builder is not None:
            built = request.model_script_builder(runner)
            if not isinstance(built, str):
                raise TypeError(
                    "model_script_builder must return a str of ALLS / model-script text, "
                    f"got {type(built).__name__}."
                )
            model_script = merge_model_scripts(model_script, built)
        if requires_allow_hailo8(request.hw_arch) and "allow_hailo8" not in model_script:
            # DFC 5.x disables hailo8 unless the model script opts in. DFC 3.x
            # does not know the command, so it is added only when needed.
            model_script = "allow_hailo8()\n" + model_script
        model_script = with_calibset_size(model_script, request.calibration)
        if model_script:
            runner.load_model_script(model_script)
        calibration = calibration_for_optimize(
            request.calibration, already_nhwc=request.calibration_nhwc
        )
        progress(verbose, "Optimizing with %d calibration samples", sample_count(request.calibration))
        runner.optimize(calibration)
        progress(verbose, "Compiling the HEF")
        compiled = runner.compile()
        hef = as_hef_bytes(compiled)
        har: bytes | None = None
        with tempfile.TemporaryDirectory(prefix="torch_hailo_har_") as directory:
            har_path = os.path.join(directory, HAR_NAME)
            runner.save_har(har_path)
            with open(har_path, "rb") as har_file:
                har = har_file.read()
        progress(verbose, "Compiled in %.0fs, HEF %.2f MB", time.perf_counter() - started, len(hef) / 1e6)
        return CompileResult(hef=hef, har=har)


def requires_allow_hailo8(hw_arch: str) -> bool:
    """Return True when the installed DFC gates ``hw_arch`` behind ``allow_hailo8()``."""

    try:
        from hailo_sdk_client.hw_consts.hw_arch import HWArch
    except ImportError:
        return False
    return hw_arch in getattr(HWArch, "LEGACY_OPT_IN_HW_ARCHS", ())


def normalize_compile_result(result: CompileResult | bytes) -> CompileResult:
    if isinstance(result, CompileResult):
        return result
    if isinstance(result, (bytes, bytearray)):
        return CompileResult(hef=bytes(result))
    raise TypeError(f"Compiler returned unsupported type {type(result).__name__}")
