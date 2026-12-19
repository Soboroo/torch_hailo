"""Lower a Q/DQ reference model to a Hailo HEF.

Public names stay importable from this module. Implementation lives in
``_dfc``, ``_onnx``, ``_runtime``, and ``_script``.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch.fx import GraphModule

from torch_hailo._artifacts import HAR_NAME as _HAR_NAME
from torch_hailo._artifacts import HEF_NAME as _HEF_NAME
from torch_hailo._artifacts import META_NAME as _META_NAME
from torch_hailo._artifacts import as_hef_bytes as _as_hef_bytes
from torch_hailo._artifacts import names_from_hef as _names_from_hef
from torch_hailo._dfc import (
    CompileResult,
    HailoCompiler,
    HailoCompileRequest,
    HailoDFCCompiler,
)
from torch_hailo._dfc import normalize_compile_result as _normalize_compile_result
from torch_hailo._dfc import requires_allow_hailo8 as _requires_allow_hailo8
from torch_hailo._logs import DEFAULT_VERBOSITY, check_verbosity
from torch_hailo._onnx import _BLOCKED_OP_PARTS
from torch_hailo._onnx import LegacyExportWrapper as _LegacyExportWrapper
from torch_hailo._onnx import default_opset as _default_opset
from torch_hailo._onnx import export_onnx as _export_onnx
from torch_hailo._onnx import finalize_onnx as _finalize_onnx
from torch_hailo._onnx import normalize_inputs as _normalize_inputs
from torch_hailo._onnx import onnx_identifier as _onnx_identifier
from torch_hailo._onnx import op_name as _op_name
from torch_hailo._onnx import output_names as _output_names
from torch_hailo._onnx import output_shapes as _output_shapes
from torch_hailo._onnx import placeholder_names as _placeholder_names
from torch_hailo._onnx import reject_unsupported_ops as _reject_unsupported_ops
from torch_hailo._onnx import require_converted as _require_converted
from torch_hailo._onnx import require_static_batch_one as _require_static_batch_one
from torch_hailo._onnx import resolve_calibration as _resolve_calibration
from torch_hailo._runtime import (
    AccuracyReport,
    HailoModel,
    _DeviceSession,
)
from torch_hailo._runtime import align_layout as _align_layout
from torch_hailo._runtime import batch_size as _batch_size
from torch_hailo._runtime import batched_shapes as _batched_shapes
from torch_hailo._runtime import configure_params as _configure_params
from torch_hailo._runtime import emulator_feed as _emulator_feed
from torch_hailo._runtime import emulator_outputs as _emulator_outputs
from torch_hailo._runtime import feeds_for_vstreams as _feeds_for_vstreams
from torch_hailo._runtime import infer_once as _infer_once
from torch_hailo._runtime import match_output_shape as _match_output_shape
from torch_hailo._runtime import outputs_from_result as _outputs_from_result
from torch_hailo._runtime import shapes_for as _shapes_for
from torch_hailo._runtime import stack_outputs as _stack_outputs
from torch_hailo._runtime import vstream_frame_shape as _vstream_frame_shape
from torch_hailo._runtime import vstream_order as _vstream_order
from torch_hailo._script import (
    _DFC_DEFAULT_CALIBSET_SIZE,
    ModelScriptBuilder,
)
from torch_hailo._script import calibration_for_optimize as _calibration_for_optimize
from torch_hailo._script import merge_model_scripts as _merge_model_scripts
from torch_hailo._script import nchw_to_nhwc as _nchw_to_nhwc
from torch_hailo._script import sample_count as _sample_count
from torch_hailo._script import with_calibset_size as _with_calibset_size
from torch_hailo._script import with_optimization_level as _with_optimization_level
from torch_hailo.quantizer import HailoQuantizer

__all__ = [
    "AccuracyReport",
    "CompileResult",
    "HailoCompileRequest",
    "HailoCompiler",
    "HailoDFCCompiler",
    "HailoModel",
    "ModelScriptBuilder",
    "lower_to_hailo",
    "_BLOCKED_OP_PARTS",
    "_DFC_DEFAULT_CALIBSET_SIZE",
    "_DeviceSession",
    "_HAR_NAME",
    "_HEF_NAME",
    "_LegacyExportWrapper",
    "_META_NAME",
    "_align_layout",
    "_as_hef_bytes",
    "_batch_size",
    "_batched_shapes",
    "_calibration_for_optimize",
    "_configure_params",
    "_default_opset",
    "_emulator_feed",
    "_emulator_outputs",
    "_export_onnx",
    "_feeds_for_vstreams",
    "_finalize_onnx",
    "_infer_once",
    "_match_output_shape",
    "_merge_model_scripts",
    "_names_from_hef",
    "_nchw_to_nhwc",
    "_normalize_compile_result",
    "_normalize_inputs",
    "_onnx_identifier",
    "_op_name",
    "_output_names",
    "_output_shapes",
    "_outputs_from_result",
    "_placeholder_names",
    "_reject_unsupported_ops",
    "_require_converted",
    "_require_static_batch_one",
    "_requires_allow_hailo8",
    "_resolve_calibration",
    "_sample_count",
    "_shapes_for",
    "_stack_outputs",
    "_vstream_frame_shape",
    "_vstream_order",
    "_with_calibset_size",
    "_with_optimization_level",
]


def lower_to_hailo(
    quantized_model: GraphModule,
    example_inputs: torch.Tensor | Sequence[torch.Tensor],
    quantizer: HailoQuantizer,
    *,
    hw_arch: str | None = None,
    output_path: str | os.PathLike | None = None,
    model_script: str | None = None,
    model_script_builder: ModelScriptBuilder | None = None,
    end_node_names: Sequence[str] | None = None,
    net_name: str = "model",
    calibration_data: np.ndarray | Mapping[str, np.ndarray] | None = None,
    allow_unsupported_ops: bool = False,
    compiler: HailoCompiler | None = None,
    verbose: int = DEFAULT_VERBOSITY,
    log_dir: str | os.PathLike | None = None,
    optimization_level: int | None = None,
) -> HailoModel:
    """Lower a ``convert_pt2e`` model to a Hailo HEF.

    ``optimization_level`` (0 to 4) sets the DFC's quantization effort through
    ``model_optimization_flavor``. Without it the DFC picks level 0 on a machine
    without a GPU. Level 1 runs on a CPU, takes several times longer, and can
    recover most of the accuracy lost at level 0 on some models.

    ``end_node_names`` is forwarded to DFC ``translate_onnx_model`` to cut the
    graph before unsupported tail ops. ``model_script_builder`` is called with
    the ``ClientRunner`` after translate and may return extra ALLS text (for
    example HailoRT NMS that needs HN layer names).

    ``verbose`` is ``0``, ``1`` or ``2``: ``1`` (default) hides the Hailo SDK's own
    output and logs one line per step, ``2`` also shows the SDK output, ``0`` logs
    no progress lines. ``log_dir`` keeps the SDK log files in that folder; without
    it no log files are written.

    ``example_inputs`` must use the same static shape passed to ``torch.export``,
    with batch size 1. Calibration samples accumulate on ``quantizer`` when the
    model returned by ``prepare_pt2e`` is run under ``torch.no_grad()`` on
    representative data.
    """

    check_verbosity(verbose)
    model_script = _with_optimization_level(model_script, optimization_level)
    if not isinstance(quantizer, HailoQuantizer):
        raise TypeError("quantizer must be the HailoQuantizer instance passed to prepare_pt2e.")
    if quantizer.float_model is None:
        raise RuntimeError(
            "The FP32 graph is missing. Call prepare_pt2e with this quantizer first."
        )
    _require_converted(quantized_model)
    inputs = _normalize_inputs(example_inputs)
    _require_static_batch_one(inputs)
    if not allow_unsupported_ops:
        _reject_unsupported_ops(quantizer.float_model)

    calibration = _resolve_calibration(quantizer, inputs, calibration_data)
    arch = hw_arch or quantizer.hw_arch
    input_names = _placeholder_names(quantizer.float_model)
    if len(input_names) != len(inputs):
        raise RuntimeError(
            f"The FP32 graph has {len(input_names)} inputs, but {len(inputs)} examples were given."
        )
    output_names = _output_names(quantizer.float_model, inputs)
    output_shapes = _output_shapes(quantizer.float_model, inputs)
    input_shapes = {
        name: [int(dim) for dim in tensor.shape] for name, tensor in zip(input_names, inputs)
    }
    recorded = quantizer.calibration_store.num_samples()
    diagnostics: dict[str, Any] = {
        "calibration_samples": recorded,
        "notes": [],
    }
    if recorded < 1024:
        diagnostics["notes"].append(
            f"Calibration recorded {recorded} samples. "
            "The Hailo DFC may reduce the optimization level below the recommended set size of 1024."
        )

    with tempfile.TemporaryDirectory(prefix="torch_hailo_onnx_") as directory:
        onnx_path = os.path.join(directory, f"{net_name}.onnx")
        _export_onnx(
            quantizer.float_model,
            inputs,
            onnx_path,
            input_names,
            output_names,
        )
        _finalize_onnx(onnx_path)
        request = HailoCompileRequest(
            onnx_path=onnx_path,
            calibration=calibration,
            hw_arch=arch,
            net_name=net_name,
            input_names=input_names,
            output_names=output_names,
            input_shapes=input_shapes,
            model_script=model_script,
            end_node_names=list(end_node_names) if end_node_names is not None else None,
            model_script_builder=model_script_builder,
            verbose=verbose,
            log_dir=os.fspath(log_dir) if log_dir is not None else None,
        )
        backend = compiler if compiler is not None else HailoDFCCompiler()
        result = _normalize_compile_result(backend.compile(request))

    hailo_model = HailoModel(
        result.hef,
        hw_arch=arch,
        input_names=input_names,
        output_names=output_names,
        har=result.har,
        reference_model=quantized_model,
        diagnostics=diagnostics,
        output_shapes=output_shapes,
    )
    if output_path is not None:
        hailo_model.save(output_path)
    return hailo_model
