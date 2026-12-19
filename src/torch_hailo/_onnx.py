"""ONNX export and graph checks used before DFC translate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import onnx
import torch
from torch.fx import GraphModule

from torch_hailo.quantizer import HailoQuantizer

_BLOCKED_OP_PARTS = (
    "layer_norm",
    "group_norm",
    "scaled_dot_product_attention",
    "embedding",
    "native_multi_head_attention",
)


def normalize_inputs(
    example_inputs: torch.Tensor | Sequence[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    if isinstance(example_inputs, torch.Tensor):
        return (example_inputs,)
    inputs = tuple(example_inputs)
    if not inputs or any(not isinstance(item, torch.Tensor) for item in inputs):
        raise TypeError("example_inputs must be a tensor or a tuple of tensors.")
    return inputs


def require_static_batch_one(inputs: Sequence[torch.Tensor]) -> None:
    for index, tensor in enumerate(inputs):
        if tensor.ndim == 0 or int(tensor.shape[0]) != 1:
            raise ValueError(
                "Hailo compilation supports static shapes with batch size 1 only. "
                f"Input {index} has shape {tuple(tensor.shape)}. "
                "Set the batch dimension of the torch.export example_inputs to 1."
            )


def require_converted(model: GraphModule) -> None:
    for node in model.graph.nodes:
        if node.op == "call_function" and "quant" in op_name(node.target):
            return
    raise ValueError(
        "Pass the model returned by convert_pt2e to lower_to_hailo. "
        "The model returned by prepare_pt2e is not a quantized reference yet."
    )


def reject_unsupported_ops(model: GraphModule) -> None:
    found: list[str] = []
    for node in model.graph.nodes:
        if node.op != "call_function":
            continue
        name = op_name(node.target)
        if any(part in name for part in _BLOCKED_OP_PARTS):
            found.append(name)
    if found:
        unique = ", ".join(sorted(set(found)))
        raise ValueError(
            "This graph cannot be compiled to Hailo as a single model. "
            "Replace the unsupported ops or compile a submodule that excludes them "
            "(see the partial-model tutorial). "
            f"Blocked ops: {unique}. "
            "Pass allow_unsupported_ops=True to lower_to_hailo to continue experimentally."
        )


def resolve_calibration(
    quantizer: HailoQuantizer,
    inputs: Sequence[torch.Tensor],
    calibration_data: np.ndarray | Mapping[str, np.ndarray] | None,
) -> dict[str, np.ndarray]:
    names = placeholder_names(quantizer.float_model)
    if calibration_data is None:
        arrays = quantizer.calibration_store.arrays()
        if not arrays:
            raise RuntimeError(
                "No calibration inputs were recorded. Before convert_pt2e, run the model "
                "returned by prepare_pt2e on representative data inside torch.no_grad(). "
                "inference_mode can prevent observers from collecting statistics."
            )
    elif isinstance(calibration_data, np.ndarray):
        if len(names) != 1:
            raise ValueError("Pass calibration_data as a dict keyed by input name when there are multiple inputs.")
        arrays = {names[0]: np.ascontiguousarray(calibration_data, dtype=np.float32)}
    else:
        arrays = {
            name: np.ascontiguousarray(value, dtype=np.float32)
            for name, value in calibration_data.items()
        }
    missing = [name for name in names if name not in arrays]
    if missing:
        raise RuntimeError(
            "Calibration samples are missing graph inputs: " + ", ".join(missing)
        )
    resolved: dict[str, np.ndarray] = {}
    for name, tensor in zip(names, inputs):
        array = arrays[name]
        expected = tuple(int(dim) for dim in tensor.shape[1:])
        actual = tuple(int(dim) for dim in array.shape[1:])
        if array.ndim != tensor.ndim or actual != expected:
            raise ValueError(
                f"Calibration shape for input {name!r} is {array.shape}, "
                f"but the example input shape is {tuple(tensor.shape)}. "
                "Dimensions after the batch axis must match."
            )
        if array.shape[0] < 1:
            raise ValueError(f"Calibration samples for input {name!r} are empty.")
        resolved[name] = np.ascontiguousarray(array, dtype=np.float32)
    return resolved


def placeholder_names(model: GraphModule) -> list[str]:
    names = []
    used: set[str] = set()
    for index, node in enumerate(node for node in model.graph.nodes if node.op == "placeholder"):
        name = onnx_identifier(node.name, f"input_{index}")
        while name in used:
            name = f"{name}_{index}"
        used.add(name)
        names.append(name)
    return names


def output_names(model: GraphModule, inputs: Sequence[torch.Tensor]) -> list[str]:
    with torch.no_grad():
        result = model(*[tensor.detach().cpu() for tensor in inputs])
    count = len(result) if isinstance(result, tuple) else 1
    if count == 1:
        return ["output"]
    return [f"output_{index}" for index in range(count)]


def output_shapes(model: GraphModule, inputs: Sequence[torch.Tensor]) -> list[tuple[int, ...]]:
    """PyTorch-layout shape of every model output for the given example inputs."""

    with torch.no_grad():
        result = model(*[tensor.detach().cpu() for tensor in inputs])
    outputs = result if isinstance(result, (tuple, list)) else (result,)
    return [tuple(int(dim) for dim in tensor.shape) for tensor in outputs]


class LegacyExportWrapper(torch.nn.Module):
    """Wrap a torch.export module so the legacy ONNX exporter can call train()."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def train(self, mode: bool = True):  # noqa: ARG002
        return self

    def forward(self, *args):
        return self.inner(*args)


def export_onnx(
    model: GraphModule,
    inputs: Sequence[torch.Tensor],
    path: str,
    input_names: Sequence[str],
    output_names: Sequence[str],
) -> None:
    cpu_inputs = tuple(tensor.detach().cpu() for tensor in inputs)
    exportable = model.eval()
    try:
        exportable = exportable.cpu()
    except Exception:
        pass
    try:
        program = torch.export.export(exportable, cpu_inputs)
        torch.onnx.export(
            program,
            cpu_inputs,
            path,
            input_names=list(input_names),
            output_names=list(output_names),
            opset_version=18,
            dynamo=True,
            external_data=False,
        )
        return
    except Exception:
        # torch 2.9 and onnxscript 0.5, which DFC 5.5 pins, do not finish the
        # dynamo exporter's opset conversion. The TorchScript exporter emits opset 17 directly.
        torch.onnx.export(
            LegacyExportWrapper(exportable),
            cpu_inputs,
            path,
            input_names=list(input_names),
            output_names=list(output_names),
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
        )


def finalize_onnx(path: str) -> None:
    model = onnx.load(path)
    blocked = sorted(
        {
            node.op_type
            for node in model.graph.node
            if node.op_type in {"QuantizeLinear", "DequantizeLinear"}
        }
    )
    if blocked:
        raise RuntimeError(
            "The ONNX graph contains QuantizeLinear/DequantizeLinear. "
            "The Hailo DFC does not import external Q/DQ quantization, so only an FP32 graph is compiled. "
            f"Found ops: {', '.join(blocked)}"
        )
    version = default_opset(model)
    if version is not None and version > 17:
        model = onnx.version_converter.convert_version(model, 17)
    onnx.save(model, path)


def default_opset(model: onnx.ModelProto) -> int | None:
    for imported in model.opset_import:
        if imported.domain in ("", "ai.onnx"):
            return int(imported.version)
    return None


def op_name(target: object) -> str:
    name = getattr(target, "name", None)
    if callable(name):
        try:
            return str(target.name())
        except Exception:
            pass
    return str(target)


def onnx_identifier(name: str, fallback: str) -> str:
    cleaned = "".join(char if char.isalnum() or char == "_" else "_" for char in name)
    if not cleaned or cleaned[0].isdigit():
        return fallback
    return cleaned
