"""HailoModel runtime: save/load, device session, and DFC emulation."""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.fx import GraphModule

from torch_hailo._artifacts import HAR_NAME, HEF_NAME, META_NAME, names_from_hef
from torch_hailo._logs import DEFAULT_VERBOSITY, sdk_session
from torch_hailo._script import nchw_to_nhwc
from torch_hailo.version import warn_if_untested_versions


@dataclass
class AccuracyReport:
    """Absolute error between the CPU reference and the quantized emulator."""

    max_abs_error: float
    mean_abs_error: float


class HailoModel(torch.nn.Module):
    """Module that holds a HEF and optional HAR for HailoRT or DFC emulation.

    Inputs are ``float32`` tensors in the same layout passed to ``lower_to_hailo``.
    A 4-D NCHW tensor is converted when the device or emulator input shape is NHWC.
    """

    def __init__(
        self,
        hef: bytes,
        *,
        hw_arch: str,
        input_names: Sequence[str],
        output_names: Sequence[str],
        har: bytes | None = None,
        reference_model: GraphModule | None = None,
        diagnostics: Mapping[str, Any] | None = None,
        output_shapes: Sequence[Sequence[int]] | None = None,
    ) -> None:
        super().__init__()
        self.hef = bytes(hef)
        self.har = bytes(har) if har is not None else None
        self.hw_arch = hw_arch
        self.input_names = list(input_names)
        self.output_names = list(output_names)
        # PyTorch-layout output shapes recorded at compile time. Outputs are
        # reshaped to these so forward() and emulate() match the original model.
        self.output_shapes: list[tuple[int, ...]] | None = (
            [tuple(int(dim) for dim in shape) for shape in output_shapes] if output_shapes is not None else None
        )
        self.reference_model = reference_model
        self.diagnostics: dict[str, Any] = dict(diagnostics or {})
        self._session: _DeviceSession | None = None
        self._emulator_runner: Any = None

    def save(self, path: str | os.PathLike) -> None:
        """Write ``model.hef`` and, when present, ``model.har`` under ``path``."""

        import json

        directory = os.fspath(path)
        if directory.endswith(".hef"):
            parent = os.path.dirname(directory) or "."
            os.makedirs(parent, exist_ok=True)
            with open(directory, "wb") as hef_file:
                hef_file.write(self.hef)
            return
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, HEF_NAME), "wb") as hef_file:
            hef_file.write(self.hef)
        if self.har is not None:
            with open(os.path.join(directory, HAR_NAME), "wb") as har_file:
                har_file.write(self.har)
        with open(os.path.join(directory, META_NAME), "w", encoding="utf-8") as meta_file:
            json.dump(
                {
                    "hw_arch": self.hw_arch,
                    "input_names": self.input_names,
                    "output_names": self.output_names,
                    "output_shapes": self.output_shapes,
                    "diagnostics": self.diagnostics,
                },
                meta_file,
            )

    @classmethod
    def load(cls, path: str | os.PathLike, *, hw_arch: str | None = None) -> HailoModel:
        """Load a directory written by :meth:`save`.

        The CPU ``reference_model`` is not restored.
        """

        import json

        directory = os.fspath(path)
        hef_path = directory if directory.endswith(".hef") else os.path.join(directory, HEF_NAME)
        har_path = None if directory.endswith(".hef") else os.path.join(directory, HAR_NAME)
        meta_path = None if directory.endswith(".hef") else os.path.join(directory, META_NAME)
        with open(hef_path, "rb") as hef_file:
            hef = hef_file.read()
        har = None
        if har_path is not None and os.path.isfile(har_path):
            with open(har_path, "rb") as har_file:
                har = har_file.read()
        meta: dict[str, Any] = {}
        if meta_path is not None and os.path.isfile(meta_path):
            with open(meta_path, encoding="utf-8") as meta_file:
                meta = json.load(meta_file)
        input_names = list(meta.get("input_names") or [])
        output_names = list(meta.get("output_names") or [])
        if not input_names or not output_names:
            inferred_inputs, inferred_outputs = names_from_hef(hef)
            input_names = input_names or inferred_inputs
            output_names = output_names or inferred_outputs
        return cls(
            hef,
            hw_arch=hw_arch or str(meta.get("hw_arch") or "hailo8"),
            input_names=input_names,
            output_names=output_names,
            har=har,
            diagnostics=meta.get("diagnostics"),
            output_shapes=meta.get("output_shapes"),
        )

    @contextlib.contextmanager
    def session(self) -> Iterator[HailoModel]:
        """Keep a HailoRT device configured for repeated ``forward`` calls."""

        if self._session is not None:
            raise RuntimeError("A HailoModel session is already active.")
        self._session = _DeviceSession(self)
        try:
            self._session.open()
            yield self
        finally:
            self._session.close()
            self._session = None

    def forward(self, *args: torch.Tensor, **kwargs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run on the device. Inputs may carry ``N >= 1`` frames on the first axis.

        The HEF is compiled for single frames; ``N`` frames are streamed through
        the NPU pipeline in one call, which raises throughput. Every input must
        use the same ``N``, and outputs come back with ``N`` on the first axis.
        """

        self._check_inputs(args, kwargs)
        if self._session is not None:
            return self._session.infer(args)
        return infer_once(self, args)

    def emulate(self, *args: torch.Tensor, **kwargs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run the quantized model on the DFC host emulator.

        Inputs may carry ``N >= 1`` frames on the first axis; frames are emulated
        one at a time and stacked.
        """

        batch = self._check_inputs(args, kwargs)
        if batch > 1:
            return stack_outputs(
                [self.emulate(*[tensor[i : i + 1] for tensor in args]) for i in range(batch)]
            )
        if self.har is None:
            raise RuntimeError(
                "No HAR is attached to this HailoModel. Recompile with the "
                "Hailo Dataflow Compiler so save_har can capture quantized state."
            )
        warn_if_untested_versions()
        runner = self._emulator_runner
        if runner is None:
            # Loading a HAR takes seconds, so keep the runner for later calls.
            with sdk_session(DEFAULT_VERBOSITY):
                runner = self._load_emulator_runner()
            self._emulator_runner = runner
        from hailo_sdk_client import InferenceContext

        feed = emulator_feed(args, self.input_names)
        with runner.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
            result = runner.infer(ctx, feed, batch_size=1)
        return emulator_outputs(result, args[0].device, self.output_shapes)

    def _load_emulator_runner(self) -> Any:
        try:
            from hailo_sdk_client import ClientRunner
        except ImportError as exc:
            raise ImportError("emulate() requires hailo_sdk_client from the Hailo Dataflow Compiler.") from exc
        with tempfile.TemporaryDirectory(prefix="torch_hailo_emu_") as directory:
            har_path = os.path.join(directory, HAR_NAME)
            with open(har_path, "wb") as har_file:
                har_file.write(self.har)
            runner = ClientRunner(hw_arch=self.hw_arch)
            runner.load_har(har_path)
        return runner

    def compare_to_reference(self, *args: torch.Tensor, **kwargs: torch.Tensor) -> AccuracyReport:
        """Compare the CPU ``convert_pt2e`` reference against ``emulate``."""

        batch = self._check_inputs(args, kwargs)
        if self.reference_model is None:
            raise RuntimeError(
                "No reference_model is attached. compare_to_reference needs the "
                "convert_pt2e GraphModule from the compile process."
            )
        with torch.no_grad():
            # The reference graph was exported for one frame, so run frame by frame.
            reference = stack_outputs(
                [
                    self.reference_model(*[tensor[i : i + 1].detach().cpu() for tensor in args])
                    for i in range(batch)
                ]
            )
        emulated = self.emulate(*args)
        ref_tensors = reference if isinstance(reference, tuple) else (reference,)
        emu_tensors = emulated if isinstance(emulated, tuple) else (emulated,)
        if len(ref_tensors) != len(emu_tensors):
            raise RuntimeError(
                f"Reference returned {len(ref_tensors)} outputs, emulator returned {len(emu_tensors)}."
            )
        diffs = []
        for left, right in zip(ref_tensors, emu_tensors):
            diffs.append((left.detach().cpu().float() - right.detach().cpu().float()).abs())
        stacked = torch.cat([diff.reshape(-1) for diff in diffs])
        return AccuracyReport(
            max_abs_error=float(stacked.max().item()),
            mean_abs_error=float(stacked.mean().item()),
        )

    def _check_inputs(self, args: Sequence[torch.Tensor], kwargs: Mapping[str, torch.Tensor]) -> int:
        """Validate the call and return the number of frames ``N`` on the first axis."""

        if kwargs:
            raise TypeError("HailoModel accepts positional arguments only.")
        if len(args) != len(self.input_names):
            raise TypeError(
                f"Expected {len(self.input_names)} inputs, got {len(args)}."
            )
        return batch_size(args)


class _DeviceSession:
    def __init__(self, model: HailoModel) -> None:
        self.model = model
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._hef = None
        self._target = None
        self._activate = None
        self._pipeline = None
        self._input_infos = None
        self._output_infos = None
        self._configured_batch: int | None = None

    def open(self) -> None:
        try:
            from hailo_platform import HEF, VDevice
        except ImportError as exc:
            raise ImportError(
                "Running a HEF requires hailo_platform (HailoRT) and a visible Hailo device."
            ) from exc

        self._tmpdir = tempfile.TemporaryDirectory(prefix="torch_hailo_")
        hef_path = os.path.join(self._tmpdir.name, HEF_NAME)
        with open(hef_path, "wb") as hef_file:
            hef_file.write(self.model.hef)
        self._hef = HEF(hef_path)
        self._input_infos = list(self._hef.get_input_vstream_infos())
        self._output_infos = list(self._hef.get_output_vstream_infos())
        self._target = VDevice()
        self._target.__enter__()
        # Pipeline is built on the first infer(), once the frame count is known.
        # HailoRT's configure batch_size must match that count for multi-context HEFs.

    def close(self) -> None:
        self._release_pipeline()
        if self._target is not None:
            self._target.__exit__(None, None, None)
        self._target = None
        self._hef = None
        self._input_infos = None
        self._output_infos = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def _release_pipeline(self) -> None:
        for handle in (self._pipeline, self._activate):
            if handle is not None:
                handle.__exit__(None, None, None)
        self._pipeline = None
        self._activate = None
        self._configured_batch = None

    def _ensure_batch(self, batch: int) -> None:
        if self._configured_batch == batch:
            return
        from hailo_platform import (
            ConfigureParams,
            FormatType,
            HailoStreamInterface,
            InferVStreams,
            InputVStreamParams,
            OutputVStreamParams,
        )

        self._release_pipeline()
        assert self._target is not None and self._hef is not None
        params = configure_params(self._hef, batch, ConfigureParams, HailoStreamInterface)
        network_group = self._target.configure(self._hef, params)[0]
        input_params = InputVStreamParams.make(network_group, format_type=FormatType.FLOAT32)
        output_params = OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32)
        self._activate = network_group.activate()
        self._activate.__enter__()
        self._pipeline = InferVStreams(network_group, input_params, output_params)
        self._pipeline.__enter__()
        self._configured_batch = batch

    def infer(self, args: Sequence[torch.Tensor]) -> torch.Tensor | tuple[torch.Tensor, ...]:
        assert self._input_infos is not None and self._output_infos is not None
        batch = batch_size(args)
        self._ensure_batch(batch)
        assert self._pipeline is not None
        feeds = feeds_for_vstreams(args, self.model.input_names, self._input_infos)
        result = self._pipeline.infer(feeds)
        outputs = outputs_from_result(
            result,
            self._output_infos,
            args[0].device,
            batched_shapes(self.model.output_shapes, batch),
        )
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)


def configure_params(hef, batch: int, ConfigureParams, HailoStreamInterface):  # noqa: N803
    """Build configure params whose HailoRT batch size matches the frames in this call.

    Multi-context HEFs only amortize context switches when this batch size is set.
    PCIe is tried first (Hailo-8 M.2 / AI HAT); integrated is the Hailo-10H fallback.
    """

    last_error: Exception | None = None
    for interface in (HailoStreamInterface.PCIe, HailoStreamInterface.INTEGRATED):
        try:
            params = ConfigureParams.create_from_hef(hef, interface=interface)
            break
        except Exception as exc:  # noqa: BLE001 - interface support varies by device
            last_error = exc
    else:
        assert last_error is not None
        raise last_error
    for group_params in params.values():
        group_params.batch_size = batch
    return params


def infer_once(model: HailoModel, args: Sequence[torch.Tensor]) -> torch.Tensor | tuple[torch.Tensor, ...]:
    with model.session():
        assert model._session is not None
        return model._session.infer(args)


def feeds_for_vstreams(args, input_names, input_infos) -> dict[str, np.ndarray]:
    info_by_name = {info.name: info for info in input_infos}
    feeds = {}
    for tensor, name in zip(args, input_names):
        info = info_by_name.get(name, input_infos[len(feeds)] if input_infos else None)
        array = tensor.detach().cpu().float()
        if info is not None:
            array = align_layout(array, info)
        if isinstance(array, torch.Tensor):
            array = array.contiguous().numpy()
        feeds[info.name if info is not None else name] = array
    return feeds


def vstream_frame_shape(info) -> tuple[int, ...]:
    """Per-frame shape HailoRT reports for a vstream, without the batch axis."""

    return tuple(int(dim) for dim in info.shape)


def vstream_order(info) -> str:
    order = getattr(getattr(info, "format", None), "order", None)
    return str(getattr(order, "name", order)).split(".")[-1].upper()


def align_layout(array, info):
    """Convert a rank-4 NCHW input into the NHWC frames an ``NHWC`` vstream expects.

    ``array`` is a NumPy array or a CPU tensor. A tensor is permuted by torch,
    which copies about 4x faster than NumPy for a single frame on a Raspberry Pi;
    the result is then a contiguous tensor and the caller converts it.

    HailoRT reports a vstream as a 3-D frame such as ``(H, W, C)``. PyTorch
    rank-4 inputs are NCHW, so they are always transposed; passing them through
    would be reinterpreted as NHWC memory and silently produce wrong results.
    """

    frame = vstream_frame_shape(info)
    if array.ndim != 4 or len(frame) != 3 or vstream_order(info) != "NHWC":
        return array
    _, channels, height, width = array.shape
    if (height, width, channels) != frame:
        raise ValueError(
            f"Input '{info.name}' has NCHW shape {tuple(array.shape)}, but the HEF expects "
            f"NHWC frames of shape {frame} (H, W, C). Use the shape given to lower_to_hailo."
        )
    if isinstance(array, torch.Tensor):
        return array.permute(0, 2, 3, 1).contiguous()
    return np.ascontiguousarray(np.transpose(array, (0, 2, 3, 1)))


def outputs_from_result(
    result,
    output_infos,
    device: torch.device,
    output_shapes: Sequence[Sequence[int]] | None = None,
) -> list[torch.Tensor]:
    """Return outputs in PyTorch layout: rank-4 ``NHWC`` vstreams become NCHW.

    ``output_shapes`` are the shapes the original model produced. When given,
    each output is reshaped to match, so a classifier head returns ``(N, classes)``
    instead of whatever frame shape the device reports.
    """

    shapes = shapes_for(output_shapes, len(output_infos))
    tensors = []
    for index, info in enumerate(output_infos):
        value = result[info.name] if isinstance(result, dict) else result
        array = np.asarray(value)
        if array.ndim == 4 and vstream_order(info) == "NHWC":
            array = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous().numpy()
        array = match_output_shape(array, shapes[index], channels_last=False)
        tensors.append(torch.from_numpy(np.ascontiguousarray(array)).to(device))
    return tensors


def batch_size(args: Sequence[torch.Tensor]) -> int:
    """Return the shared first-axis size ``N`` of the inputs, which must be at least 1."""

    sizes = set()
    for tensor in args:
        if tensor.ndim == 0 or tensor.shape[0] < 1:
            raise ValueError(
                f"Inputs need a leading frame axis of at least 1, got shape {tuple(tensor.shape)}."
            )
        sizes.add(int(tensor.shape[0]))
    if len(sizes) > 1:
        raise ValueError(f"All inputs must have the same number of frames, got {sorted(sizes)}.")
    return sizes.pop() if sizes else 1


def batched_shapes(
    output_shapes: Sequence[Sequence[int]] | None, batch: int
) -> list[tuple[int, ...]] | None:
    """Scale the recorded single-frame output shapes to ``batch`` frames."""

    if output_shapes is None or batch == 1:
        return None if output_shapes is None else [tuple(shape) for shape in output_shapes]
    scaled = []
    for shape in output_shapes:
        if not shape or shape[0] != 1:
            raise ValueError(
                f"Output shape {tuple(shape)} has no leading frame axis of 1, so a batch of "
                f"{batch} frames cannot be reshaped. Run one frame at a time."
            )
        scaled.append((batch,) + tuple(shape[1:]))
    return scaled


def stack_outputs(results: Sequence[Any]) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Concatenate per-frame results along the first axis."""

    if not isinstance(results[0], tuple):
        return torch.cat(list(results), dim=0)
    return tuple(torch.cat([result[i] for result in results], dim=0) for i in range(len(results[0])))


def shapes_for(output_shapes: Sequence[Sequence[int]] | None, count: int) -> list[tuple[int, ...] | None]:
    if output_shapes is None or len(output_shapes) != count:
        return [None] * count
    return [tuple(int(dim) for dim in shape) for shape in output_shapes]


def match_output_shape(
    array: np.ndarray, expected: tuple[int, ...] | None, *, channels_last: bool
) -> np.ndarray:
    """Bring ``array`` to the PyTorch output shape ``expected``.

    ``channels_last`` marks a rank-4 array in the DFC's NHWC layout, which is
    transposed to NCHW first. Anything else only needs a reshape, for example a
    ``(1, 1, 1, 10)`` classifier output becoming ``(1, 10)``.
    """

    if expected is None:
        return array
    if channels_last and array.ndim == 4 and len(expected) == 4:
        array = np.transpose(array, (0, 3, 1, 2))
    if array.shape == expected:
        return array
    if array.size != int(np.prod(expected)):
        raise ValueError(
            f"Output has shape {tuple(array.shape)} ({array.size} values), which cannot be "
            f"reshaped to the model output shape {expected}."
        )
    return array.reshape(expected)


def emulator_feed(args: Sequence[torch.Tensor], input_names: Sequence[str]):
    arrays = []
    for tensor in args:
        array = tensor.detach().cpu().contiguous().float().numpy()
        arrays.append(nchw_to_nhwc(array))
    if len(arrays) == 1:
        return arrays[0]
    return {name: array for name, array in zip(input_names, arrays)}


def emulator_outputs(
    result,
    device: torch.device,
    output_shapes: Sequence[Sequence[int]] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    if isinstance(result, dict):
        values = list(result.values())
    elif isinstance(result, (list, tuple)):
        values = list(result)
    else:
        values = [result]
    shapes = shapes_for(output_shapes, len(values))
    tensors = []
    for value, expected in zip(values, shapes):
        array = np.asarray(value)
        if expected is not None:
            # The emulator reports DFC layout (NHWC), so the recorded PyTorch
            # shape decides the final layout instead of a guess from the data.
            array = match_output_shape(array, expected, channels_last=True)
        else:
            # Artifacts saved before output shapes were recorded: guess.
            if array.ndim == 3:
                array = array[None, ...]
            if array.ndim == 4 and array.shape[-1] not in (0, 1) and array.shape[1] != array.shape[-1]:
                if array.shape[-1] <= 512 and array.shape[1] == array.shape[2]:
                    array = np.transpose(array, (0, 3, 1, 2))
        tensors.append(torch.from_numpy(np.ascontiguousarray(array)).to(device))
    if len(tensors) == 1:
        return tensors[0]
    return tuple(tensors)
