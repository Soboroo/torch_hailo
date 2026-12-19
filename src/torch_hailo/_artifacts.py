"""HEF / HAR artifact names and byte helpers."""

from __future__ import annotations

import os
import tempfile

HEF_NAME = "model.hef"
HAR_NAME = "model.har"
META_NAME = "model.json"


def as_hef_bytes(compiled: object) -> bytes:
    if isinstance(compiled, (bytes, bytearray)):
        return bytes(compiled)
    if isinstance(compiled, os.PathLike) or isinstance(compiled, str):
        with open(compiled, "rb") as hef_file:
            return hef_file.read()
    payload = getattr(compiled, "hef", None)
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    raise TypeError(
        "Could not read ClientRunner.compile() output as HEF bytes: "
        f"{type(compiled).__name__}"
    )


def names_from_hef(hef: bytes) -> tuple[list[str], list[str]]:
    try:
        from hailo_platform import HEF
    except ImportError:
        return ["input"], ["output"]
    try:
        with tempfile.TemporaryDirectory(prefix="torch_hailo_hef_") as directory:
            path = os.path.join(directory, HEF_NAME)
            with open(path, "wb") as hef_file:
                hef_file.write(hef)
            loaded = HEF(path)
            inputs = [info.name for info in loaded.get_input_vstream_infos()]
            outputs = [info.name for info in loaded.get_output_vstream_infos()]
        return inputs or ["input"], outputs or ["output"]
    except Exception:
        return ["input"], ["output"]
