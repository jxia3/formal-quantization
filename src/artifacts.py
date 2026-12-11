import json
from pathlib import Path
import torch
from typing import Any

from config import Architecture, MODELS_DIRECTORY, Quantization

def experiment_directory(
    root: Path,
    architecture: Architecture,
    method: Quantization,
    seed: int,
) -> Path:
    return root / method.value / architecture.name / f"seed_{seed}"

def original_path(architecture: Architecture, seed: int) -> Path:
    return MODELS_DIRECTORY / architecture.name / f"seed_{seed}" / "model.pt"

def load_original(architecture: Architecture, seed: int) -> list[dict[str, torch.Tensor]]:
    path = original_path(architecture, seed)
    parameters = torch.load(path, map_location="cpu", weights_only=True)

    expected_keys = {
        f"{2 * index}.{name}"
        for index in range(len(architecture.layers) - 1)
        for name in ("weight", "bias")
    }
    if set(parameters) != expected_keys:
        raise ValueError(f"Checkpoint layers do not match {architecture.name}: {path}")

    layers = []
    for index, (input_size, output_size) in enumerate(zip(architecture.layers, architecture.layers[1:])):
        weight = parameters[f"{2 * index}.weight"]
        bias = parameters[f"{2 * index}.bias"]
        validate_tensor(weight, (output_size, input_size), torch.float32)
        validate_tensor(bias, (output_size,), torch.float32)
        layers.append({"weight": weight, "bias": bias})

    return layers

def validate_tensor(tensor: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> None:
    if tensor.shape != shape or tensor.dtype != dtype:
        raise ValueError(f"Expected {shape} with dtype {dtype}, received {tensor.shape} with {tensor.dtype}")

    if not torch.isfinite(tensor.float()).all():
        raise ValueError("Parameters must be finite")

def write_json(path: Path, value: Any, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    contents = json.dumps(
        value,
        indent=None if compact else 2,
        separators=(",", ":") if compact else None,
        allow_nan=False,
    )

    temporary.write_text(contents + "\n", encoding="utf-8")
    temporary.replace(path)
