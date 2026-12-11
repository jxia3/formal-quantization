from dataclasses import dataclass
import torch
from torch.nn import functional

import artifacts
from config import Architecture, Quantization, QUANTIZATION_GROUP_SIZE, QUANTIZED_DIRECTORY, SEEDS

@dataclass
class QuantizedValues:
    values: torch.Tensor
    scale: torch.Tensor
    zero_point: torch.Tensor

def run(architecture: Architecture, methods: list[Quantization]) -> None:
    for seed in SEEDS:
        original = artifacts.load_original(architecture, seed)
        for method in methods:
            layers = [quantize_layer(layer, method) for layer in original]

            directory = artifacts.experiment_directory(QUANTIZED_DIRECTORY, architecture, method, seed)
            directory.mkdir(parents=True, exist_ok=True)
            temporary = directory / "model.pt.tmp"
            torch.save(layers, temporary)
            temporary.replace(directory / "model.pt")

            print(f"Quantized {architecture.name} ({method.value}, seed={seed})", flush=True)

def quantize_layer(layer: dict[str, torch.Tensor], method: Quantization) -> dict[str, torch.Tensor]:
    weight = layer["weight"]
    bias = layer["bias"]

    if method == Quantization.FP16:
        result = {"weight": weight.half(), "bias": bias.half()}
    elif method == Quantization.FP8:
        quantized = floating_quantization(weight)
        result = {"weight": quantized.values, "scale": quantized.scale, "bias": bias.half()}
    elif method == Quantization.INT8:
        quantized = integer_weight_quantization(weight, 8)
        result = {"weight": quantized.values, "scale": quantized.scale, "bias": bias.clone()}
    elif method == Quantization.INT4:
        quantized = integer_weight_quantization(group_weights(weight), 4)
        codes = quantized.values.reshape(weight.shape[0], -1)[:, :weight.shape[1]].contiguous()
        result = {"weight": codes, "scale": quantized.scale.squeeze(-1), "bias": bias.clone()}
    else:
        raise ValueError(f"Unsupported quantization method: {method}")

    if not all(torch.isfinite(value.float()).all() for value in result.values()):
        raise ValueError("Quantization produced non-finite parameters")
    return result

def floating_quantization(values: torch.Tensor) -> QuantizedValues:
    scale = positive_scale(values.abs().amax(dim=-1, keepdim=True), 448.0)
    codes = (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return QuantizedValues(codes, scale, torch.zeros_like(scale, dtype=torch.int32))

def integer_weight_quantization(values: torch.Tensor, bits: int) -> QuantizedValues:
    if bits not in (4, 8):
        raise ValueError("Integer weight quantization supports 4 or 8 bits")

    lower = -(2 ** (bits - 1))
    upper = 2 ** (bits - 1) - 1
    scale = positive_scale(values.abs().amax(dim=-1, keepdim=True), (upper - lower) / 2)

    codes = (values / scale).round().clamp(lower, upper).to(torch.int8)
    return QuantizedValues(codes, scale, torch.zeros_like(scale, dtype=torch.int32))

def integer_activation_quantization(values: torch.Tensor) -> QuantizedValues:
    lower = values.amin(dim=-1, keepdim=True).clamp(max=0)
    upper = values.amax(dim=-1, keepdim=True).clamp(min=0)

    scale = positive_scale(upper - lower, 255.0)
    zero_point = (-128 - (lower / scale).round()).clamp(-128, 127).to(torch.int32)
    zero_point = torch.where(upper == lower, torch.zeros_like(zero_point), zero_point)

    codes = ((values / scale).round() + zero_point).clamp(-128, 127).to(torch.int8)
    return QuantizedValues(codes, scale, zero_point)

def positive_scale(magnitude: torch.Tensor, divisor: float) -> torch.Tensor:
    if not torch.isfinite(magnitude).all() or (magnitude < 0).any():
        raise ValueError("Quantization magnitudes must be finite and nonnegative")

    scale = magnitude / divisor
    if ((magnitude != 0) & (scale == 0)).any():
        raise ValueError("Quantization scale underflowed")
    return torch.where(magnitude == 0, torch.ones_like(scale), scale)

def group_weights(weight: torch.Tensor) -> torch.Tensor:
    padding = (-weight.shape[1]) % QUANTIZATION_GROUP_SIZE
    padded = functional.pad(weight, (0, padding))
    return padded.reshape(weight.shape[0], -1, QUANTIZATION_GROUP_SIZE)

def load(architecture: Architecture, method: Quantization, seed: int) -> list[dict[str, torch.Tensor]]:
    path = artifacts.experiment_directory(QUANTIZED_DIRECTORY, architecture, method, seed) / "model.pt"
    layers = torch.load(path, map_location="cpu", weights_only=True)
    if len(layers) != len(architecture.layers) - 1:
        raise ValueError(f"Unexpected number of layers in {path}")

    weight_dtype = {
        Quantization.FP16: torch.float16,
        Quantization.FP8: torch.float8_e4m3fn,
        Quantization.INT8: torch.int8,
        Quantization.INT4: torch.int8,
    }[method]
    bias_dtype = torch.float16 if method in (Quantization.FP16, Quantization.FP8) else torch.float32

    for layer, input_size, output_size in zip(layers, architecture.layers, architecture.layers[1:]):
        artifacts.validate_tensor(layer["weight"], (output_size, input_size), weight_dtype)
        artifacts.validate_tensor(layer["bias"], (output_size,), bias_dtype)

        if method != Quantization.FP16:
            scale_count = (input_size + QUANTIZATION_GROUP_SIZE - 1) // QUANTIZATION_GROUP_SIZE
            scale_shape = (output_size, scale_count if method == Quantization.INT4 else 1)
            artifacts.validate_tensor(layer["scale"], scale_shape, torch.float32)
            if not (layer["scale"] > 0).all():
                raise ValueError("Weight scales must be positive")

        if method == Quantization.INT4 and not ((layer["weight"] >= -8) & (layer["weight"] <= 7)).all():
            raise ValueError("INT4 weight codes must lie in [-8, 7]")

    return layers

def reconstructed_weight(layer: dict[str, torch.Tensor], method: Quantization) -> torch.Tensor:
    # FP64 stores scale/code products exactly for diagnostics and rational export.
    weight = layer["weight"].double()
    if method == Quantization.FP16:
        return weight

    scale = layer["scale"].double()
    if method == Quantization.INT4:
        scale = scale.repeat_interleave(QUANTIZATION_GROUP_SIZE, dim=1)[:, :weight.shape[1]]
    return weight * scale
