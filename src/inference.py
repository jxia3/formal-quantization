from dataclasses import dataclass
import torch
from torch.nn import functional

from config import Quantization, QUANTIZATION_GROUP_SIZE
import quantize

@dataclass
class NetworkOutput:
    logits: torch.Tensor
    activations: dict[str, torch.Tensor]

def forward(
    layers: list[dict[str, torch.Tensor]],
    inputs: torch.Tensor,
    method: Quantization | None = None,
) -> NetworkOutput:
    values = inputs
    if method in (Quantization.FP16, Quantization.FP8):
        values = values.half().float()

    activations = {"input": values}
    for index, layer in enumerate(layers):
        if method is None:
            values = functional.linear(values, layer["weight"], layer["bias"])
        else:
            values = quantized_linear(values, layer, method)
        activations[f"linear_{index}"] = values

        if index < len(layers) - 1:
            values = values.relu()
            activations[f"relu_{index}"] = values

    if not torch.isfinite(values).all():
        raise ValueError("Inference produced non-finite outputs")

    return NetworkOutput(values, activations)

def quantized_linear(
    values: torch.Tensor,
    layer: dict[str, torch.Tensor],
    method: Quantization,
) -> torch.Tensor:
    if method == Quantization.FP16:
        output = functional.linear(values, layer["weight"].float(), layer["bias"].float())
        return output.half().float()

    if method == Quantization.FP8:
        activation = quantize.floating_quantization(values)
        accumulator = activation.values.float() @ layer["weight"].float().T
        scale = activation.scale * layer["scale"].T
        output = accumulator * scale + layer["bias"].float()
        return output.half().float()

    return integer_linear(values, layer, method)

def integer_linear(
    values: torch.Tensor,
    layer: dict[str, torch.Tensor],
    method: Quantization,
) -> torch.Tensor:
    activation = quantize.integer_activation_quantization(values)
    centered = activation.values.to(torch.int32) - activation.zero_point

    if method == Quantization.INT8:
        accumulator = integer_product(centered, layer["weight"])
        scale = activation.scale * layer["scale"].T
        return accumulator.float() * scale + layer["bias"]

    if method != Quantization.INT4:
        raise ValueError(f"Expected an integer quantization method, received {method}")

    output = torch.zeros(values.shape[0], layer["weight"].shape[0], dtype=torch.float32)
    for group_index, start in enumerate(range(0, values.shape[1], QUANTIZATION_GROUP_SIZE)):
        stop = min(start + QUANTIZATION_GROUP_SIZE, values.shape[1])
        accumulator = integer_product(centered[:, start:stop], layer["weight"][:, start:stop])
        scale = activation.scale * layer["scale"][:, group_index].unsqueeze(0)
        output += accumulator.float() * scale

    return output + layer["bias"]

def integer_product(activations: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    # FP64 matrix multiplication is exact for these integer codes. Each partial
    # sum has magnitude at most input_size * 255 * 128, which must fit in INT32.
    if weights.shape[1] * 255 * 128 > torch.iinfo(torch.int32).max:
        raise ValueError("The integer accumulator may overflow INT32")

    return (activations.double() @ weights.double().T).to(torch.int32)

def high_precision_layers(
    layers: list[dict[str, torch.Tensor]],
    method: Quantization | None = None,
) -> list[dict[str, torch.Tensor]]:
    return [
        {
            "weight": (
                layer["weight"].double() if method is None else quantize.reconstructed_weight(layer, method)
            ),
            "bias": layer["bias"].double(),
        }
        for layer in layers
    ]
