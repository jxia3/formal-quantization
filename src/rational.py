from dataclasses import dataclass
from fractions import Fraction
import torch

@dataclass
class RationalLayer:
    weight: list[list[Fraction]]
    bias: list[Fraction]

def from_tensors(layers: list[dict[str, torch.Tensor]]) -> list[RationalLayer]:
    # Convert binary floating-point values directly to exact fractions.
    return [
        RationalLayer(
            weight=[[Fraction(value) for value in row] for row in layer["weight"].tolist()],
            bias=[Fraction(value) for value in layer["bias"].tolist()],
        )
        for layer in layers
    ]

def measure_error(
    inputs: torch.Tensor,
    original: list[RationalLayer],
    quantized: list[RationalLayer],
) -> dict:
    values = [Fraction(value) for value in inputs.tolist()]
    original_logits = forward(original, values)
    quantized_logits = forward(quantized, values)
    if not original_logits or len(original_logits) != len(quantized_logits):
        raise ValueError("Rational comparison requires matching, nonempty network outputs")

    error = max(abs(first - second) for first, second in zip(original_logits, quantized_logits))

    return {
        "maximum_logit_error": float(error),
        "exact_error": {"numerator": str(error.numerator), "denominator": str(error.denominator)},
        "input": inputs.tolist(),
        "original_logits": [float(value) for value in original_logits],
        "quantized_logits": [float(value) for value in quantized_logits],
    }

def forward(layers: list[RationalLayer], inputs: list[Fraction]) -> list[Fraction]:
    values = inputs
    for index, layer in enumerate(layers):
        if len(layer.weight) != len(layer.bias) or any(len(row) != len(values) for row in layer.weight):
            raise ValueError("Rational inference received incompatible layer dimensions")

        values = [
            sum((weight * value for weight, value in zip(row, values)), bias)
            for row, bias in zip(layer.weight, layer.bias)
        ]
        if index < len(layers) - 1:
            values = [max(Fraction(0), value) for value in values]

    return values
