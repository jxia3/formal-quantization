from dataclasses import dataclass
from fractions import Fraction
from functools import partial
import time
import torch
from torch.nn import functional
from typing import Callable

from config import (
    OUTPUT_SIZE,
    Quantization,
    SEARCH_SEED,
    SEARCH_STARTS,
    SEARCH_STEP_SIZES,
    SEARCH_STEPS,
    SearchMode,
)
import inference
import rational

@dataclass
class SearchProblem:
    difference: Callable[[torch.Tensor], torch.Tensor]
    measure: Callable[[torch.Tensor], dict]
    dtype: torch.dtype

def run(
    original: list[dict[str, torch.Tensor]],
    quantized: list[dict[str, torch.Tensor]],
    method: Quantization,
    test_inputs: torch.Tensor,
    test_errors: dict[SearchMode, torch.Tensor],
    seed: int,
) -> dict:
    problems = create_problems(original, quantized, method)
    random_seed = SEARCH_SEED + seed

    return {
        mode.value: run_search(problem, test_inputs, test_errors[mode], random_seed)
        for mode, problem in problems.items()
    }

def run_search(
    problem: SearchProblem,
    test_inputs: torch.Tensor,
    test_errors: torch.Tensor,
    seed: int,
) -> dict:
    started = time.perf_counter()
    inputs = create_initial_inputs(test_inputs, test_errors, seed).to(problem.dtype)
    best_input = maximize_error(problem.difference, inputs)

    # Score the search candidate and worst test example again.
    # Exact search uses rational arithmetic here after FP64 optimization.
    test_input = test_inputs[test_errors.argmax()].to(problem.dtype)
    measurements = []
    for candidate in (best_input, test_input):
        if not torch.isfinite(candidate).all() or not ((candidate >= 0) & (candidate <= 1)).all():
            raise ValueError("The search witness must lie in the unit input box")
        measurements.append(problem.measure(candidate))

    result = max(measurements, key=measured_error)
    result.update({
        "starts": SEARCH_STARTS,
        "updates": SEARCH_STEPS,
        "seed": seed,
        "seconds": time.perf_counter() - started,
    })

    return result

def create_problems(
    original: list[dict[str, torch.Tensor]],
    quantized: list[dict[str, torch.Tensor]],
    method: Quantization,
) -> dict[SearchMode, SearchProblem]:
    reference = inference.high_precision_layers(original)
    parameters = inference.high_precision_layers(quantized, method)
    surrogate = [{name: value.float() for name, value in layer.items()} for layer in parameters]

    return {
        SearchMode.QUANTIZED: SearchProblem(
            difference=partial(
                quantized_difference, original=original, quantized=quantized,
                reconstructed=surrogate, method=method,
            ),
            measure=partial(measure_quantized_error, original=original, quantized=quantized, method=method),
            dtype=torch.float32,
        ),
        SearchMode.EXACT: SearchProblem(
            difference=partial(parameter_difference, original=reference, quantized=parameters),
            measure=partial(
                rational.measure_error, original=rational.from_tensors(reference),
                quantized=rational.from_tensors(parameters),
            ),
            dtype=torch.float64,
        ),
    }

def create_initial_inputs(test_inputs: torch.Tensor, test_errors: torch.Tensor, seed: int) -> torch.Tensor:
    example_count = 2 * OUTPUT_SIZE
    if (
        SEARCH_STARTS <= example_count
        or SEARCH_STARTS % example_count != 0
        or len(test_inputs) < example_count
    ):
        raise ValueError("The search requires test starts and additional random starts")
    if len(test_inputs) != len(test_errors) or SEARCH_STEPS <= 0:
        raise ValueError("Invalid input-search configuration")

    examples = test_inputs[test_errors.topk(example_count).indices]
    generator = torch.Generator().manual_seed(seed)
    random_inputs = torch.rand(SEARCH_STARTS - example_count, test_inputs.shape[1], generator=generator)

    # Give each output and sign both uniform and binary starting points.
    for start in range(example_count, len(random_inputs), 2 * example_count):
        stop = start + example_count
        random_inputs[start:stop] = (random_inputs[start:stop] > 0.5).float()

    return torch.cat((examples, random_inputs))

def maximize_error(
    difference: Callable[[torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
) -> torch.Tensor:
    # Search both signs of each output error from multiple starting points.
    positions = torch.arange(len(inputs))
    targets = positions % OUTPUT_SIZE
    directions = torch.where((positions // OUTPUT_SIZE) % 2 == 0, 1.0, -1.0)
    best_input = inputs[0].clone()
    maximum_error = -1.0

    for step in range(SEARCH_STEPS + 1):
        inputs.requires_grad_(True)
        differences = difference(inputs)
        errors = differences.detach().abs().amax(dim=1)
        if not torch.isfinite(errors).all():
            raise ValueError("The input search produced a non-finite error")

        best_index = errors.argmax()
        if errors[best_index].item() > maximum_error:
            maximum_error = errors[best_index].item()
            best_input = inputs[best_index].detach().clone()

        if step == SEARCH_STEPS:
            break

        objective = (differences[positions, targets] * directions).sum()
        gradient, = torch.autograd.grad(objective, inputs)
        if not torch.isfinite(gradient).all():
            raise ValueError("The input search produced a non-finite gradient")

        phase = min(2, 4 * step // SEARCH_STEPS)
        inputs = (inputs.detach() + SEARCH_STEP_SIZES[phase] * gradient.sign()).clamp(0, 1)

    return best_input

def quantized_difference(
    inputs: torch.Tensor,
    original: list[dict[str, torch.Tensor]],
    quantized: list[dict[str, torch.Tensor]],
    reconstructed: list[dict[str, torch.Tensor]],
    method: Quantization,
) -> torch.Tensor:
    original_logits = inference.forward(original, inputs).logits
    quantized_logits = surrogate_forward(quantized, reconstructed, inputs, method)
    return original_logits.double() - quantized_logits.double()

def parameter_difference(
    inputs: torch.Tensor,
    original: list[dict[str, torch.Tensor]],
    quantized: list[dict[str, torch.Tensor]],
) -> torch.Tensor:
    return inference.forward(original, inputs).logits - inference.forward(quantized, inputs).logits

def surrogate_forward(
    layers: list[dict[str, torch.Tensor]],
    reconstructed: list[dict[str, torch.Tensor]],
    inputs: torch.Tensor,
    method: Quantization,
) -> torch.Tensor:
    # Simulate deployment in the forward pass and use reconstructed weights for gradients.
    values = inputs
    if method in (Quantization.FP16, Quantization.FP8):
        values = values.detach().half().float() + (values - values.detach())

    for index, layer in enumerate(layers):
        with torch.no_grad():
            actual = inference.quantized_linear(values.detach(), layer, method)

        proxy = functional.linear(values, reconstructed[index]["weight"], reconstructed[index]["bias"])
        values = actual + (proxy - proxy.detach())
        if index < len(layers) - 1:
            values = values.relu()

    return values

@torch.inference_mode()
def measure_quantized_error(
    inputs: torch.Tensor,
    original: list[dict[str, torch.Tensor]],
    quantized: list[dict[str, torch.Tensor]],
    method: Quantization,
) -> dict:
    original_logits = inference.forward(original, inputs.unsqueeze(0)).logits[0]
    quantized_logits = inference.forward(quantized, inputs.unsqueeze(0), method).logits[0]

    return {
        "maximum_logit_error": (original_logits.double() - quantized_logits.double()).abs().max().item(),
        "input": inputs.tolist(),
        "original_logits": original_logits.tolist(),
        "quantized_logits": quantized_logits.tolist(),
    }

def measured_error(measurement: dict) -> Fraction:
    exact = measurement.get("exact_error")
    if exact is None:
        return Fraction(measurement["maximum_logit_error"])
    return Fraction(int(exact["numerator"]), int(exact["denominator"]))
