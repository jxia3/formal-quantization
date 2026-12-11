from dataclasses import dataclass, field
import torch
from torch.nn import functional
from torch.utils.data import DataLoader, TensorDataset

import artifacts
from config import Architecture, EVALUATION_DIRECTORY, Quantization, SearchMode, SEEDS, TEST_BATCH_SIZE
import inference
import quantize
import search

@dataclass
class ActivationMetrics:
    value_count: int = 0
    original_magnitude_sum: float = 0.0
    original_maximum_magnitude: float = 0.0
    quantized_magnitude_sum: float = 0.0
    quantized_maximum_magnitude: float = 0.0
    absolute_error_sum: float = 0.0
    maximum_absolute_error: float = 0.0
    original_zero_count: int = 0
    quantized_zero_count: int = 0
    positive_phase_disagreement_count: int = 0

    def update(self, original: torch.Tensor, quantized: torch.Tensor) -> None:
        original = original.double()
        quantized = quantized.double()
        original_magnitude = original.abs()
        quantized_magnitude = quantized.abs()
        error = (original - quantized).abs()

        self.value_count += original.numel()
        self.original_magnitude_sum += original_magnitude.sum().item()
        self.original_maximum_magnitude = max(
            self.original_maximum_magnitude, original_magnitude.max().item(),
        )

        self.quantized_magnitude_sum += quantized_magnitude.sum().item()
        self.quantized_maximum_magnitude = max(
            self.quantized_maximum_magnitude, quantized_magnitude.max().item(),
        )

        self.absolute_error_sum += error.sum().item()
        self.maximum_absolute_error = max(self.maximum_absolute_error, error.max().item())

        self.original_zero_count += int((original == 0).sum().item())
        self.quantized_zero_count += int((quantized == 0).sum().item())
        self.positive_phase_disagreement_count += int(((original > 0) != (quantized > 0)).sum().item())

    def summarize(self) -> dict[str, float]:
        return {
            "original_mean_magnitude": self.original_magnitude_sum / self.value_count,
            "original_maximum_magnitude": self.original_maximum_magnitude,
            "quantized_mean_magnitude": self.quantized_magnitude_sum / self.value_count,
            "quantized_maximum_magnitude": self.quantized_maximum_magnitude,
            "mean_absolute_error": self.absolute_error_sum / self.value_count,
            "maximum_absolute_error": self.maximum_absolute_error,
            "original_zero_fraction": self.original_zero_count / self.value_count,
            "quantized_zero_fraction": self.quantized_zero_count / self.value_count,
            "positive_phase_disagreement_fraction": self.positive_phase_disagreement_count / self.value_count,
        }

@dataclass
class ClassificationMetrics:
    total_loss: float = 0.0
    correct_count: int = 0
    example_count: int = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        self.total_loss += functional.cross_entropy(logits, targets, reduction="sum").item()
        self.correct_count += int((logits.argmax(dim=1) == targets).sum().item())
        self.example_count += targets.shape[0]

    def summarize(self) -> dict[str, float]:
        return {
            "loss": self.total_loss / self.example_count,
            "accuracy": self.correct_count / self.example_count,
        }

@dataclass
class ErrorMetrics:
    absolute_error_sum: float = 0.0
    output_value_count: int = 0
    prediction_disagreement_count: int = 0
    logit_errors: list[torch.Tensor] = field(default_factory=list)
    parameter_logit_errors: list[torch.Tensor] = field(default_factory=list)
    deployment_parameter_errors: list[torch.Tensor] = field(default_factory=list)

    def update(
        self,
        original: torch.Tensor,
        quantized: torch.Tensor,
        reference: torch.Tensor,
        parameters: torch.Tensor,
    ) -> None:
        original = original.double()
        quantized = quantized.double()
        absolute_error = (original - quantized).abs()

        self.logit_errors.append(absolute_error.amax(dim=1))
        self.parameter_logit_errors.append((reference - parameters).abs().amax(dim=1))
        self.deployment_parameter_errors.append((quantized - parameters).abs().amax(dim=1))

        self.absolute_error_sum += absolute_error.sum().item()
        self.output_value_count += absolute_error.numel()
        self.prediction_disagreement_count += int(
            (original.argmax(dim=1) != quantized.argmax(dim=1)).sum().item(),
        )

    def summarize(self, quantized_errors: torch.Tensor, parameter_errors: torch.Tensor) -> dict:
        return {
            "prediction_disagreement_fraction": self.prediction_disagreement_count / quantized_errors.numel(),
            "logit_error": error_summary(quantized_errors),
            "mean_absolute_coordinate_error": self.absolute_error_sum / self.output_value_count,
            "per_example_maximum_logit_error": quantized_errors.tolist(),
            "parameter_logit_error": error_summary(parameter_errors),
            "deployment_parameter_difference": error_summary(torch.cat(self.deployment_parameter_errors)),
        }

@dataclass
class EvaluationResult:
    metrics: dict
    search_errors: dict[SearchMode, torch.Tensor]

def run(architecture: Architecture, dataset: TensorDataset, methods: list[Quantization]) -> None:
    loader = DataLoader(dataset, batch_size=TEST_BATCH_SIZE, shuffle=False)
    for seed in SEEDS:
        original = artifacts.load_original(architecture, seed)
        for method in methods:
            quantized = quantize.load(architecture, method, seed)
            evaluation = evaluate_models(original, quantized, method, loader)
            result = evaluation.metrics
            result["input_search"] = search.run(
                original=original,
                quantized=quantized,
                method=method,
                test_inputs=dataset.tensors[0],
                test_errors=evaluation.search_errors,
                seed=seed,
            )

            directory = artifacts.experiment_directory(EVALUATION_DIRECTORY, architecture, method, seed)
            artifacts.write_json(directory / "result.json", result)

            print(
                f"Evaluated {architecture.name} ({method.value}, seed={seed}, "
                f"accuracy={result['quantized']['accuracy']:.3%}, "
                f"mean error={result['logit_error']['mean']:.6g})",
                flush=True,
            )

@torch.inference_mode()
def evaluate_models(
    original: list[dict[str, torch.Tensor]],
    quantized: list[dict[str, torch.Tensor]],
    method: Quantization,
    loader: DataLoader,
) -> EvaluationResult:
    # Evaluate both parameter-only networks in FP64 for test-set metrics.
    # Check search candidates separately with exact rationals.
    reference = inference.high_precision_layers(original)
    parameters = inference.high_precision_layers(quantized, method)
    original_metrics = ClassificationMetrics()
    quantized_metrics = ClassificationMetrics()
    error_metrics = ErrorMetrics()
    layer_metrics: dict[str, ActivationMetrics] = {}

    for inputs, targets in loader:
        original_output = inference.forward(original, inputs)
        quantized_output = inference.forward(quantized, inputs, method)
        reference_output = inference.forward(reference, inputs.double())
        parameter_output = inference.forward(parameters, inputs.double())

        original_metrics.update(original_output.logits, targets)
        quantized_metrics.update(quantized_output.logits, targets)
        error_metrics.update(
            original_output.logits, quantized_output.logits, reference_output.logits, parameter_output.logits,
        )

        for name, original_activation in original_output.activations.items():
            if name not in layer_metrics:
                layer_metrics[name] = ActivationMetrics()
            layer_metrics[name].update(original_activation, quantized_output.activations[name])

    if original_metrics.example_count == 0:
        raise ValueError("Evaluation requires a nonempty test set")

    quantized_errors = torch.cat(error_metrics.logit_errors)
    parameter_errors = torch.cat(error_metrics.parameter_logit_errors)
    metrics = {
        "num_examples": original_metrics.example_count,
        "original": original_metrics.summarize(),
        "quantized": quantized_metrics.summarize(),
        **error_metrics.summarize(quantized_errors, parameter_errors),
        "activations": {name: metrics.summarize() for name, metrics in layer_metrics.items()},
    }

    return EvaluationResult(metrics, {
        SearchMode.QUANTIZED: quantized_errors,
        SearchMode.EXACT: parameter_errors,
    })

def error_summary(logit_errors: torch.Tensor) -> dict[str, float]:
    return {
        "mean": logit_errors.mean().item(),
        "maximum": logit_errors.max().item(),
        "median": logit_errors.quantile(0.5).item(),
        "percentile_95": logit_errors.quantile(0.95).item(),
        "percentile_99": logit_errors.quantile(0.99).item(),
    }
