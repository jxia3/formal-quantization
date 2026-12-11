from dataclasses import dataclass
import json
import matplotlib
from matplotlib import pyplot
from matplotlib.axes import Axes
from matplotlib.transforms import blended_transform_factory
import numpy
from pathlib import Path

import artifacts
from config import (
    Architecture,
    ARCHITECTURES,
    EVALUATION_DIRECTORY,
    PLOT_DIRECTORY,
    Quantization,
    SearchMode,
    SEEDS,
    VERIFICATION_DIRECTORY,
    Verifier,
)

matplotlib.use("Agg")

PALETTE_COLORS = [matplotlib.colors.to_hex(color) for color in matplotlib.colormaps["Set2"].colors]
ORIGINAL_COLOR = PALETTE_COLORS[0]
EMPIRICAL_ERROR_COLOR = PALETTE_COLORS[0]
SEARCH_COLORS = {
    SearchMode.QUANTIZED: PALETTE_COLORS[1],
    SearchMode.EXACT: PALETTE_COLORS[2],
}
CERTIFICATE_COLOR = PALETTE_COLORS[6]
QUANTIZATION_COLORS = {
    Quantization.FP16: PALETTE_COLORS[1],
    Quantization.FP8: PALETTE_COLORS[2],
    Quantization.INT8: PALETTE_COLORS[3],
    Quantization.INT4: PALETTE_COLORS[4],
}
VERIFIER_COLORS = {
    Verifier.MAGNITUDE: PALETTE_COLORS[3],
    Verifier.INTERVAL: PALETTE_COLORS[4],
    Verifier.SYMBOLIC: PALETTE_COLORS[5],
}

@dataclass
class BarSeries:
    label: str
    color: str
    values: list[list[float]]
    timeouts: list[int] | None = None

def run() -> None:
    evaluations = {method: read_results(EVALUATION_DIRECTORY, method) for method in Quantization}
    example_count = validate_evaluations(evaluations)
    summary = json.loads((VERIFICATION_DIRECTORY / "summary.json").read_text(encoding="utf-8"))
    plot_classification_error(evaluations, example_count)

    for method, evaluation in evaluations.items():
        verification = read_results(VERIFICATION_DIRECTORY, method)
        plot_errors(evaluation, verification, method)
        if method == Quantization.FP16:
            plot_search_examples(evaluation, method)
        plot_runtime(verification, method, summary)
        print(f"Plotted {method.value}", flush=True)

def read_results(root: Path, method: Quantization) -> list[list[dict]]:
    results = []
    for architecture in ARCHITECTURES:
        measurements = []
        for seed in SEEDS:
            path = artifacts.experiment_directory(root, architecture, method, seed) / "result.json"
            measurements.append(json.loads(path.read_text(encoding="utf-8")))
        results.append(measurements)

    return results

def validate_evaluations(evaluations: dict[Quantization, list[list[dict]]]) -> int:
    reference = evaluations[next(iter(Quantization))]
    example_counts = set()
    for evaluation in evaluations.values():
        for expected_seeds, measured_seeds in zip(reference, evaluation):
            for expected, measured in zip(expected_seeds, measured_seeds):
                example_counts.add(measured["num_examples"])
                if expected["original"] != measured["original"]:
                    raise ValueError("Original-model evaluations disagree across quantization methods")

    if len(example_counts) != 1 or next(iter(example_counts)) <= 0:
        raise ValueError("Evaluations must use the same nonempty test set")

    return example_counts.pop()

def plot_classification_error(evaluations: dict[Quantization, list[list[dict]]], example_count: int) -> None:
    reference = evaluations[next(iter(Quantization))]
    series = [BarSeries(
        "FP32", ORIGINAL_COLOR,
        [[100 * (1 - entry["original"]["accuracy"]) for entry in seeds] for seeds in reference],
    )]
    for method, evaluation in evaluations.items():
        series.append(BarSeries(
            method.value.upper(), QUANTIZATION_COLORS[method],
            [[100 * (1 - entry["quantized"]["accuracy"]) for entry in seeds] for seeds in evaluation],
        ))

    plot_bars(
        series,
        "MNIST classification error",
        f"{example_count:,} test images \u2022 {len(SEEDS)} seeds \u2022 Mean \u00b1 SD",
        "Classification error (%)",
        PLOT_DIRECTORY / "classification_error",
        percentage=True,
    )

def plot_errors(evaluation: list[list[dict]], verification: list[list[dict]], method: Quantization) -> None:
    name = method.value.upper()
    series = [
        BarSeries(
            "Mean empirical error", EMPIRICAL_ERROR_COLOR,
            [[entry["logit_error"]["mean"] for entry in seeds] for seeds in evaluation],
        ),
    ]

    series.extend(
        BarSeries(
            f"Search ({mode.value})", SEARCH_COLORS[mode],
            [
                [entry["input_search"][mode.value]["maximum_logit_error"] for entry in seeds]
                for seeds in evaluation
            ],
        )
        for mode in SearchMode
    )

    series.extend(
        BarSeries(
            verifier.value.capitalize(), VERIFIER_COLORS[verifier],
            [[verification_bound(entry, verifier) for entry in seeds] for seeds in verification],
        )
        for verifier in Verifier
    )
    original_magnitude = output_magnitude(evaluation, "original")

    plot_bars(
        series,
        f"{name} quantization: output error and verified bounds",
        f"{len(SEEDS)} seeds \u2022 Mean \u00b1 SD \u2022 "
        f"Mean |output|: FP32 {original_magnitude:.3g}",
        "Logit error",
        PLOT_DIRECTORY / f"{method.value}_error",
        logarithmic=True,
        split_after=3,
    )

def plot_runtime(verification: list[list[dict]], method: Quantization, summary: dict) -> None:
    timeout_seconds = summary["timeout_seconds"]
    if not numpy.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Verification timeout must be finite and positive")

    series = []
    for verifier in Verifier:
        measurements = [[entry.get(verifier.value, {}) for entry in seeds] for seeds in verification]
        series.append(BarSeries(
            verifier.value.capitalize(), VERIFIER_COLORS[verifier],
            [[observed_runtime(entry, timeout_seconds) for entry in seeds] for seeds in measurements],
            [sum(entry.get("status") == "timeout" for entry in seeds) for seeds in measurements],
        ))

    certificate_timeout = summary["certificate_timeout_seconds"]
    certificates = [[entry.get("rounding_certificate", {}) for entry in seeds] for seeds in verification]
    series.append(BarSeries(
        "Rounding certificate", CERTIFICATE_COLOR,
        [[observed_runtime(entry, certificate_timeout) for entry in seeds] for seeds in certificates],
        [sum(entry.get("status") == "timeout" for entry in seeds) for seeds in certificates],
    ))

    subtitle = f"{len(SEEDS)} seeds \u2022 Mean \u00b1 SD \u2022 Wall-clock time"
    if any(any(entry.timeouts or []) for entry in series):
        subtitle += "\nHatched bars include timeouts (TO)"

    plot_bars(
        series,
        f"{method.value.upper()} quantization: verification runtime",
        subtitle,
        "Wall time (s)",
        PLOT_DIRECTORY / f"{method.value}_runtime",
        logarithmic=True,
    )

def plot_search_examples(evaluation: list[list[dict]], method: Quantization) -> None:
    figure, axes = pyplot.subplots(1, len(SearchMode), figsize=(10, 6))
    try:
        figure.subplots_adjust(left=0.04, right=0.96, bottom=0.18, top=0.80, wspace=0.15)
        figure.suptitle(
            f"{method.value.upper()} quantization: search examples",
            fontsize=23, fontweight="bold",
        )

        for axis, mode in zip(axes, SearchMode):
            candidates = [
                (architecture, seed, entry["input_search"][mode.value])
                for architecture, measurements in zip(ARCHITECTURES, evaluation)
                for seed, entry in zip(SEEDS, measurements)
            ]
            architecture, seed, measurement = max(
                candidates, key=lambda candidate: candidate[2]["maximum_logit_error"],
            )
            pixels = numpy.asarray(measurement["input"], dtype=float)
            if pixels.shape != (28 * 28,) or not numpy.isfinite(pixels).all():
                raise ValueError("Search examples must contain 784 finite pixel values")
            if ((pixels < 0) | (pixels > 1)).any():
                raise ValueError("Search example pixels must lie between zero and one")

            axis.imshow(pixels.reshape(28, 28), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axis.set_title(f"Search ({mode.value})", fontsize=18, pad=12)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color(SEARCH_COLORS[mode])
                spine.set_linewidth(3)

            network_label = architecture_label(architecture).splitlines()[0]
            axis.set_xlabel(
                f"Network: {network_label} \u2022 Seed {seed}\n"
                f"Maximum logit error: {measurement['maximum_logit_error']:.5g}",
                fontsize=15, labelpad=12,
            )

        PLOT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        figure.savefig(PLOT_DIRECTORY / f"{method.value}_search_examples.png", dpi=180)
    finally:
        pyplot.close(figure)

def plot_bars(
    series: list[BarSeries],
    title: str,
    subtitle: str,
    vertical_label: str,
    destination: Path,
    logarithmic: bool = False,
    percentage: bool = False,
    split_after: int | None = None,
) -> None:
    figure, axis = pyplot.subplots(figsize=(15, 8), layout="constrained")
    try:
        # Center the headings over the plot area.
        title_transform = blended_transform_factory(axis.transAxes, figure.transFigure)
        figure.suptitle(title, fontsize=23, fontweight="bold", transform=title_transform)
        positive_means = draw_bars(axis, series, percentage, split_after)
        axis.set_title(subtitle, fontsize=15, color="#444444", pad=55)

        axis.set_xticks(
            numpy.arange(len(ARCHITECTURES)),
            [architecture_label(architecture) for architecture in ARCHITECTURES],
        )
        axis.set_xlim(-0.6, len(ARCHITECTURES) - 0.4)
        axis.set_xlabel("Network architecture", fontsize=18, labelpad=14)
        axis.set_ylabel(vertical_label, fontsize=18, labelpad=12)
        axis.tick_params(axis="both", labelsize=15)
        axis.tick_params(axis="x", length=0, pad=10)

        axis.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=len(series), frameon=False,
            fontsize=15, handlelength=1.4, handletextpad=0.5, columnspacing=1.1,
        )

        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)

        if logarithmic:
            threshold = min(positive_means) / 10 if positive_means else 1.0
            axis.set_yscale("symlog", linthresh=threshold)
        axis.margins(y=0.18)
        axis.set_ylim(bottom=0)

        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination.with_suffix(".png"), dpi=180)
    finally:
        pyplot.close(figure)

def draw_bars(axis: Axes, series: list[BarSeries], percentage: bool, split_after: int | None) -> list[float]:
    positions = numpy.arange(len(ARCHITECTURES))
    gap = 0.04 if split_after is not None else 0.0
    width = (0.9 - gap) / len(series)
    positive_means = []
    for index, entry in enumerate(series):
        values = numpy.asarray(entry.values, dtype=float)
        if values.shape != (len(ARCHITECTURES), len(SEEDS)):
            raise ValueError("Expected one measurement per architecture and seed")
        if numpy.isinf(values).any() or (values[numpy.isfinite(values)] < 0).any():
            raise ValueError("Plot measurements must be finite and nonnegative")

        complete = numpy.isfinite(values).all(axis=1)
        means = values[complete].mean(axis=1)
        deviations = values[complete].std(axis=1, ddof=1) if len(SEEDS) > 1 else numpy.zeros_like(means)
        positive_means.extend(means[means > 0].tolist())

        offset = (index - (len(series) - 1) / 2) * width
        if split_after is not None:
            offset += -gap / 2 if index < split_after else gap / 2

        bars = axis.bar(
            positions[complete] + offset, means, width,
            label=entry.label, color=entry.color, yerr=deviations,
            capsize=2, error_kw={"linewidth": 1},
        )

        labels = [f"{mean:.2f}" if percentage else f"{mean:.3g}" for mean in means]
        for label_index, (bar, position) in enumerate(zip(bars, numpy.flatnonzero(complete))):
            if entry.timeouts is not None and entry.timeouts[position]:
                bar.set_hatch("///")
                bar.set_edgecolor("#333333")
                labels[label_index] += f"\n{entry.timeouts[position]}/{len(SEEDS)} TO"
        axis.bar_label(bars, labels=labels, padding=6, fontsize=10, rotation=90)

        for position in numpy.flatnonzero(~complete):
            axis.text(
                positions[position] + offset, 0.02, "Missing",
                transform=axis.get_xaxis_transform(), ha="center", rotation=90, fontsize=10,
            )

    return positive_means

def architecture_label(architecture: Architecture) -> str:
    widths = architecture.layers[1:-1]
    if not widths:
        return "Linear\nNo hidden layers"

    label = " \u00d7 ".join(str(width) for width in widths)
    layer_description = "1 hidden layer" if len(widths) == 1 else f"{len(widths)} hidden layers"
    neuron_description = (
        f"{widths[0]} neurons each" if len(set(widths)) == 1 else "Neurons per layer shown above"
    )
    if len(widths) == 1:
        neuron_description = f"{widths[0]} neurons"

    return f"{label}\n{layer_description}\n{neuron_description}"

def output_magnitude(evaluation: list[list[dict]], model: str) -> float:
    magnitudes = [
        entry["activations"][f"linear_{len(architecture.layers) - 2}"][f"{model}_mean_magnitude"]
        for architecture, seeds in zip(ARCHITECTURES, evaluation) for entry in seeds
    ]
    return float(numpy.mean(magnitudes))

def verification_bound(result: dict, verifier: Verifier) -> float:
    measurement = result.get(verifier.value, {})
    return measurement["bound"] if measurement.get("status") == "ok" else float("nan")

def observed_runtime(measurement: dict, timeout_seconds: float) -> float:
    status = measurement.get("status")
    if status not in ("ok", "timeout"):
        return float("nan")

    seconds = measurement["seconds"]
    if not numpy.isfinite(seconds) or seconds <= 0:
        raise ValueError("Verifier runtime must be finite and positive")
    return min(seconds, timeout_seconds) if status == "timeout" else seconds
