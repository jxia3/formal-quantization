from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import artifacts
from config import (
    Architecture,
    ARCHITECTURES,
    CERTIFICATE_TIMEOUT_SECONDS,
    Quantization,
    ROUNDING_GAP_RELATIVE_TOLERANCE,
    SEEDS,
    VERIFICATION_DIRECTORY,
    VERIFICATION_TIMEOUT_SECONDS,
    VERIFICATION_WORKERS,
    Verifier,
)
import quantize

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
# Lean's exact fractions can exceed Python's 4,300-digit conversion limit.
sys.set_int_max_str_digits(0)

def run_all() -> dict[str, int]:
    started = time.perf_counter()
    executable = build_executable()
    build_seconds = time.perf_counter() - started

    outcomes = {"ok": 0, "timeout": 0, "error": 0, "certified": 0, "uncertified": 0}
    with ThreadPoolExecutor(max_workers=VERIFICATION_WORKERS) as executor:
        futures = [
            executor.submit(run, architecture, seed, list(Quantization), executable)
            for architecture in ARCHITECTURES for seed in SEEDS
        ]
        for future in futures:
            for status, count in future.result().items():
                outcomes[status] += count

    elapsed_seconds = time.perf_counter() - started
    artifacts.write_json(VERIFICATION_DIRECTORY / "summary.json", {
        "seconds": elapsed_seconds,
        "build_seconds": build_seconds,
        "workers": VERIFICATION_WORKERS,
        "timeout_seconds": VERIFICATION_TIMEOUT_SECONDS,
        "certificate_timeout_seconds": CERTIFICATE_TIMEOUT_SECONDS,
        "rounding_gap_relative_tolerance": ROUNDING_GAP_RELATIVE_TOLERANCE,
        "outcomes": outcomes,
    })

    print(
        f"Verification: {outcomes['ok']} completed, {outcomes['timeout']} timed out, "
        f"{outcomes['error']} errors, {outcomes['certified']} rounding gaps certified, "
        f"{outcomes['uncertified']} uncertified "
        f"in {elapsed_seconds / 60:.2f} minutes.",
        flush=True,
    )
    return outcomes

def run(
    architecture: Architecture,
    seed: int,
    methods: list[Quantization],
    executable: Path,
) -> dict[str, int]:
    original_parameters = export_parameters(artifacts.load_original(architecture, seed), None)
    outcomes = {"ok": 0, "timeout": 0, "error": 0, "certified": 0, "uncertified": 0}
    for method in methods:
        directory = export_experiment(architecture, method, seed, original_parameters)
        description = f"{architecture.name} ({method.value}, seed={seed})"
        for status, count in verify_experiment(directory, executable, description).items():
            outcomes[status] += count

    return outcomes

def verify_experiment(directory: Path, executable: Path, description: str) -> dict[str, int]:
    # Recompute because saved results do not identify their input parameters.
    result = {}
    artifacts.write_json(directory / "result.json", result)
    outcomes = {"ok": 0, "timeout": 0, "error": 0}
    for verifier in Verifier:
        print(f"Verifying {description} ({verifier.value})", flush=True)
        measurement = run_verifier(executable, directory / "input.json", verifier)
        result[verifier.value] = measurement
        artifacts.write_json(directory / "result.json", result)

        outcomes[measurement["status"]] += 1
        print(
            f"{description} ({verifier.value}): {measurement['status']} ({measurement['seconds']:.2f}s)",
            flush=True,
        )

    print(f"Certifying rounding gap: {description}", flush=True)
    certificate = run_certificate(executable, directory / "input.json", result[Verifier.SYMBOLIC.value])
    result["rounding_certificate"] = certificate
    artifacts.write_json(directory / "result.json", result)
    outcomes["certified"] = int(certificate["status"] == "ok" and certificate["within_tolerance"])
    outcomes["uncertified"] = 1 - outcomes["certified"]
    print(
        f"{description} (rounding certificate): {certificate['status']} "
        f"({certificate['seconds']:.2f}s, relative gap={certificate.get('relative_gap_bound')})",
        flush=True,
    )

    return outcomes

def run_verifier(executable: Path, input_path: Path, verifier: Verifier) -> dict:
    result = run_calculation(executable, input_path, [verifier.value], VERIFICATION_TIMEOUT_SECONDS)
    if result["status"] != "ok":
        return result

    try:
        bound, exact_bound = parse_bound(result.pop("output"))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        return {
            "status": "error",
            "seconds": result["seconds"],
            "message": f"Invalid verifier output: {error}",
        }

    return {**result, "bound": bound, "exact_bound": exact_bound}

def run_certificate(executable: Path, input_path: Path, symbolic: dict) -> dict:
    if symbolic["status"] != "ok":
        return {"status": "error", "seconds": 0.0, "message": "Symbolic verification did not complete"}

    rounded = symbolic["exact_bound"]
    arguments = ["certificate", rounded["numerator"], rounded["denominator"]]
    result = run_calculation(executable, input_path, arguments, CERTIFICATE_TIMEOUT_SECONDS)
    if result["status"] != "ok":
        return result

    try:
        certificate = json.loads(result.pop("output"))
        values = {}
        for name in ("reference_lower", "reference_upper", "absolute_gap"):
            _, exact = parse_bound(json.dumps(certificate[name]))
            values[name] = Fraction(int(exact["numerator"]), int(exact["denominator"]))

        lower = values["reference_lower"]
        upper = values["reference_upper"]
        gap = values["absolute_gap"]
        rounded_value = Fraction(int(rounded["numerator"]), int(rounded["denominator"]))
        if lower > upper or gap != max(abs(rounded_value - lower), abs(rounded_value - upper)):
            raise ValueError("The rounding certificate is inconsistent")

        relative_gap = gap / lower if lower > 0 else Fraction(0) if gap == 0 else None
        tolerance = Fraction(str(ROUNDING_GAP_RELATIVE_TOLERANCE))
        within_tolerance = relative_gap is not None and relative_gap <= tolerance
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        return {
            "status": "error",
            "seconds": result["seconds"],
            "message": f"Invalid rounding certificate: {error}",
        }

    return {
        **result,
        **certificate,
        "absolute_gap_bound": float(gap),
        "relative_gap_bound": float(relative_gap) if relative_gap is not None else None,
        "within_tolerance": within_tolerance,
    }

def run_calculation(executable: Path, input_path: Path, arguments: list[str], timeout: int) -> dict:
    # Measure startup, parsing and calculation without export or queue time.
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [str(executable), str(input_path.resolve()), *arguments],
            cwd=PROJECT_DIRECTORY,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "seconds": time.perf_counter() - started}
    except OSError as error:
        return {"status": "error", "seconds": time.perf_counter() - started, "message": str(error)}

    seconds = time.perf_counter() - started
    if completed.returncode != 0:
        return {"status": "error", "seconds": seconds, "message": completed.stderr.strip()}

    return {"status": "ok", "seconds": seconds, "output": completed.stdout}

def parse_bound(output: str) -> tuple[float, dict[str, str]]:
    result = json.loads(output)
    if not isinstance(result["numerator"], str) or not isinstance(result["denominator"], str):
        raise ValueError("Exact numerator and denominator must be strings")

    numerator = int(result["numerator"])
    denominator = int(result["denominator"])
    if numerator < 0 or denominator <= 0:
        raise ValueError("Expected a nonnegative numerator and a positive denominator")

    bound = float(Fraction(numerator, denominator))
    if not math.isfinite(bound):
        raise ValueError("The bound is too large to store as a floating-point summary")

    return bound, {"numerator": str(numerator), "denominator": str(denominator)}

def export_experiment(
    architecture: Architecture,
    method: Quantization,
    seed: int,
    original_parameters: list[dict],
) -> Path:
    quantized = quantize.load(architecture, method, seed)
    directory = artifacts.experiment_directory(VERIFICATION_DIRECTORY, architecture, method, seed)
    request = {
        "dimensions": architecture.layers,
        "domain": {"lower": ["0", "1"], "upper": ["1", "1"]},
        "original": original_parameters,
        "quantized": export_parameters(quantized, method),
    }
    artifacts.write_json(directory / "input.json", request, compact=True)

    return directory

def export_parameters(layers: list[dict], method: Quantization | None) -> list[dict]:
    exported = []
    for layer in layers:
        weight = layer["weight"].double() if method is None else quantize.reconstructed_weight(layer, method)
        exported.append({
            "weight": [[rational_value(value) for value in row] for row in weight.tolist()],
            "bias": [rational_value(value) for value in layer["bias"].double().tolist()],
        })

    return exported

def rational_value(value: float) -> list[str]:
    numerator, denominator = value.as_integer_ratio()
    return [str(numerator), str(denominator)]

def build_executable() -> Path:
    # Use the installed toolchain without invoking elan's automatic installation.
    version = (PROJECT_DIRECTORY / "lean-toolchain").read_text().strip()
    version = version.replace("/", "--").replace(":", "---")
    toolchain = Path(os.environ.get("ELAN_HOME", Path.home() / ".elan")) / "toolchains" / version / "bin"
    lake = toolchain / ("lake.exe" if os.name == "nt" else "lake")
    if not lake.is_file():
        raise FileNotFoundError(f"Required Lean toolchain is not installed: {lake}")

    environment = os.environ.copy()
    environment["PATH"] = str(toolchain) + os.pathsep + environment["PATH"]
    with TemporaryDirectory(prefix=".build-", dir=PROJECT_DIRECTORY) as directory:
        environment.update({"TMP": directory, "TEMP": directory, "TMPDIR": directory})
        subprocess.run(
            [str(lake), "build"],
            cwd=PROJECT_DIRECTORY, env=environment, check=True,
        )

    return PROJECT_DIRECTORY / ".lake" / "build" / "bin" / (
        "formal-quantization.exe" if os.name == "nt" else "formal-quantization"
    )
