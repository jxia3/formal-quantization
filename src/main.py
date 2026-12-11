from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import torch
from typing import Callable

# Create a local cache before importing Matplotlib. It is removed at process exit.
plot_configuration = TemporaryDirectory(prefix=".plot-", dir=Path(__file__).resolve().parent.parent)
os.environ["MPLCONFIGDIR"] = plot_configuration.name

from config import ARCHITECTURES, NUM_WORKERS, Quantization, SEEDS, WORKER_THREADS
import data
import evaluate
import plot
import quantize
import train
import verify

def run_training() -> None:
    dataset = data.load_data()

    with ProcessPoolExecutor(
        max_workers=NUM_WORKERS,
        initializer=torch.set_num_threads,
        initargs=(WORKER_THREADS,),
    ) as executor:
        futures = [
            executor.submit(train.run, architecture, dataset, seed)
            for architecture in ARCHITECTURES for seed in SEEDS
        ]

        for future in futures:
            future.result()

def run_quantization() -> None:
    for architecture in ARCHITECTURES:
        quantize.run(architecture, list(Quantization))

def run_evaluation() -> None:
    dataset = data.load_test_data()

    for architecture in ARCHITECTURES:
        evaluate.run(architecture, dataset, list(Quantization))

def run_verification() -> None:
    outcomes = verify.run_all()
    if outcomes["timeout"] or outcomes["error"] or outcomes["uncertified"]:
        raise SystemExit(1)

OPERATIONS: dict[str, Callable[[], None]] = {
    "train": run_training,
    "quantize": run_quantization,
    "evaluate": run_evaluation,
    "verify": run_verification,
    "plot": plot.run,
}

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Expected an operation", file=sys.stderr)
        sys.exit(1)

    operation = OPERATIONS.get(sys.argv[1])
    if operation is not None:
        torch.set_num_threads(WORKER_THREADS)
        operation()
    else:
        print(f"Unknown operation '{sys.argv[1]}'", file=sys.stderr)
        sys.exit(1)
