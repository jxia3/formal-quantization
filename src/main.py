from concurrent.futures import ProcessPoolExecutor
import sys

from config import ARCHITECTURES, NUM_WORKERS, SEEDS
import data
import train
from typing import Callable

def run_training():
    dataset = data.load_data()
    with ProcessPoolExecutor(max_workers=NUM_WORKERS, initializer=train.configure) as executor:
        futures = [
            executor.submit(train.run, arch, dataset, seed)
            for arch in ARCHITECTURES for seed in SEEDS
        ]
        for future in futures:
            future.result()

OPERATIONS: dict[str, Callable[[], None]] = {
    "train": run_training,
}

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Expected an operation", file=sys.stderr)
        sys.exit(1)

    operation = OPERATIONS.get(sys.argv[1])
    if operation is not None:
        operation()
    else:
        print(f"Unknown operation '{sys.argv[1]}'", file=sys.stderr)
        sys.exit(1)