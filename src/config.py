from dataclasses import dataclass
from enum import Enum
from pathlib import Path

DATA_DIRECTORY = Path("artifacts") / "data"
MODELS_DIRECTORY = Path("artifacts") / "models"
QUANTIZED_DIRECTORY = Path("artifacts") / "quantized"

INPUT_SIZE: int = 28 * 28
OUTPUT_SIZE: int = 10
INITIAL_LEARNING_RATE: float = 0.003
TERMINAL_LEARNING_RATE: float = 0.00001
L2_REGULARIZATION: float = 0.0001
TRAIN_BATCH_SIZE: int = 256
TEST_BATCH_SIZE: int = 1024
NUM_EPOCHS: int = 50

SEEDS: list[int] = [0, 1, 2]
WORKER_THREADS: int = 1
NUM_WORKERS: int = 8

@dataclass
class Architecture:
    name: str
    layers: list[int]

class Quantization(Enum):
    FP16 = 0
    FP8 = 1
    INT8 = 2
    INT4 = 3

ARCHITECTURES: list[Architecture] = [
    Architecture("linear", [INPUT_SIZE, OUTPUT_SIZE]),
    Architecture("mlp_64", [INPUT_SIZE, 64, OUTPUT_SIZE]),
    Architecture("mlp_64_64", [INPUT_SIZE, 64, 64, OUTPUT_SIZE]),
    Architecture("mlp_64_64_64", [INPUT_SIZE, 64, 64, 64, OUTPUT_SIZE]),
    Architecture("mlp_128", [INPUT_SIZE, 128, OUTPUT_SIZE]),
    Architecture("mlp_128_128", [INPUT_SIZE, 128, 128, OUTPUT_SIZE]),
    Architecture("mlp_128_128_128", [INPUT_SIZE, 128, 128, 128, OUTPUT_SIZE]),
]
QUANTIZATION_NAMES: dict[Quantization, str] = {
    Quantization.FP16: "fp16",
    Quantization.FP8: "fp8",
    Quantization.INT8: "int8",
    Quantization.INT4: "int4",
}