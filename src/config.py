from dataclasses import dataclass
from enum import Enum
from pathlib import Path

DATA_DIRECTORY = Path("artifacts") / "data"
MODELS_DIRECTORY = Path("artifacts") / "models"
QUANTIZED_DIRECTORY = Path("artifacts") / "quantized"
EVALUATION_DIRECTORY = Path("artifacts") / "evaluation"
VERIFICATION_DIRECTORY = Path("artifacts") / "verification"
PLOT_DIRECTORY = Path("artifacts") / "plots"

INPUT_SIZE: int = 28 * 28
OUTPUT_SIZE: int = 10
SEEDS: list[int] = [0, 1, 2]
WORKER_THREADS: int = 1
NUM_WORKERS: int = 8
NUM_EPOCHS: int = 50
TRAIN_BATCH_SIZE: int = 256
INITIAL_LEARNING_RATE: float = 0.003
TERMINAL_LEARNING_RATE: float = 0.00001
L2_REGULARIZATION: float = 0.0001

QUANTIZATION_GROUP_SIZE: int = 32
TEST_BATCH_SIZE: int = 1024
SEARCH_STARTS: int = 160
SEARCH_STEPS: int = 200
SEARCH_SEED: int = 1234
SEARCH_STEP_SIZES: tuple[float, float, float] = (0.05, 0.01, 0.002)

VERIFICATION_WORKERS: int = 8
VERIFICATION_TIMEOUT_SECONDS: int = 300
CERTIFICATE_TIMEOUT_SECONDS: int = 600
ROUNDING_GAP_RELATIVE_TOLERANCE: float = 0.01

@dataclass
class Architecture:
    name: str
    layers: list[int]

class Quantization(Enum):
    FP16 = "fp16"
    FP8 = "fp8"
    INT8 = "int8"
    INT4 = "int4"

class SearchMode(Enum):
    QUANTIZED = "quantized"
    EXACT = "exact"

class Verifier(Enum):
    MAGNITUDE = "magnitude"
    INTERVAL = "interval"
    SYMBOLIC = "symbolic"

ARCHITECTURES: list[Architecture] = [
    Architecture("linear", [INPUT_SIZE, OUTPUT_SIZE]),
    Architecture("mlp_64", [INPUT_SIZE, 64, OUTPUT_SIZE]),
    Architecture("mlp_64_64", [INPUT_SIZE, 64, 64, OUTPUT_SIZE]),
    Architecture("mlp_64_64_64", [INPUT_SIZE, 64, 64, 64, OUTPUT_SIZE]),
    Architecture("mlp_128", [INPUT_SIZE, 128, OUTPUT_SIZE]),
    Architecture("mlp_128_128", [INPUT_SIZE, 128, 128, OUTPUT_SIZE]),
    Architecture("mlp_128_128_128", [INPUT_SIZE, 128, 128, 128, OUTPUT_SIZE]),
]
