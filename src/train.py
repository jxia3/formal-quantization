from dataclasses import dataclass
import torch
from torch import nn, Generator
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from torch.utils.data import DataLoader

from config import (
    Architecture,
    LEARNING_RATES,
    L2_REGULARIZATION,
    NUM_EPOCHS,
    TEST_BATCH_SIZE,
    TRAIN_BATCH_SIZE,
)
from data import Dataset

@dataclass
class BatchMetrics:
    loss: float
    accuracy: float

@dataclass
class TrainMetrics:
    epoch: int
    learning_rate: float
    loss: float
    accuracy: float

@dataclass
class TestMetrics:
    loss: float
    accuracy: float

def train_model(arch: Architecture, dataset: Dataset, seed: int):
    torch.manual_seed(seed)
    model = create_model(arch)
    optimizer, scheduler = create_optimizer(model)
    loss_fn = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        dataset=dataset.train,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        generator=Generator().manual_seed(seed),
    )
    test_loader = DataLoader(
        dataset=dataset.test,
        batch_size=TEST_BATCH_SIZE,
        shuffle=False,
    )

    print(model)
    print(optimizer)
    print(scheduler)

def create_model(arch: Architecture) -> nn.Module:
    layers = []
    for l in range(len(arch.layers) - 1):
        layer = nn.Linear(arch.layers[l], arch.layers[l + 1])
        layers.append(layer)
        if l < len(arch.layers) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)

def create_optimizer(model: nn.Module) -> tuple[Optimizer, LRScheduler]:
    optimizer = Adam(
        params=model.parameters(),
        lr=LEARNING_RATES[0],
        weight_decay=L2_REGULARIZATION,
    )
    scheduler = CosineAnnealingLR(
        optimizer=optimizer,
        T_max=NUM_EPOCHS,
        eta_min=LEARNING_RATES[1],
    )
    return (optimizer, scheduler)

def train_batch(
    model: nn.Module,
    optimizer: Optimizer,
    loss_fn: nn.Module,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
) -> BatchMetrics:
    pass

def evaluate_model(model: nn.Module, loader: DataLoader) -> TestMetrics:
    pass