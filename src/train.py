import dataclasses
from dataclasses import dataclass
import json
from pathlib import Path
import torch
from torch import Generator, nn
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from torch.utils.data import DataLoader

from config import (
    Architecture,
    INITIAL_LEARNING_RATE,
    L2_REGULARIZATION,
    MODELS_DIRECTORY,
    NUM_EPOCHS,
    TERMINAL_LEARNING_RATE,
    TEST_BATCH_SIZE,
    TRAIN_BATCH_SIZE,
    WORKER_THREADS,
)
from data import Dataset

@dataclass
class BatchMetrics:
    total_loss: float
    num_correct: int
    num_examples: int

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

@dataclass
class TrainResult:
    model: nn.Module
    train_metrics: list[TrainMetrics]
    test_metrics: TestMetrics

def configure() -> None:
    torch.set_num_threads(WORKER_THREADS)

def run(arch: Architecture, dataset: Dataset, seed: int, verbose: bool = True) -> None:
    directory = MODELS_DIRECTORY / arch.name / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Starting to train {arch.name} (seed={seed})", flush=True)
    result = train_model(arch, dataset, seed)
    if verbose:
        loss = result.test_metrics.loss
        accuracy = result.test_metrics.accuracy
        print(f"Trained {arch.name} (seed={seed}, loss={loss:.6g}, accuracy={accuracy:.3%})", flush=True)

    save_result(result, directory)

def train_model(arch: Architecture, dataset: Dataset, seed: int) -> TrainResult:
    torch.manual_seed(seed)
    model = create_model(arch)
    optimizer, scheduler = create_optimizer(model)
    loss_fn = nn.CrossEntropyLoss(reduction="none")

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
    train_metrics = []

    for epoch in range(1, NUM_EPOCHS + 1):
        total_loss = 0.0
        num_correct = 0
        num_examples = 0

        for input_batch, target_batch in train_loader:
            batch_metrics = train_batch(
                model=model,
                optimizer=optimizer,
                loss_fn=loss_fn,
                input_batch=input_batch,
                target_batch=target_batch,
            )
            total_loss += batch_metrics.total_loss
            num_correct += batch_metrics.num_correct
            num_examples += batch_metrics.num_examples

        train_metrics.append(TrainMetrics(
            epoch=epoch,
            learning_rate=optimizer.param_groups[0]["lr"],
            loss=total_loss / num_examples,
            accuracy=num_correct / num_examples,
        ))
        scheduler.step()

    test_metrics = evaluate_model(model, loss_fn, test_loader)

    return TrainResult(model, train_metrics, test_metrics)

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
        lr=INITIAL_LEARNING_RATE,
        weight_decay=L2_REGULARIZATION,
    )
    scheduler = CosineAnnealingLR(
        optimizer=optimizer,
        T_max=NUM_EPOCHS,
        eta_min=TERMINAL_LEARNING_RATE,
    )
    return (optimizer, scheduler)

def train_batch(
    model: nn.Module,
    optimizer: Optimizer,
    loss_fn: nn.Module,
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
) -> BatchMetrics:
    model.train()
    optimizer.zero_grad()

    logits = model(input_batch)
    losses = loss_fn(logits, target_batch)
    loss = losses.mean()
    loss.backward()
    optimizer.step()

    total_loss = losses.detach().sum().item()
    correct = logits.detach().argmax(dim=1) == target_batch
    num_correct = correct.sum().item()
    num_examples = target_batch.size(0)

    return BatchMetrics(total_loss, num_correct, num_examples)

@torch.inference_mode()
def evaluate_model(model: nn.Module, loss_fn: nn.Module, loader: DataLoader) -> TestMetrics:
    model.eval()

    total_loss = 0.0
    num_correct = 0
    num_examples = 0

    for input_batch, target_batch in loader:
        logits = model(input_batch)
        losses = loss_fn(logits, target_batch)

        total_loss += losses.sum().item()
        correct = logits.argmax(dim=1) == target_batch
        num_correct += correct.sum().item()
        num_examples += target_batch.size(0)

    return TestMetrics(
        loss=total_loss / num_examples,
        accuracy=num_correct / num_examples,
    )

def save_result(result: TrainResult, directory: Path) -> None:
    torch.save(result.model.state_dict(), directory / "model.pt")
    metrics = {
        "train": [dataclasses.asdict(epoch) for epoch in result.train_metrics],
        "test": dataclasses.asdict(result.test_metrics),
    }
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
