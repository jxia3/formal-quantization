from dataclasses import dataclass
import torch
from torch.utils.data import TensorDataset
from torchvision.datasets import MNIST

from config import DATA_DIRECTORY, INPUT_SIZE

@dataclass
class Dataset:
    train: TensorDataset
    test: TensorDataset

def load_data() -> Dataset:
    train_data = MNIST(root=DATA_DIRECTORY, train=True, download=True)
    train_dataset = create_dataset(train_data)
    return Dataset(train_dataset, load_test_data())

def load_test_data() -> TensorDataset:
    test_data = MNIST(root=DATA_DIRECTORY, train=False, download=True)
    return create_dataset(test_data)

def create_dataset(mnist: MNIST) -> TensorDataset:
    images = mnist.data.to(dtype=torch.float32)
    images = (images / 255.0).reshape(images.shape[0], INPUT_SIZE)
    labels = mnist.targets.to(dtype=torch.int64)
    return TensorDataset(images, labels)
