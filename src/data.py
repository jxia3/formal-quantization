import torch
from torch.utils.data import TensorDataset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from config import DATA_DIRECTORY, INPUT_SIZE

def load_data() -> tuple[TensorDataset, TensorDataset]:
    train_data = MNIST(root=DATA_DIRECTORY, train=True, transform=ToTensor(), download=True)
    test_data = MNIST(root=DATA_DIRECTORY, train=False, transform=ToTensor(), download=True)
    return (create_dataset(train_data), create_dataset(test_data))

def create_dataset(mnist: MNIST) -> TensorDataset:
    images = mnist.data.to(dtype=torch.float32)
    images = (images / 255.0).reshape(images.shape[0], INPUT_SIZE)
    labels = mnist.targets.to(dtype=torch.int64)
    return TensorDataset(images, labels)