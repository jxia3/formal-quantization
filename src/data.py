from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from config import DATA_DIRECTORY

def load_data():
    train_data = MNIST(root=DATA_DIRECTORY, train=True, transform=ToTensor(), download=True)
    test_data = MNIST(root=DATA_DIRECTORY, train=False, transform=ToTensor(), download=True)
    print(train_data)
    print(test_data)

print(load_data())