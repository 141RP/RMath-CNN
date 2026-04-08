import os
import gzip
import struct
import urllib.request
import numpy as np

MIRROR = 'https://storage.googleapis.com/cvdf-datasets/mnist/'

FILES = {
    'train_images': 'train-images-idx3-ubyte.gz',
    'train_labels': 'train-labels-idx1-ubyte.gz',
    'test_images': 't10k-images-idx3-ubyte.gz',
    'test_labels': 't10k-labels-idx1-ubyte.gz'
}

def download_mnist(target_dir):
    """Download MNIST data if it doesn't already exist."""
    os.makedirs(target_dir, exist_ok=True)
    for filename in FILES.values():
        filepath = os.path.join(target_dir, filename)
        if not os.path.exists(filepath):
            url = MIRROR + filename
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(url, filepath)

def read_images(filepath):
    """Read MNIST images from gzip idx format."""
    with gzip.open(filepath, 'rb') as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        # Reshape to (N, 1, 28, 28) and scale to [0, 1]
        return images.reshape(num, 1, rows, cols).astype(np.float32) / 255.0

def read_labels(filepath):
    """Read MNIST labels from gzip idx format."""
    with gzip.open(filepath, 'rb') as f:
        magic, num = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
        return labels

def load_csv(filepath):
    """Load dataset from a standard CSV format where col 0 is label."""
    print(f"Loading {filepath}...")
    data = np.loadtxt(filepath, delimiter=',', skiprows=1)
    labels = data[:, 0].astype(np.uint8)
    images = data[:, 1:].astype(np.float32) / 255.0
    images = images.reshape(-1, 1, 28, 28)
    return images, labels

def one_hot(labels, num_classes=10):
    """Convert categorical labels to one-hot encoded vectors."""
    num_samples = labels.shape[0]
    encoded = np.zeros((num_samples, num_classes), dtype=np.float32)
    encoded[np.arange(num_samples), labels] = 1.0
    return encoded

def get_data(train_path=None, test_path=None, data_dir='data/mnist'):
    """Main data loading function. Fetches custom or default data."""
    if train_path and test_path:
        X_train, y_train_raw = load_csv(train_path)
        X_test, y_test_raw = load_csv(test_path)
    else:
        # Auto-download standard MNIST
        download_mnist(data_dir)
        X_train = read_images(os.path.join(data_dir, FILES['train_images']))
        y_train_raw = read_labels(os.path.join(data_dir, FILES['train_labels']))
        X_test = read_images(os.path.join(data_dir, FILES['test_images']))
        y_test_raw = read_labels(os.path.join(data_dir, FILES['test_labels']))
        
    y_train = one_hot(y_train_raw)
    y_test = one_hot(y_test_raw)
    
    return (X_train, y_train), (X_test, y_test)
