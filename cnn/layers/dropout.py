import numpy as np
from .layer import Layer

class Dropout(Layer):
    """Inverted Dropout Layer."""
    def __init__(self, p=0.5):
        self.p = p
        self.mask = None

    def forward(self, X, training=True):
        if not training or self.p == 0.0:
            return X
        
        self.mask = (np.random.rand(*X.shape) > self.p) / (1.0 - self.p)
        return X * self.mask

    def backward(self, dOut):
        if self.p == 0.0 or self.mask is None:
            return dOut
        return dOut * self.mask
