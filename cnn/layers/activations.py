import numpy as np
from .layer import Layer

class ReLU(Layer):
    """Rectified Linear Unit Activation."""
    def __init__(self):
        self.X = None
        
    def forward(self, X, training=True):
        self.X = X
        return np.maximum(0, X)
        
    def backward(self, dOut):
        dX = dOut.copy()
        dX[self.X <= 0] = 0
        return dX

class Softmax(Layer):
    """Numerically stable Softmax Activation."""
    def __init__(self):
        self.out = None

    def forward(self, X, training=True):
        shifted_X = X - np.max(X, axis=1, keepdims=True)
        exp_X = np.exp(shifted_X)
        self.out = exp_X / np.sum(exp_X, axis=1, keepdims=True)
        return self.out
        
    def backward(self, dOut):
        dX = np.empty_like(dOut)
        for i, (out_i, dOut_i) in enumerate(zip(self.out, dOut)):
            out_i = out_i.reshape(-1, 1)
            jacobian = np.diagflat(out_i) - np.dot(out_i, out_i.T)
            dX[i] = np.dot(jacobian, dOut_i)
        return dX

class Sigmoid(Layer):
    def __init__(self):
        self.out = None
        
    def forward(self, X, training=True):
        X = np.clip(X, -500, 500)
        self.out = 1.0 / (1.0 + np.exp(-X))
        return self.out
        
    def backward(self, dOut):
        return dOut * self.out * (1.0 - self.out)
