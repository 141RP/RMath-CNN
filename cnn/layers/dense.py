import numpy as np
from .layer import Layer

class Dense(Layer):
    """Fully Connected Network Layer."""
    def __init__(self, units, input_dim=None):
        self.units = units
        self.input_dim = input_dim
        self.W = None
        self.b = None
        self.dW = None
        self.db = None
        self.X = None
        
        if self.input_dim is not None:
            self.initialize()

    def initialize(self):
        # He initialization
        limit = np.sqrt(2.0 / self.input_dim)
        self.W = np.random.randn(self.input_dim, self.units) * limit
        self.b = np.zeros((1, self.units))

    def forward(self, X, training=True):
        if self.W is None:
            self.input_dim = X.shape[1]
            self.initialize()
            
        self.X = X
        return np.dot(X, self.W) + self.b

    def backward(self, dOut):
        self.dW = np.dot(self.X.T, dOut)
        self.db = np.sum(dOut, axis=0, keepdims=True)
        dX = np.dot(dOut, self.W.T)
        return dX
        
    def get_params(self):
        return {'W': self.W, 'b': self.b}

    def get_grads(self):
        return {'dW': self.dW, 'db': self.db}
