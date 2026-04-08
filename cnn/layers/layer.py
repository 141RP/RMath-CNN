class Layer:
    """Base class for all neural network layers."""
    def forward(self, X, training=True):
        raise NotImplementedError

    def backward(self, dOut):
        raise NotImplementedError

    def get_params(self):
        return {}

    def get_grads(self):
        return {}
