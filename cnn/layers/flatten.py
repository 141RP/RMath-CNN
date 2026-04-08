from .layer import Layer

class Flatten(Layer):
    """Flattens a multi-dimensional spatial tensor into a 2D tensor of shape (N, D)."""
    def __init__(self):
        self.input_shape = None

    def forward(self, X, training=True):
        self.input_shape = X.shape
        # X shape: (N, C, H, W) -> (N, C * H * W)
        N = X.shape[0]
        return X.reshape(N, -1)

    def backward(self, dOut):
        # reshape dOut back to original shape
        return dOut.reshape(self.input_shape)
