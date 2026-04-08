import numpy as np

class Sequential:
    def __init__(self, layers=None):
        self.layers = layers if layers is not None else []
        self.loss_fn = None
        self.optimizer = None

    def add(self, layer):
        self.layers.append(layer)

    def compile(self, loss_fn, optimizer):
        self.loss_fn = loss_fn
        self.optimizer = optimizer

    def forward(self, X, training=True):
        out = X
        for layer in self.layers:
            out = layer.forward(out, training=training)
        return out

    def backward(self, loss_grad):
        grad = loss_grad
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def update_weights(self):
        if self.optimizer is None:
            raise ValueError("Model is not compiled with an optimizer.")
        for layer in self.layers:
            if layer.get_params():
                self.optimizer.update(layer)

    def get_params(self):
        params = []
        for layer in self.layers:
            params.append(layer.get_params())
        return params

    def save(self, path):
        weights = {}
        for i, layer in enumerate(self.layers):
            params = layer.get_params()
            for key, val in params.items():
                weights[f"layer_{i}_{key}"] = val
        np.savez(path, **weights)

    def load(self, path):
        weights = np.load(path)
        for i, layer in enumerate(self.layers):
            params = layer.get_params()
            for key in params:
                val = weights.get(f"layer_{i}_{key}")
                if val is not None:
                    # In case of uninitialized layer, we might have to assign directly if it's currently None.
                    # Wait, if W is None, params dict returned might not have W properly set or size.
                    # But our Dense/Conv initialize when input_dim is provided!
                    # So we should assure we run an inference dummy pass first before load.
                    params[key][:] = val
