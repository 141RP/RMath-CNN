import numpy as np

class Optimizer:
    def update(self, layer):
        raise NotImplementedError

class SGD(Optimizer):
    def __init__(self, lr=0.01, momentum=0.0):
        self.lr = lr
        self.momentum = momentum
        self.velocities = {}

    def update(self, layer):
        params = layer.get_params()
        grads = layer.get_grads()
        layer_id = id(layer)
        
        if layer_id not in self.velocities:
            self.velocities[layer_id] = {}
            for key in params:
                self.velocities[layer_id][key] = np.zeros_like(params[key])

        for key in params:
            grad_key = f"d{key}"
            if grad_key in grads and grads[grad_key] is not None:
                v = self.velocities[layer_id][key]
                v = self.momentum * v - self.lr * grads[grad_key]
                self.velocities[layer_id][key] = v
                params[key] += v

class Adam(Optimizer):
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = {}
        self.v = {}
        self.t = {}

    def update(self, layer):
        params = layer.get_params()
        grads = layer.get_grads()
        layer_id = id(layer)

        if layer_id not in self.m:
            self.m[layer_id] = {}
            self.v[layer_id] = {}
            self.t[layer_id] = 0
            for key in params:
                self.m[layer_id][key] = np.zeros_like(params[key])
                self.v[layer_id][key] = np.zeros_like(params[key])

        self.t[layer_id] += 1
        t = self.t[layer_id]

        for key in params:
            grad_key = f"d{key}"
            if grad_key in grads and grads[grad_key] is not None:
                self.m[layer_id][key] = self.beta1 * self.m[layer_id][key] + (1 - self.beta1) * grads[grad_key]
                self.v[layer_id][key] = self.beta2 * self.v[layer_id][key] + (1 - self.beta2) * (grads[grad_key] ** 2)
                
                m_hat = self.m[layer_id][key] / (1 - self.beta1 ** t)
                v_hat = self.v[layer_id][key] / (1 - self.beta2 ** t)
                
                params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)
