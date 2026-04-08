import numpy as np

class CategoricalCrossEntropy:
    def __init__(self):
        self.y_pred = None
        self.y_true = None

    def forward(self, y_pred, y_true):
        self.y_pred = y_pred
        self.y_true = y_true
        
        # Clip to prevent log(0)
        y_pred_clipped = np.clip(y_pred, 1e-15, 1 - 1e-15)
        
        # Calculate loss
        sample_losses = -np.sum(y_true * np.log(y_pred_clipped), axis=1)
        return np.mean(sample_losses)

    def backward(self):
        # Assuming y_pred comes from Softmax
        samples = self.y_pred.shape[0]
        return (self.y_pred - self.y_true) / samples
