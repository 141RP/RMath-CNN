import numpy as np
from .layer import Layer
from .conv import get_im2col_indices, im2col_indices, col2im_indices

class MaxPool2D(Layer):
    """Max Pooling 2D Layer using im2col."""
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
        self.X_shape = None
        self.X_col = None
        self.max_idx = None
        
    def forward(self, X, training=True):
        self.X_shape = X.shape
        N, C, H, W = X.shape
        
        out_h = (H - self.pool_size) // self.stride + 1
        out_w = (W - self.pool_size) // self.stride + 1
        
        X_reshaped = X.reshape(N * C, 1, H, W)
        self.X_col = im2col_indices(X_reshaped, self.pool_size, self.pool_size, padding=0, stride=self.stride)
        
        self.max_idx = np.argmax(self.X_col, axis=0)
        out = self.X_col[self.max_idx, np.arange(self.max_idx.size)]
        
        out = out.reshape(out_h, out_w, N, C).transpose(2, 3, 0, 1)
        return out

    def backward(self, dOut):
        N, C, H, W = self.X_shape
        dX_col = np.zeros_like(self.X_col)
        
        dOut_flat = dOut.transpose(2, 3, 0, 1).ravel()
        dX_col[self.max_idx, np.arange(self.max_idx.size)] = dOut_flat
        
        dX = col2im_indices(dX_col, (N * C, 1, H, W), self.pool_size, self.pool_size, padding=0, stride=self.stride)
        return dX.reshape(self.X_shape)
