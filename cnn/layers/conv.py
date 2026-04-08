import numpy as np
from .layer import Layer

def get_im2col_indices(x_shape, field_height, field_width, padding=1, stride=1):
    N, C, H, W = x_shape
    assert (H + 2 * padding - field_height) % stride == 0, f"Invalid H dimension: {(H + 2 * padding - field_height)} % {stride} != 0"
    assert (W + 2 * padding - field_width) % stride == 0
    out_height = int((H + 2 * padding - field_height) / stride + 1)
    out_width = int((W + 2 * padding - field_width) / stride + 1)

    i0 = np.repeat(np.arange(field_height), field_width)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(out_height), out_width)
    j0 = np.tile(np.arange(field_width), field_height * C)
    j1 = stride * np.tile(np.arange(out_width), out_height)
    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)
    k = np.repeat(np.arange(C), field_height * field_width).reshape(-1, 1)

    return (k.astype(int), i.astype(int), j.astype(int))

def im2col_indices(x, field_height, field_width, padding=1, stride=1):
    p = padding
    x_padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode='constant')
    k, i, j = get_im2col_indices(x.shape, field_height, field_width, padding, stride)
    cols = x_padded[:, k, i, j]
    C = x.shape[1]
    cols = cols.transpose(1, 2, 0).reshape(field_height * field_width * C, -1)
    return cols

def col2im_indices(cols, x_shape, field_height=3, field_width=3, padding=1, stride=1):
    N, C, H, W = x_shape
    H_padded, W_padded = H + 2 * padding, W + 2 * padding
    x_padded = np.zeros((N, C, H_padded, W_padded), dtype=cols.dtype)
    k, i, j = get_im2col_indices(x_shape, field_height, field_width, padding, stride)
    cols_reshaped = cols.reshape(C * field_height * field_width, -1, N)
    cols_reshaped = cols_reshaped.transpose(2, 0, 1)
    np.add.at(x_padded, (slice(None), k, i, j), cols_reshaped)
    if padding == 0:
        return x_padded
    return x_padded[:, :, padding:-padding, padding:-padding]

class Conv2D(Layer):
    """2D Convolutional Layer using im2col."""
    def __init__(self, filters, kernel_size, stride=1, padding='valid', input_shape=None):
        self.filters = filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding_type = padding
        self.padding = 0
        self.input_shape = input_shape
        
        self.W = None
        self.b = None
        self.dW = None
        self.db = None
        self.X_col = None
        self.X_shape = None

        if self.input_shape is not None:
            self.initialize()

    def initialize(self):
        C, H, W = self.input_shape
        if self.padding_type == 'same':
            self.padding = (self.kernel_size - 1) // 2
        else:
            self.padding = 0
            
        limit = np.sqrt(2.0 / (C * self.kernel_size * self.kernel_size))
        self.W = np.random.randn(self.filters, C, self.kernel_size, self.kernel_size) * limit
        self.b = np.zeros((self.filters, 1))

    def forward(self, X, training=True):
        if self.W is None:
            self.input_shape = X.shape[1:]
            self.initialize()

        self.X_shape = X.shape
        N, C, H, W = X.shape

        out_h = (H + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_w = (W + 2 * self.padding - self.kernel_size) // self.stride + 1

        self.X_col = im2col_indices(X, self.kernel_size, self.kernel_size, self.padding, self.stride)
        W_col = self.W.reshape(self.filters, -1)

        out = np.dot(W_col, self.X_col) + self.b
        out = out.reshape(self.filters, out_h, out_w, N).transpose(3, 0, 1, 2)
        return out

    def backward(self, dOut):
        N, C, H, W = self.X_shape
        dOut_reshaped = dOut.transpose(1, 2, 3, 0).reshape(self.filters, -1)

        self.db = np.sum(dOut_reshaped, axis=1, keepdims=True)
        self.dW = np.dot(dOut_reshaped, self.X_col.T).reshape(self.W.shape)

        W_reshaped = self.W.reshape(self.filters, -1)
        dX_col = np.dot(W_reshaped.T, dOut_reshaped)
        dX = col2im_indices(dX_col, self.X_shape, self.kernel_size, self.kernel_size, self.padding, self.stride)

        return dX

    def get_params(self):
        return {'W': self.W, 'b': self.b}

    def get_grads(self):
        return {'dW': self.dW, 'db': self.db}
