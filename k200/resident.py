"""Strict device-only operations. Host I/O is explicit at tensor(), embedding(), argmax(), numpy()."""
import numpy as np
from ._resident import Native, Tensor


class Device:
    def __init__(self, index=0):
        self.id = index
        self._d = Native(index)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._d.close()

    def tensor(self, data):
        if hasattr(data, 'detach'):
            data = data.detach().contiguous()
            if str(data.dtype) == 'torch.float16':
                data = data.numpy()
            else:
                data = data.float().numpy()
        if isinstance(data, np.ndarray) and data.dtype == np.float16:
            return self._d.from_half(data.view(np.uint16).copy(order='C') if not data.flags.c_contiguous
                                     else data.view(np.uint16))
        return self._d.tensor(np.ascontiguousarray(data, dtype=np.float32))

    def add(self, x, y):
        return self._d.binary(x, y, False)

    def mul(self, x, y):
        return self._d.binary(x, y, True)

    def sub(self, x, y):
        return self._d.binary(x, y, 2)

    def div(self, x, y):
        return self._d.binary(x, y, 3)

    def scale(self, x, alpha, beta=0.0):
        return self._d.unary(x, 0, alpha, beta)

    def silu(self, x):
        return self._d.unary(x, 1, 1., 0.)

    def gelu(self, x):
        return self._d.unary(x, 2, 1., 0.)

    def sigmoid(self, x):
        return self._d.unary(x, 3, 1., 0.)

    def relu(self, x):
        return self._d.unary(x, 6, 1., 0.)

    def sqrt(self, x):
        return self._d.unary(x, 7, 1., 0.)

    def square(self, x):
        return self._d.unary(x, 4, 1., 0.)

    def rsqrt(self, x):
        return self._d.unary(x, 5, 1., 0.)

    def exp(self, x):
        return self._d.unary(x, 8, 1., 0.)

    def log(self, x):
        return self._d.unary(x, 9, 1., 0.)

    def tanh(self, x):
        return self._d.unary(x, 10, 1., 0.)

    def erf(self, x):
        return self._d.unary(x, 11, 1., 0.)

    def clip(self, x, low, high):
        if low > high:
            raise ValueError("Invalid clip limits")
        return self._d.unary(x, 12, low, high)

    def abs(self, x):
        return self._d.unary(x, 13, 1., 0.)

    def leaky_relu(self, x, alpha):
        return self._d.unary(x, 14, alpha, 0.)

    def cos(self, x):
        return self._d.unary(x, 15, 1., 0.)

    def sin(self, x):
        return self._d.unary(x, 16, 1., 0.)

    def gelu_tanh(self, x):
        return self._d.unary(x, 17, 1., 0.)

    def mean(self, x, axis, keepdims=True):
        return self._d.reduce(x, axis, keepdims, 0)

    def sum(self, x, axis, keepdims=True):
        return self._d.reduce(x, axis, keepdims, 1)

    def amax(self, x, axis, keepdims=True):
        return self._d.reduce(x, axis, keepdims, 2)

    def amin(self, x, axis, keepdims=True):
        return self._d.reduce(x, axis, keepdims, 3)

    def causal_mask(self, q_len, k_len, past=0):
        return self._d.causal_mask(q_len, k_len, past)

    def pool2d(self, x, kernel, stride, padding, maximum=False, include_pad=True):
        return self._d.pool2d(x, kernel, stride, padding, maximum, include_pad)

    def conv2d(self, x, w, b, stride, padding, dilation, groups):
        return self._d.conv2d(x, w, b, stride, padding, dilation, groups)

    def linear(self, x, weight, bias=None):
        return self._d.linear(x, weight, bias)

    def conv(self, x, w, b=None, stride=1, padding=0):
        return self._d.conv(x, w, b, stride, padding)

    def bmm(self, x, y, trans_b=False):
        return self._d.bmm(x, y, trans_b)

    def norm(self, x, weight, bias, eps):
        return self._d.norm(x, weight, bias, eps, 0)

    def group_norm(self, x, groups, w, b, eps):
        return self._d.norm(x, w, b, eps, groups)

    def rms_norm(self, x, weight, eps):
        return self._d.rms(x, weight, eps)

    def concat(self, xs, axis):
        return self._d.concat(xs, axis)

    def slice(self, x, axis, start, end):
        return self._d.slice(x, axis, start, end)

    def embedding(self, w, ids):
        return self.lookup(w, self.token_ids(ids))

    def token_ids(self, ids):
        ids = np.asarray(ids)
        if (not ids.size or ids.dtype.kind not in 'iu' or
                ids.min() < 0 or ids.max() > np.iinfo(np.int32).max):
            raise ValueError('Expected nonnegative int32 token IDs')
        return self._d.token_ids(np.array(ids, dtype=np.int32, order="C", copy=True))

    def __getattr__(self, name):
        if name in {'pack','argmax','softmax','upsample','transpose','peer','trim','sync','snapshot',
                    'lookup','expand','full','adaptive_avg','masked_softmax','mask_bias'}:
            return getattr(self._d, name)
        raise AttributeError(name)
