"""CS231n Assignment 3: naive conv2d / max-pool forward passes (numpy)."""

from __future__ import annotations

import numpy as np


def conv2d_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, pad: int = 0) -> np.ndarray:
    """Naive convolution forward.

    x: (N, C_in, H, W), w: (C_out, C_in, KH, KW), b: (C_out,)
    Returns (N, C_out, H_out, W_out).
    """
    n, c_in, h, w_in = x.shape
    c_out, c_w_in, kh, kw = w.shape
    if c_in != c_w_in:
        raise ValueError("channel mismatch between input and kernels")
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    h_out = (h + 2 * pad - kh) // stride + 1
    w_out = (w_in + 2 * pad - kw) // stride + 1
    out = np.zeros((n, c_out, h_out, w_out))
    for i in range(h_out):
        for j in range(w_out):
            patch = xp[:, :, i * stride : i * stride + kh, j * stride : j * stride + kw]  # (N, C_in, KH, KW)
            out[:, :, i, j] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3])) + b
    return out


def max_pool_forward(x: np.ndarray, pool: int = 2, stride: int = 2) -> np.ndarray:
    """Naive max pooling. x: (N, C, H, W) -> (N, C, H_out, W_out)."""
    n, c, h, w = x.shape
    h_out = (h - pool) // stride + 1
    w_out = (w - pool) // stride + 1
    out = np.zeros((n, c, h_out, w_out))
    for i in range(h_out):
        for j in range(w_out):
            window = x[:, :, i * stride : i * stride + pool, j * stride : j * stride + pool]
            out[:, :, i, j] = window.reshape(n, c, -1).max(axis=2)
    return out


def residual_block(
    x: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    bn1: tuple,
    bn2: tuple,
) -> np.ndarray:
    """Basic ResNet block: conv -> BN -> ReLU -> conv -> BN, then + skip connection.

    `bn1` / `bn2` are (gamma, beta, bn_params) dicts as used by
    `cs231n.a2.layers.batchnorm_forward`.
    """
    from ..a2.layers import batchnorm_forward, relu_forward

    out = conv2d_forward(x, w1, b1, stride=1, pad=1)
    n, c, h, w = out.shape
    out = out.transpose(0, 2, 3, 1).reshape(-1, c)
    out, _ = batchnorm_forward(out, *bn1[:2], bn1[2])
    out = out.reshape(n, h, w, c).transpose(0, 3, 1, 2)
    out, _ = relu_forward(out)

    out = conv2d_forward(out, w2, b2, stride=1, pad=1)
    n, c, h, w = out.shape
    out = out.transpose(0, 2, 3, 1).reshape(-1, c)
    out, _ = batchnorm_forward(out, *bn2[:2], bn2[2])
    out = out.reshape(n, h, w, c).transpose(0, 3, 1, 2)
    return out + x
