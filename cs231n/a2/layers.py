"""CS231n Assignment 2: affine / ReLU / batch-norm / dropout layers (numpy)."""

from __future__ import annotations

from typing import Dict

import numpy as np


def affine_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray):
    out = x.reshape(x.shape[0], -1) @ w + b
    return out, (x, w, b)


def affine_backward(dout: np.ndarray, cache):
    x, w, _ = cache
    x2 = x.reshape(x.shape[0], -1)
    dx = (dout @ w.T).reshape(x.shape)
    dw = x2.T @ dout
    db = dout.sum(axis=0)
    return dx, dw, db


def relu_forward(x: np.ndarray):
    return np.maximum(0.0, x), x


def relu_backward(dout: np.ndarray, cache):
    x = cache
    return dout * (x > 0)


def batchnorm_forward(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, bn_params: Dict):
    """Batch normalisation.

    Train mode normalises with batch statistics and updates running stats;
    test mode (bn_params["mode"] == "test") uses the running stats instead.
    """
    eps = bn_params.get("eps", 1e-5)
    if bn_params.get("mode") == "test":
        sigma = np.sqrt(bn_params["running_var"] + eps)
        xhat = (x - bn_params["running_mean"]) / sigma
        out = gamma * xhat + beta
        return out, {"xhat": xhat, "gamma": gamma, "sigma": sigma, "mode": "test", "eps": eps}

    momentum = bn_params.get("momentum", 0.9)
    mu = x.mean(axis=0)
    var = x.var(axis=0)
    sigma = np.sqrt(var + eps)
    xhat = (x - mu) / sigma
    out = gamma * xhat + beta

    running_mean = bn_params.setdefault("running_mean", np.zeros_like(mu))
    running_var = bn_params.setdefault("running_var", np.zeros_like(var))
    bn_params["running_mean"] = momentum * running_mean + (1 - momentum) * mu
    bn_params["running_var"] = momentum * running_var + (1 - momentum) * var

    return out, {"xhat": xhat, "gamma": gamma, "sigma": sigma, "mode": "train", "eps": eps}


def batchnorm_backward(dout: np.ndarray, cache: Dict):
    xhat, gamma, sigma, mode = cache["xhat"], cache["gamma"], cache["sigma"], cache["mode"]
    if mode == "test":
        dx = dout * gamma / sigma
        return dx, None, None

    dbeta = dout.sum(axis=0)
    dgamma = np.sum(dout * xhat, axis=0)
    dxhat = dout * gamma
    n = dout.shape[0]
    dx = (dxhat - dxhat.sum(axis=0) / n - xhat * (dxhat * xhat).sum(axis=0) / n) / sigma
    return dx, dgamma, dbeta


def dropout_forward(x: np.ndarray, p: float, mode: str, rng: np.random.Generator | None = None):
    """Inverted dropout. `p` is the probability of keeping a unit."""
    if mode == "test":
        return x, (None, p, mode)
    if p <= 0:
        raise ValueError("dropout keep probability must be > 0")
    rng = rng if rng is not None else np.random.default_rng()
    mask = (rng.random(x.shape) < p) / p
    return x * mask, (mask, p, mode)


def dropout_backward(dout: np.ndarray, cache):
    mask, _, _ = cache
    if mask is None:
        return dout
    return dout * mask
