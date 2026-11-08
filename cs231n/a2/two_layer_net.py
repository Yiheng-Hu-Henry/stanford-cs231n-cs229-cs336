"""CS231n Assignment 2: two-layer network (affine -> relu -> dropout -> affine -> softmax)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .layers import affine_backward, affine_forward, dropout_backward, dropout_forward, relu_backward, relu_forward
from .optim import Adam


def _softmax_loss(scores: np.ndarray, y: np.ndarray):
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = scores.shape[0]
    loss = -np.sum(np.log(probs[np.arange(n), y] + 1e-12)) / n
    dscores = probs.copy()
    dscores[np.arange(n), y] -= 1.0
    dscores /= n
    return float(loss), dscores


class TwoLayerNet:
    """A small MLP trained with Adam; weights live in `self.params`."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / input_dim), (input_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim),
            "W2": rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, num_classes)),
            "b2": np.zeros(num_classes),
        }

    def loss(
        self, X: np.ndarray, y: np.ndarray, reg: float = 0.0, dropout: float = 1.0, mode: str = "train",
        rng: np.random.Generator | None = None, return_cache: bool = False,
    ):
        a1, c1 = affine_forward(X, self.params["W1"], self.params["b1"])
        h1, c_relu = relu_forward(a1)
        d1, c_drop = dropout_forward(h1, dropout, mode, rng)
        scores, c2 = affine_forward(d1, self.params["W2"], self.params["b2"])
        loss, dscores = _softmax_loss(scores, y)
        loss += 0.5 * reg * (np.sum(self.params["W1"] ** 2) + np.sum(self.params["W2"] ** 2))

        grads: Dict[str, np.ndarray] = {}
        dd1, grads["W2"], grads["b2"] = affine_backward(dscores, c2)
        dh1 = dropout_backward(dd1, c_drop)
        da1 = relu_backward(dh1, c_relu)
        _, grads["W1"], grads["b1"] = affine_backward(da1, c1)
        grads["W1"] += reg * self.params["W1"]
        grads["W2"] += reg * self.params["W2"]
        if return_cache:
            return loss, grads, (c1, c_relu, c_drop, c2)
        return loss, grads

    def train(
        self, X: np.ndarray, y: np.ndarray, steps: int = 300, lr: float = 0.02, reg: float = 1e-3,
        dropout: float = 1.0, seed: int = 0,
    ) -> Tuple[float, float]:
        optim = Adam(self.params, lr=lr)
        rng = np.random.default_rng(seed)
        first, last = None, None
        for _ in range(steps):
            loss, grads = self.loss(X, y, reg=reg, dropout=dropout, mode="train", rng=rng)
            optim.step(grads)
            first = loss if first is None else first
            last = loss
        return float(first), float(last)

    def predict(self, X: np.ndarray) -> np.ndarray:
        a1, _ = affine_forward(X, self.params["W1"], self.params["b1"])
        h1, _ = relu_forward(a1)
        scores, _ = affine_forward(h1, self.params["W2"], self.params["b2"])
        return np.argmax(scores, axis=1)
