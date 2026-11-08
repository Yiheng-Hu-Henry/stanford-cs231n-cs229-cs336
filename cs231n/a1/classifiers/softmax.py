"""CS231n Assignment 1: Softmax loss and analytic gradient."""

from __future__ import annotations

import numpy as np


def softmax_loss_naive(W: np.ndarray, X: np.ndarray, y: np.ndarray, reg: float):
    n, c = X.shape[0], W.shape[1]
    loss = 0.0
    dW = np.zeros_like(W)
    for i in range(n):
        scores = X[i] @ W
        scores = scores - np.max(scores)  # shift for numerical stability
        exp_scores = np.exp(scores)
        probs = exp_scores / np.sum(exp_scores)
        loss += -np.log(probs[y[i]])
        for j in range(c):
            dW[:, j] += (probs[j] - (j == y[i])) * X[i]
    loss = loss / n + 0.5 * reg * np.sum(W * W)
    dW = dW / n + reg * W
    return loss, dW


def softmax_loss_vectorized(W: np.ndarray, X: np.ndarray, y: np.ndarray, reg: float):
    n = X.shape[0]
    scores = X @ W
    scores = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # (N, C)
    loss = -np.sum(np.log(probs[np.arange(n), y])) / n + 0.5 * reg * np.sum(W * W)

    dscores = probs.copy()
    dscores[np.arange(n), y] -= 1.0
    dW = X.T @ dscores / n + reg * W
    return float(loss), dW
