"""CS231n Assignment 1: Multiclass SVM loss and analytic gradient."""

from __future__ import annotations

import numpy as np


def svm_loss_naive(W: np.ndarray, X: np.ndarray, y: np.ndarray, reg: float):
    """Loop-based reference implementation. W: (D, C), X: (N, D), y: (N,)."""
    n, c = X.shape[0], W.shape[1]
    loss = 0.0
    dW = np.zeros_like(W)
    for i in range(n):
        scores = X[i] @ W
        correct = scores[y[i]]
        for j in range(c):
            if j == y[i]:
                continue
            margin = scores[j] - correct + 1.0
            if margin > 0:
                loss += margin
                dW[:, j] += X[i]
                dW[:, y[i]] -= X[i]
    loss = loss / n + 0.5 * reg * np.sum(W * W)
    dW = dW / n + reg * W
    return loss, dW


def svm_loss_vectorized(W: np.ndarray, X: np.ndarray, y: np.ndarray, reg: float):
    n = X.shape[0]
    scores = X @ W  # (N, C)
    correct = scores[np.arange(n), y][:, None]
    margins = np.maximum(0.0, scores - correct + 1.0)
    margins[np.arange(n), y] = 0.0
    loss = margins.sum() / n + 0.5 * reg * np.sum(W * W)

    mask = (margins > 0).astype(float)  # (N, C)
    mask[np.arange(n), y] = -mask.sum(axis=1)
    dW = X.T @ mask / n + reg * W
    return float(loss), dW
