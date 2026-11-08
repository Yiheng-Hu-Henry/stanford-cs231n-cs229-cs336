"""CS231n Assignment 1: k-Nearest Neighbour classifier (vectorised)."""

from __future__ import annotations

import numpy as np


class KNearestNeighbor:
    def __init__(self) -> None:
        self.X_train = None
        self.y_train = None

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X_train = X
        self.y_train = y

    @staticmethod
    def l2_distance(X: np.ndarray, X_train: np.ndarray) -> np.ndarray:
        """Squared L2 distance matrix (num_test, num_train)."""
        a2 = np.sum(X**2, axis=1, keepdims=True)
        b2 = np.sum(X_train**2, axis=1, keepdims=True).T
        return np.maximum(a2 + b2 - 2.0 * X @ X_train.T, 0.0)

    def predict(self, X: np.ndarray, k: int = 1) -> np.ndarray:
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("call train() first")
        dists = self.l2_distance(X, self.X_train)
        nearest = np.argsort(dists, axis=1)[:, :k]
        votes = self.y_train[nearest]  # (num_test, k)
        return np.array([np.bincount(row).argmax() for row in votes])
