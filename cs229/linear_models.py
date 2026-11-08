"""CS229: linear regression, logistic regression and Gaussian discriminant analysis (numpy)."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def add_intercept(X: np.ndarray) -> np.ndarray:
    return np.hstack([np.ones((X.shape[0], 1)), X])


def least_squares(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Closed-form linear regression (normal equations via lstsq)."""
    theta, *_ = np.linalg.lstsq(add_intercept(X), y, rcond=None)
    return theta


def linear_regression_gd(X: np.ndarray, y: np.ndarray, lr: float = 0.05, steps: int = 2000) -> np.ndarray:
    Xb = add_intercept(X)
    theta = np.zeros(Xb.shape[1])
    n = Xb.shape[0]
    for _ in range(steps):
        grad = Xb.T @ (Xb @ theta - y) / n
        theta -= lr * grad
    return theta


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def logistic_loss_grad(theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
    """Binary cross-entropy (mean) and its gradient. X already includes the intercept."""
    z = X @ theta
    # numerically stable log loss
    loss = np.mean(np.logaddexp(0.0, z) - y * z)
    grad = X.T @ (sigmoid(z) - y) / X.shape[0]
    return float(loss), grad


def logistic_regression_gd(X: np.ndarray, y: np.ndarray, lr: float = 0.5, steps: int = 1000) -> np.ndarray:
    Xb = add_intercept(X)
    theta = np.zeros(Xb.shape[1])
    for _ in range(steps):
        _, grad = logistic_loss_grad(theta, Xb, y)
        theta -= lr * grad
    return theta


def gda_fit(X: np.ndarray, y: np.ndarray) -> dict:
    """Fit a Gaussian discriminant analysis model with a shared covariance matrix."""
    classes = np.unique(y)
    n, d = X.shape
    means = {c: X[y == c].mean(axis=0) for c in classes}
    priors = {c: float(np.mean(y == c)) for c in classes}
    cov = np.zeros((d, d))
    for c in classes:
        diff = X[y == c] - means[c]
        cov += diff.T @ diff
    cov /= n
    return {"classes": classes, "means": means, "priors": priors, "cov": cov}


def gda_predict(model: dict, X: np.ndarray) -> np.ndarray:
    """Classify by the quadratic discriminant (shared covariance)."""
    classes = model["classes"]
    inv_cov = np.linalg.inv(model["cov"])
    scores = []
    for c in classes:
        mu = model["means"][c]
        prior = model["priors"][c]
        diff = X - mu
        quad = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
        scores.append(-0.5 * quad + np.log(prior))
    return classes[np.argmax(np.vstack(scores), axis=0)]
