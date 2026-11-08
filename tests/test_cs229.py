import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs229.linear_models import (  # noqa: E402
    add_intercept,
    gda_fit,
    gda_predict,
    least_squares,
    linear_regression_gd,
    logistic_loss_grad,
    logistic_regression_gd,
    sigmoid,
)

rng = np.random.default_rng(7)


class LinearRegressionTests(unittest.TestCase):
    def test_least_squares_recovers_exact_parameters(self):
        X = rng.normal(size=(20, 2))
        true_theta = np.array([1.5, -2.0, 0.5])
        y = add_intercept(X) @ true_theta
        theta = least_squares(X, y)
        np.testing.assert_allclose(theta, true_theta, atol=1e-9)

    def test_gradient_descent_approaches_closed_form(self):
        X = rng.normal(size=(30, 2))
        y = X @ np.array([2.0, -1.0]) + 0.5
        closed = least_squares(X, y)
        gd = linear_regression_gd(X, y, lr=0.1, steps=4000)
        np.testing.assert_allclose(gd, closed, atol=2e-2)


class LogisticRegressionTests(unittest.TestCase):
    def test_sigmoid_properties(self):
        self.assertAlmostEqual(float(sigmoid(np.array(0.0))), 0.5)
        self.assertGreater(float(sigmoid(np.array(10.0))), 0.999)
        self.assertLess(float(sigmoid(np.array(-10.0))), 0.001)

    def test_gradient_is_correct(self):
        X = add_intercept(rng.normal(size=(8, 3)))
        y = rng.integers(0, 2, size=8).astype(float)
        theta = rng.normal(size=4)
        _, grad = logistic_loss_grad(theta, X, y)
        eps = 1e-6
        for i in range(len(theta)):
            up, dn = theta.copy(), theta.copy()
            up[i] += eps
            dn[i] -= eps
            num = (logistic_loss_grad(up, X, y)[0] - logistic_loss_grad(dn, X, y)[0]) / (2 * eps)
            self.assertAlmostEqual(grad[i], num, places=5)

    def test_separable_data_is_classified_perfectly(self):
        X0 = rng.normal(loc=(-2.0, -2.0), scale=0.5, size=(30, 2))
        X1 = rng.normal(loc=(2.0, 2.0), scale=0.5, size=(30, 2))
        X = np.vstack([X0, X1])
        y = np.array([0] * 30 + [1] * 30, dtype=float)
        theta = logistic_regression_gd(X, y, lr=0.5, steps=1500)
        preds = (sigmoid(add_intercept(X) @ theta) >= 0.5).astype(float)
        self.assertEqual(float(np.mean(preds == y)), 1.0)


class GDATests(unittest.TestCase):
    def test_fit_and_predict_gaussian_classes(self):
        cov = np.array([[1.0, 0.2], [0.2, 1.0]])
        X0 = rng.multivariate_normal([-2.0, 0.0], cov, size=200)
        X1 = rng.multivariate_normal([2.0, 0.0], cov, size=200)
        X = np.vstack([X0, X1])
        y = np.array([0] * 200 + [1] * 200)
        model = gda_fit(X, y)
        np.testing.assert_allclose(model["means"][0], [-2.0, 0.0], atol=0.25)
        np.testing.assert_allclose(model["means"][1], [2.0, 0.0], atol=0.25)
        self.assertAlmostEqual(model["priors"][0], 0.5)
        np.testing.assert_allclose(model["cov"], cov, atol=0.25)
        self.assertGreater(float(np.mean(gda_predict(model, X) == y)), 0.9)


if __name__ == "__main__":
    unittest.main()
