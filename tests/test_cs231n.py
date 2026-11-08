import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs231n.a1.classifiers.knn import KNearestNeighbor  # noqa: E402
from cs231n.a1.classifiers.linear_svm import svm_loss_naive, svm_loss_vectorized  # noqa: E402
from cs231n.a1.classifiers.softmax import softmax_loss_naive, softmax_loss_vectorized  # noqa: E402
from cs231n.a2.layers import (  # noqa: E402
    affine_backward,
    affine_forward,
    batchnorm_backward,
    batchnorm_forward,
    dropout_backward,
    dropout_forward,
    relu_backward,
    relu_forward,
)
from cs231n.a2.optim import Adam, SGDMomentum  # noqa: E402
from cs231n.a2.two_layer_net import TwoLayerNet  # noqa: E402
from cs231n.a3.conv import conv2d_forward, max_pool_forward, residual_block  # noqa: E402

rng = np.random.default_rng(0)


def numeric_grad(f, x, eps=1e-5, n_samples=None):
    """Central-difference gradient of scalar f w.r.t. array x (optionally a random subset of entries)."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    idxs = []
    while not it.finished:
        idxs.append(it.multi_index)
        it.iternext()
    if n_samples is not None:
        idxs = [idxs[i] for i in rng.choice(len(idxs), size=min(n_samples, len(idxs)), replace=False)]
    for idx in idxs:
        old = x[idx]
        x[idx] = old + eps
        up = f()
        x[idx] = old - eps
        down = f()
        x[idx] = old
        grad[idx] = (up - down) / (2 * eps)
    return grad


class KnnTests(unittest.TestCase):
    def test_training_points_are_their_own_neighbours(self):
        X = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        y = np.array([0, 1, 2])
        clf = KNearestNeighbor()
        clf.train(X, y)
        self.assertEqual(clf.predict(X, k=1).tolist(), [0, 1, 2])

    def test_distance_matrix_properties(self):
        X = rng.normal(size=(5, 3))
        X2 = rng.normal(size=(4, 3))
        d = KNearestNeighbor.l2_distance(X, X2)
        self.assertEqual(d.shape, (5, 4))
        brute = np.array([[np.sum((a - b) ** 2) for b in X2] for a in X])
        np.testing.assert_allclose(d, brute, atol=1e-8)

    def test_majority_vote_with_k3(self):
        X_train = np.array([[0.0], [0.2], [1.0], [1.1]])
        y_train = np.array([0, 0, 1, 0])
        clf = KNearestNeighbor()
        clf.train(X_train, y_train)
        # test point 0.1: neighbours 0.0(0), 0.2(0), 1.0(1) -> majority 0
        self.assertEqual(clf.predict(np.array([[0.1]]), k=3).tolist(), [0])


class LossTests(unittest.TestCase):
    def _setup(self):
        n, d, c = 6, 5, 4
        X = rng.normal(size=(n, d))
        y = rng.integers(c, size=n)
        W = rng.normal(size=(d, c)) * 0.1
        return X, y, W

    def test_svm_naive_matches_vectorised(self):
        X, y, W = self._setup()
        loss_a, grad_a = svm_loss_naive(W, X, y, 0.3)
        loss_b, grad_b = svm_loss_vectorized(W, X, y, 0.3)
        self.assertAlmostEqual(loss_a, loss_b, places=10)
        np.testing.assert_allclose(grad_a, grad_b, atol=1e-12)

    def test_softmax_naive_matches_vectorised(self):
        X, y, W = self._setup()
        loss_a, grad_a = softmax_loss_naive(W, X, y, 0.3)
        loss_b, grad_b = softmax_loss_vectorized(W, X, y, 0.3)
        self.assertAlmostEqual(loss_a, loss_b, places=10)
        np.testing.assert_allclose(grad_a, grad_b, atol=1e-12)

    def test_svm_numeric_gradient(self):
        X, y, W = self._setup()
        W2 = W.copy()
        _, grad = svm_loss_vectorized(W2, X, y, 0.3)
        num = numeric_grad(lambda: svm_loss_vectorized(W2, X, y, 0.3)[0], W2)
        np.testing.assert_allclose(grad, num, rtol=1e-5, atol=1e-7)

    def test_softmax_numeric_gradient(self):
        X, y, W = self._setup()
        W2 = W.copy()
        _, grad = softmax_loss_vectorized(W2, X, y, 0.3)
        num = numeric_grad(lambda: softmax_loss_vectorized(W2, X, y, 0.3)[0], W2)
        np.testing.assert_allclose(grad, num, rtol=1e-5, atol=1e-7)


class LayerTests(unittest.TestCase):
    def test_affine_backward(self):
        x = rng.normal(size=(3, 2, 4))
        w = rng.normal(size=(8, 5))
        b = rng.normal(size=5)
        out, cache = affine_forward(x, w, b)
        self.assertEqual(out.shape, (3, 5))
        dout = rng.normal(size=(3, 5))
        dx, dw, db = affine_backward(dout, cache)
        x2, w2, b2 = x.copy(), w.copy(), b.copy()
        np.testing.assert_allclose(db, numeric_grad(lambda: np.sum(affine_forward(x2, w2, b2)[0] * dout), b2), atol=1e-6)
        np.testing.assert_allclose(dw, numeric_grad(lambda: np.sum(affine_forward(x2, w2, b2)[0] * dout), w2), atol=1e-6)
        np.testing.assert_allclose(dx, numeric_grad(lambda: np.sum(affine_forward(x2, w2, b2)[0] * dout), x2), atol=1e-6)

    def test_relu(self):
        x = rng.normal(size=(4, 3))
        out, cache = relu_forward(x)
        self.assertTrue(np.all(out >= 0))
        dout = rng.normal(size=(4, 3))
        dx = relu_backward(dout, cache)
        np.testing.assert_allclose(dx, dout * (x > 0))

    def test_batchnorm_forward_normalises_and_backward_is_correct(self):
        x = rng.normal(loc=3.0, scale=2.0, size=(6, 4))
        gamma = rng.uniform(0.5, 1.5, size=4)
        beta = rng.normal(size=4)
        out, cache = batchnorm_forward(x, gamma, beta, {})
        self.assertTrue(np.allclose(out.mean(axis=0), beta, atol=1e-9))
        dout = rng.normal(size=(6, 4))
        dx, dgamma, dbeta = batchnorm_backward(dout, cache)

        def f():
            o, _ = batchnorm_forward(x, gamma, beta, {})
            return float(np.sum(o * dout))

        np.testing.assert_allclose(dx, numeric_grad(f, x), atol=1e-6)
        np.testing.assert_allclose(dgamma, numeric_grad(f, gamma), atol=1e-5)
        np.testing.assert_allclose(dbeta, numeric_grad(f, beta), atol=1e-5)

    def test_batchnorm_test_mode_uses_running_stats(self):
        x = rng.normal(size=(8, 3))
        params = {"eps": 1e-5}
        batchnorm_forward(x, np.ones(3), np.zeros(3), params)
        params["mode"] = "test"
        out, _ = batchnorm_forward(x[:2], np.ones(3), np.zeros(3), params)
        expected = (x[:2] - params["running_mean"]) / np.sqrt(params["running_var"] + params["eps"])
        np.testing.assert_allclose(out, expected, atol=1e-9)

    def test_dropout_scaling_and_test_mode(self):
        x = np.ones((200, 10))
        out, cache = dropout_forward(x, 0.5, "train", np.random.default_rng(1))
        self.assertAlmostEqual(out.mean(), 1.0, delta=0.05)
        self.assertTrue(set(np.unique(out)) <= {0.0, 2.0})
        np.testing.assert_allclose(dropout_backward(np.ones_like(out), cache), out)
        out_test, _ = dropout_forward(x, 0.5, "test")
        np.testing.assert_allclose(out_test, x)

    def test_optimisers_update_parameters(self):
        params = {"w": np.array([1.0, 2.0])}
        grads = {"w": np.array([1.0, 1.0])}
        SGDMomentum(params, lr=0.1, momentum=0.9).step(grads)
        np.testing.assert_allclose(params["w"], [0.9, 1.9])
        params = {"w": np.zeros(3)}
        opt = Adam(params, lr=0.1)
        opt.step({"w": np.array([1.0, 1.0, 1.0])})
        np.testing.assert_allclose(params["w"], [-0.1, -0.1, -0.1], atol=1e-6)


class TwoLayerNetTests(unittest.TestCase):
    def test_loss_decreases_and_accuracy_beats_chance(self):
        rng2 = np.random.default_rng(42)
        centers = np.array([[3.0, 0.0], [-3.0, 0.0], [0.0, 3.0]])
        X = np.vstack([rng2.normal(c, 0.6, size=(40, 2)) for c in centers])
        y = np.repeat([0, 1, 2], 40)
        net = TwoLayerNet(2, 32, 3, seed=1)
        first, last = net.train(X, y, steps=250, lr=0.05, reg=1e-3, dropout=0.9, seed=2)
        self.assertLess(last, first * 0.5)
        acc = np.mean(net.predict(X) == y)
        self.assertGreater(acc, 0.85)

    def test_gradients_match_numeric(self):
        X = rng.normal(size=(4, 3))
        y = rng.integers(0, 2, size=4)
        net = TwoLayerNet(3, 5, 2, seed=3)
        _, grads = net.loss(X, y, reg=0.1)
        w = net.params["W1"]
        eps = 1e-6
        for idx in [(0, 0), (1, 2), (2, 4)]:
            old = w[idx]
            w[idx] = old + eps
            up, _ = net.loss(X, y, reg=0.1)
            w[idx] = old - eps
            down, _ = net.loss(X, y, reg=0.1)
            w[idx] = old
            self.assertAlmostEqual(grads["W1"][idx], (up - down) / (2 * eps), places=5)


class ConvTests(unittest.TestCase):
    def test_conv2d_hand_example(self):
        x = np.arange(1.0, 10.0).reshape(1, 1, 3, 3)
        w = np.array([[[[1.0, 0.0], [0.0, -1.0]]]])
        b = np.zeros(1)
        out = conv2d_forward(x, w, b, stride=1, pad=0)
        np.testing.assert_allclose(out, np.array([[[[-4.0, -4.0], [-4.0, -4.0]]]]))

    def test_conv2d_shapes_with_padding_and_stride(self):
        x = rng.normal(size=(2, 3, 5, 5))
        w = rng.normal(size=(4, 3, 3, 3))
        b = rng.normal(size=4)
        self.assertEqual(conv2d_forward(x, w, b, stride=1, pad=1).shape, (2, 4, 5, 5))
        self.assertEqual(conv2d_forward(x, w, b, stride=2, pad=1).shape, (2, 4, 3, 3))

    def test_conv2d_matches_im2col_reference(self):
        x = rng.normal(size=(1, 2, 4, 4))
        w = rng.normal(size=(3, 2, 3, 3))
        b = rng.normal(size=3)
        out = conv2d_forward(x, w, b, stride=1, pad=1)
        cols = []
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        for i in range(4):
            for j in range(4):
                cols.append(xp[:, :, i : i + 3, j : j + 3].reshape(2, -1))
        cols_mat = np.array(cols).reshape(4, 4, 2, 3, 3)  # (H, W, C_in, KH, KW)
        ref = np.einsum("hwckl,ockl->ohw", cols_mat, w) + b[:, None, None]
        np.testing.assert_allclose(out, ref[None], atol=1e-10)

    def test_max_pool(self):
        x = np.array([[[[1.0, 3.0, 2.0, 0.0], [5.0, 2.0, 1.0, 1.0], [0.0, 0.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0]]]])
        out = max_pool_forward(x, pool=2, stride=2)
        np.testing.assert_allclose(out, np.array([[[[5.0, 2.0], [2.0, 8.0]]]]))

    def test_residual_block_identity_with_zero_weights(self):
        x = rng.normal(size=(2, 3, 4, 4))
        zeros_conv = np.zeros((3, 3, 3, 3))
        zeros_bias = np.zeros(3)
        out = residual_block(
            x, zeros_conv, zeros_bias, zeros_conv, zeros_bias,
            (np.ones(3), np.zeros(3), {}), (np.ones(3), np.zeros(3), {}),
        )
        np.testing.assert_allclose(out, x, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
