import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cs336.mini_gpt import Adam, MiniGPT, gelu, gelu_backward, layernorm_backward, layernorm_forward, softmax  # noqa: E402


def tiny_model(seed: int = 0) -> MiniGPT:
    return MiniGPT(vocab_size=6, block_size=8, d_model=4, n_heads=2, d_ff=6, n_layers=1, seed=seed)


class PrimitiveTests(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self):
        x = np.random.default_rng(0).normal(size=(3, 5))
        p = softmax(x, axis=-1)
        np.testing.assert_allclose(p.sum(axis=-1), 1.0)

    def test_gelu_gradient(self):
        x = np.linspace(-3, 3, 11)
        dout = np.ones_like(x)
        analytic = gelu_backward(dout, x)
        eps = 1e-6
        numeric = (gelu(x + eps) - gelu(x - eps)) / (2 * eps)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)

    def test_layernorm_forward_and_backward(self):
        rng = np.random.default_rng(1)
        x = rng.normal(loc=2.0, scale=3.0, size=(3, 4))
        g = rng.uniform(0.5, 1.5, size=4)
        b = rng.normal(size=4)
        out, cache = layernorm_forward(x, g, b)
        plain = layernorm_forward(x, np.ones(4), np.zeros(4))[0]
        np.testing.assert_allclose(plain.mean(axis=-1), 0.0, atol=1e-9)
        np.testing.assert_allclose(plain.var(axis=-1), 1.0, atol=1e-3)
        with_bias = layernorm_forward(x, np.ones(4), b)[0]
        np.testing.assert_allclose(with_bias.mean(axis=-1), np.mean(b), atol=1e-9)
        dout = rng.normal(size=(3, 4))
        dx, dg, db = layernorm_backward(dout, cache)

        def f():
            o, _ = layernorm_forward(x, g, b)
            return float(np.sum(o * dout))

        eps = 1e-6
        num_dx = np.zeros_like(x)
        for idx in np.ndindex(x.shape):
            xp, xm = x.copy(), x.copy()
            xp[idx] += eps
            xm[idx] -= eps
            num_dx[idx] = (
                float(np.sum(layernorm_forward(xp, g, b)[0] * dout))
                - float(np.sum(layernorm_forward(xm, g, b)[0] * dout))
            ) / (2 * eps)
        np.testing.assert_allclose(dx, num_dx, atol=1e-5)
        self.assertEqual(dg.shape, g.shape)
        self.assertEqual(db.shape, b.shape)


class MiniGPTTests(unittest.TestCase):
    def test_loss_is_finite_and_causal(self):
        model = tiny_model()
        tokens = np.array([0, 1, 2, 3, 4])
        logits, _ = model.forward(tokens)
        self.assertEqual(logits.shape, (5, 6))
        self.assertTrue(np.all(np.isfinite(logits)))

        # changing the last token must not change logits at earlier positions
        alt = tokens.copy()
        alt[-1] = 5
        logits_alt, _ = model.forward(alt)
        np.testing.assert_allclose(logits[:-1], logits_alt[:-1], atol=1e-12)

    def test_analytic_gradients_match_numeric(self):
        model = tiny_model(seed=2)
        tokens = np.array([0, 1, 2, 3, 4])
        loss, grads = model.loss(tokens)
        self.assertGreater(loss, 0.0)
        eps = 1e-6
        checked = 0
        for name, param in model.params.items():
            # sample a few entries per parameter tensor to keep the test fast
            flat = param.ravel()
            step = max(1, flat.size // 6)
            for j in range(0, flat.size, step):
                orig = flat[j]
                flat[j] = orig + eps
                up, _ = model.loss(tokens)
                flat[j] = orig - eps
                down, _ = model.loss(tokens)
                flat[j] = orig
                num = (up - down) / (2 * eps)
                self.assertAlmostEqual(
                    float(grads[name].ravel()[j]), num, delta=2e-4, msg=f"{name}[{j}]"
                )
                checked += 1
        self.assertGreater(checked, 20)

    def test_training_reduces_loss(self):
        model = tiny_model(seed=3)
        tokens = np.array([0, 1, 2, 3, 4, 5, 0, 1])
        optim = Adam(model.params, lr=0.05)
        losses = []
        for _ in range(120):
            loss, grads = model.loss(tokens)
            optim.step(grads)
            losses.append(loss)
        self.assertLess(losses[-1], losses[0] * 0.5, losses[:1] + losses[-1:])

    def test_generate_is_greedy_and_extends_prompt(self):
        model = tiny_model(seed=4)
        prompt = np.array([1, 2])
        out = model.generate(prompt, max_new_tokens=3)
        self.assertEqual(len(out), 5)
        self.assertEqual(out[:2].tolist(), [1, 2])
        again = model.generate(prompt, max_new_tokens=3)
        self.assertEqual(out.tolist(), again.tolist())


if __name__ == "__main__":
    unittest.main()
