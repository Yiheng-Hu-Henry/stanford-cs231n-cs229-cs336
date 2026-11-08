"""CS336: a decoder-only Transformer written from scratch in numpy, with analytic gradients.

Covers: token/position embeddings, LayerNorm, causal multi-head self-attention,
GELU MLP, residual connections, tied-free output head, cross-entropy loss and
Adam. Small enough to gradient-check on a laptop.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Primitive layers
# --------------------------------------------------------------------------- #
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    """Tanh-approximated GELU."""
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x**3)))


def gelu_backward(dout: np.ndarray, x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x**3)
    t = np.tanh(u)
    du = c * (1.0 + 3 * 0.044715 * x**2)
    return dout * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * du)


def layernorm_forward(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    sigma = np.sqrt(var + eps)
    xhat = (x - mu) / sigma
    return xhat * g + b, {"xhat": xhat, "sigma": sigma, "g": g}


def layernorm_backward(dout: np.ndarray, cache: Dict):
    xhat, sigma, g = cache["xhat"], cache["sigma"], cache["g"]
    dg = np.sum(dout * xhat, axis=0)
    db = np.sum(dout, axis=0)
    dxhat = dout * g
    dx = (dxhat - dxhat.mean(axis=-1, keepdims=True) - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)) / sigma
    return dx, dg, db


def _split_heads(x: np.ndarray, n_heads: int) -> np.ndarray:
    t, d = x.shape
    return x.reshape(t, n_heads, d // n_heads).transpose(1, 0, 2)  # (H, T, hd)


def _merge_heads(x: np.ndarray) -> np.ndarray:
    h, t, hd = x.shape
    return x.transpose(1, 0, 2).reshape(t, h * hd)


def attention_forward(h: np.ndarray, wq, wk, wv, wo, n_heads: int):
    t, d = h.shape
    hd = d // n_heads
    q = _split_heads(h @ wq, n_heads)
    k = _split_heads(h @ wk, n_heads)
    v = _split_heads(h @ wv, n_heads)

    scores = q @ k.transpose(0, 2, 1) / np.sqrt(hd)  # (H, T, T)
    causal = np.triu(np.ones((t, t), dtype=bool), k=1)
    scores = np.where(causal[None, :, :], -1e9, scores)
    attn = softmax(scores, axis=-1)
    ctx = attn @ v  # (H, T, hd)
    merged = _merge_heads(ctx)  # (T, d)
    out = merged @ wo

    cache = {"h": h, "wq": wq, "wk": wk, "wv": wv, "wo": wo, "q": q, "k": k, "v": v, "attn": attn, "merged": merged, "n_heads": n_heads}
    return out, cache


def attention_backward(dout: np.ndarray, cache: Dict):
    h, q, k, v, attn = cache["h"], cache["q"], cache["k"], cache["v"], cache["attn"]
    wq, wk, wv, wo = cache["wq"], cache["wk"], cache["wv"], cache["wo"]
    n_heads = cache["n_heads"]
    t, d = h.shape
    hd = d // n_heads

    dwo = cache["merged"].T @ dout
    dmerged = dout @ wo.T
    dctx = _split_heads(dmerged, n_heads)  # (H, T, hd)

    dattn = dctx @ v.transpose(0, 2, 1)  # (H, T, T)
    dv = attn.transpose(0, 2, 1) @ dctx  # (H, T, hd)

    # softmax backward (masked entries have attn == 0 so their gradient is 0)
    dscores = attn * (dattn - np.sum(dattn * attn, axis=-1, keepdims=True))
    dscores = dscores / np.sqrt(hd)

    dq = dscores @ k  # (H, T, hd)
    dk = dscores.transpose(0, 2, 1) @ q  # (H, T, hd)

    dq_m, dk_m, dv_m = _merge_heads(dq), _merge_heads(dk), _merge_heads(dv)
    dwq = h.T @ dq_m
    dwk = h.T @ dk_m
    dwv = h.T @ dv_m
    dh = dq_m @ wq.T + dk_m @ wk.T + dv_m @ wv.T
    return dh, {"wq": dwq, "wk": dwk, "wv": dwv, "wo": dwo}


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class MiniGPT:
    """A small decoder-only Transformer with analytic gradients."""

    def __init__(
        self,
        vocab_size: int = 8,
        block_size: int = 8,
        d_model: int = 8,
        n_heads: int = 2,
        d_ff: int = 16,
        n_layers: int = 1,
        seed: int = 0,
    ):
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers

        rng = np.random.default_rng(seed)
        s = 0.2
        p: Dict[str, np.ndarray] = {
            "wte": rng.normal(0, s, (vocab_size, d_model)),
            "wpe": rng.normal(0, s, (block_size, d_model)),
            "ln_f_g": np.ones(d_model),
            "ln_f_b": np.zeros(d_model),
            "w_out": rng.normal(0, s, (d_model, vocab_size)),
            "b_out": np.zeros(vocab_size),
        }
        for i in range(n_layers):
            pre = f"L{i}."
            p[pre + "ln1_g"] = np.ones(d_model)
            p[pre + "ln1_b"] = np.zeros(d_model)
            p[pre + "wq"] = rng.normal(0, s, (d_model, d_model))
            p[pre + "wk"] = rng.normal(0, s, (d_model, d_model))
            p[pre + "wv"] = rng.normal(0, s, (d_model, d_model))
            p[pre + "wo"] = rng.normal(0, s, (d_model, d_model))
            p[pre + "ln2_g"] = np.ones(d_model)
            p[pre + "ln2_b"] = np.zeros(d_model)
            p[pre + "w1"] = rng.normal(0, s, (d_model, d_ff))
            p[pre + "b1"] = np.zeros(d_ff)
            p[pre + "w2"] = rng.normal(0, s, (d_ff, d_model))
            p[pre + "b2"] = np.zeros(d_model)
        self.params = p

    # ---- forward / loss -------------------------------------------------- #
    def forward(self, idx: np.ndarray):
        t = len(idx)
        if t > self.block_size:
            raise ValueError("sequence longer than block_size")
        x = self.params["wte"][idx] + self.params["wpe"][:t]
        caches: List[Dict] = []

        for i in range(self.n_layers):
            pre = f"L{i}."
            h1, c_ln1 = layernorm_forward(x, self.params[pre + "ln1_g"], self.params[pre + "ln1_b"])
            a, c_attn = attention_forward(
                h1,
                self.params[pre + "wq"],
                self.params[pre + "wk"],
                self.params[pre + "wv"],
                self.params[pre + "wo"],
                self.n_heads,
            )
            x = x + a

            h2, c_ln2 = layernorm_forward(x, self.params[pre + "ln2_g"], self.params[pre + "ln2_b"])
            pre_act = h2 @ self.params[pre + "w1"] + self.params[pre + "b1"]
            act = gelu(pre_act)
            m = act @ self.params[pre + "w2"] + self.params[pre + "b2"]
            x = x + m

            caches.append(
                {
                    "ln1": c_ln1,
                    "attn": c_attn,
                    "ln2": c_ln2,
                    "mlp_in": h2,
                    "pre_act": pre_act,
                    "act": act,
                }
            )

        xf, c_lnf = layernorm_forward(x, self.params["ln_f_g"], self.params["ln_f_b"])
        logits = xf @ self.params["w_out"] + self.params["b_out"]
        cache = {"idx": idx, "t": t, "xf": xf, "ln_f": c_lnf, "layers": caches}
        return logits, cache

    def loss(self, tokens: np.ndarray) -> Tuple[float, Dict[str, np.ndarray]]:
        """Cross-entropy next-token loss for a sequence of length T+1."""
        logits, cache = self.forward(tokens[:-1])
        targets = tokens[1:]
        probs = softmax(logits, axis=-1)
        t = len(targets)
        loss = -np.mean(np.log(probs[np.arange(t), targets] + 1e-12))

        dlogits = probs.copy()
        dlogits[np.arange(t), targets] -= 1.0
        dlogits /= t
        grads = self.backward(dlogits, cache)
        return float(loss), grads

    def backward(self, dlogits: np.ndarray, cache: Dict) -> Dict[str, np.ndarray]:
        idx, t, xf = cache["idx"], cache["t"], cache["xf"]
        g: Dict[str, np.ndarray] = {}

        g["w_out"] = xf.T @ dlogits
        g["b_out"] = dlogits.sum(axis=0)
        dxf = dlogits @ self.params["w_out"].T

        dx, g["ln_f_g"], g["ln_f_b"] = layernorm_backward(dxf, cache["ln_f"])

        for i in reversed(range(self.n_layers)):
            pre = f"L{i}."
            lc = cache["layers"][i]

            # MLP branch
            g[pre + "w2"] = lc["act"].T @ dx
            g[pre + "b2"] = dx.sum(axis=0)
            dact = dx @ self.params[pre + "w2"].T
            dpre = gelu_backward(dact, lc["pre_act"])
            g[pre + "w1"] = lc["mlp_in"].T @ dpre
            g[pre + "b1"] = dpre.sum(axis=0)
            dmlp_in = dpre @ self.params[pre + "w1"].T
            dx_ln2, g[pre + "ln2_g"], g[pre + "ln2_b"] = layernorm_backward(dmlp_in, lc["ln2"])
            dx = dx + dx_ln2

            # Attention branch
            dh, ag = attention_backward(dx, lc["attn"])
            for k, v in ag.items():
                g[pre + k] = v
            dx_ln1, g[pre + "ln1_g"], g[pre + "ln1_b"] = layernorm_backward(dh, lc["ln1"])
            dx = dx + dx_ln1

        # Embeddings
        d_wte = np.zeros_like(self.params["wte"])
        np.add.at(d_wte, idx, dx)
        g["wte"] = d_wte
        d_wpe = np.zeros_like(self.params["wpe"])
        d_wpe[:t] = dx
        g["wpe"] = d_wpe
        return g

    def step(self, grads: Dict[str, np.ndarray], lr: float = 1e-2) -> None:
        for k in self.params:
            self.params[k] -= lr * grads[k]

    def generate(self, tokens: np.ndarray, max_new_tokens: int) -> np.ndarray:
        """Greedy decoding."""
        out = list(int(t) for t in tokens)
        for _ in range(max_new_tokens):
            ctx = np.array(out[-self.block_size :])
            logits, _ = self.forward(ctx)
            out.append(int(np.argmax(logits[-1])))
        return np.array(out)


class Adam:
    """Adam optimiser operating on a parameter dict in place."""

    def __init__(self, params: Dict[str, np.ndarray], lr: float = 0.05, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads: Dict[str, np.ndarray]) -> None:
        self.t += 1
        for k in self.params:
            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * g * g
            m_hat = self.m[k] / (1 - self.beta1**self.t)
            v_hat = self.v[k] / (1 - self.beta2**self.t)
            self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
