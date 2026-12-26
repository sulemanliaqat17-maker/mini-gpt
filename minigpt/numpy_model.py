"""Runs the trained model with NumPy only, so the demo does not need PyTorch."""
import json

import numpy as np


def export(model, path):
    weights = {k: v.detach().cpu().numpy().astype(np.float16) for k, v in model.state_dict().items()}
    np.savez_compressed(path, config=json.dumps(vars(model.config)), **weights)


def _gelu(x):
    # The exact GELU needs the error function; this approximation is accurate to about 1e-7.
    z = np.abs(x) / np.sqrt(2)
    t = 1 / (1 + 0.3275911 * z)
    erf = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    return x * 0.5 * (1 + np.sign(x) * erf)


class NumpyGPT:
    def __init__(self, path):
        with np.load(path) as saved:
            self.config = json.loads(str(saved["config"]))
            self.w = {k: saved[k].astype(np.float32) for k in saved.files if k != "config"}

    def _linear(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def _norm(self, name, x):
        centred = x - x.mean(-1, keepdims=True)
        return centred / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * self.w[name + ".weight"] + self.w[name + ".bias"]

    def logits(self, ids, cache=None):
        """Takes new token ids, returns their logits and the updated cache."""
        start = cache[0][0].shape[1] if cache else 0
        heads, time, new = self.config["heads"], len(ids), []
        x = self.w["tokens.weight"][ids] + self.w["positions.weight"][start:start + time]
        for i in range(self.config["layers"]):
            b = f"blocks.{i}."
            parts = np.split(self._linear(b + "attention.project", self._norm(b + "norm1", x)), 3, axis=-1)
            q, k, v = (p.reshape(time, heads, -1).transpose(1, 0, 2) for p in parts)
            if cache:
                k, v = np.concatenate([cache[i][0], k], 1), np.concatenate([cache[i][1], v], 1)
            new.append((k, v))
            scores = q @ k.transpose(0, 2, 1) / np.sqrt(k.shape[-1])
            scores[:, np.triu(np.ones((time, start + time), bool), start + 1)] = -np.inf
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            mixed = (scores / scores.sum(-1, keepdims=True)) @ v
            x = x + self._linear(b + "attention.out", mixed.transpose(1, 0, 2).reshape(time, -1))
            x = x + self._linear(b + "mlp.2", _gelu(self._linear(b + "mlp.0", self._norm(b + "norm2", x))))
        return self._norm("norm", x) @ self.w["tokens.weight"].T, new

    def stream(self, ids, count, temperature=0.7, top_k=40, seed=0):
        rng, context = np.random.default_rng(seed), self.config["context"]
        ids, cache = list(ids), None
        step = ids[-context:]
        for _ in range(count):
            if cache and cache[0][0].shape[1] >= context:
                cache, step = None, ids[-context // 2:]
            logits, cache = self.logits(step, cache)
            last = logits[-1] / temperature
            keep = np.argpartition(-last, top_k)[:top_k]
            p = np.exp(last[keep] - last[keep].max())
            ids.append(int(rng.choice(keep, p=p / p.sum())))
            step = ids[-1:]
            yield ids
