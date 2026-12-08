"""Interpolated Kneser-Ney trigram over BPE tokens (Kneser and Ney, 1995; Chen and Goodman, 1999).

All counts are held in sorted NumPy arrays keyed by integer-encoded n-grams, so scoring a whole
token stream, or a whole vocabulary for sampling, is a handful of vectorised look-ups.
"""

from __future__ import annotations

import numpy as np


def _lookup(keys: np.ndarray, vals: np.ndarray, q: np.ndarray) -> np.ndarray:
    i = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    return np.where(keys[i] == q, vals[i], 0)


def _discount(counts: np.ndarray) -> float:
    n1, n2 = np.sum(counts == 1), np.sum(counts == 2)
    return float(n1 / (n1 + 2 * n2)) if n1 + n2 else 0.75


class KNTrigram:
    def __init__(self, vocab_size: int):
        self.V = vocab_size

    def fit(self, ids: np.ndarray) -> "KNTrigram":
        V = self.V
        ids = ids.astype(np.int64)
        tri = (ids[:-2] * V + ids[1:-1]) * V + ids[2:]
        self.tri_keys, self.tri_cnt = np.unique(tri, return_counts=True)
        self.d3 = _discount(self.tri_cnt)
        # history (a, b): total count and number of distinct followers
        self.ab_keys, inv, self.ab_types = np.unique(self.tri_keys // V, return_inverse=True, return_counts=True)
        self.ab_cnt = np.bincount(inv, weights=self.tri_cnt)
        # lower order uses continuation counts: N1+(. b c) = distinct left contexts of (b, c)
        self.bc_keys, self.bc_n = np.unique(self.tri_keys % (V * V), return_counts=True)
        self.d2 = _discount(self.bc_n)
        self.b_keys, inv, self.b_types = np.unique(self.bc_keys // V, return_inverse=True, return_counts=True)
        self.b_n = np.bincount(inv, weights=self.bc_n)
        big = np.unique(ids[:-1] * V + ids[1:])
        cont = np.bincount(big % V, minlength=V).astype(float)
        self.p1 = (cont + 1) / (cont.sum() + V)  # add-one keeps unseen tokens possible
        return self

    def prob(self, a, b, c) -> np.ndarray:
        V = self.V
        a, b, c = (np.asarray(t, dtype=np.int64) for t in (a, b, c))
        a, b, c = np.broadcast_arrays(a, b, c)
        p1 = self.p1[c]
        bn = _lookup(self.b_keys, self.b_n, b)
        bt = _lookup(self.b_keys, self.b_types, b)
        bcn = _lookup(self.bc_keys, self.bc_n, b * V + c)
        safe = np.maximum(bn, 1)
        p2 = np.where(bn > 0, np.maximum(bcn - self.d2, 0) / safe + self.d2 * bt / safe * p1, p1)
        ab = a * V + b
        hc = _lookup(self.ab_keys, self.ab_cnt, ab)
        ht = _lookup(self.ab_keys, self.ab_types, ab)
        tc = _lookup(self.tri_keys, self.tri_cnt, ab * V + c)
        safe = np.maximum(hc, 1)
        return np.where(hc > 0, np.maximum(tc - self.d3, 0) / safe + self.d3 * ht / safe * p2, p2)

    def token_bits(self, ids: np.ndarray) -> np.ndarray:
        """Bits for every token after the first two (which have no full history)."""
        ids = ids.astype(np.int64)
        return -np.log2(self.prob(ids[:-2], ids[1:-1], ids[2:]))

    def sample(self, prompt: list[int], max_new: int, rng: np.random.Generator, temperature: float = 0.8,
               top_k: int = 50, stop=None) -> list[int]:
        out = list(prompt)
        allc = np.arange(self.V)
        for _ in range(max_new):
            p = self.prob(out[-2], out[-1], allc)
            logp = np.log(p) / temperature
            keep = np.argpartition(-logp, top_k)[:top_k]
            w = np.exp(logp[keep] - logp[keep].max())
            out.append(int(keep[rng.choice(top_k, p=w / w.sum())]))
            if stop is not None and stop(out):
                break
        return out
