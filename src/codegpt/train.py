"""Train a GPT on the token streams written by codegpt.prepare.

    python -m codegpt.train --data data --out runs/gpt_6x192 --n-layer 6 --n-embd 192 --steps 4000

AdamW with weight decay on matrices only, linear warm-up then cosine decay to a tenth of the peak
rate, gradient clipping at 1.0. Validation loss is measured on a fixed set of windows; the
checkpoint with the lowest validation loss is kept, so the test set is touched only once, at the end.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .model import GPT, GPTConfig


def batches(data: np.ndarray, block: int, batch: int, rng: np.random.Generator):
    while True:
        ix = rng.integers(0, len(data) - block - 1, batch)
        x = np.stack([data[i:i + block] for i in ix]).astype(np.int64)
        y = np.stack([data[i + 1:i + 1 + block] for i in ix]).astype(np.int64)
        yield torch.from_numpy(x), torch.from_numpy(y)


def fixed_windows(data: np.ndarray, block: int, n: int, seed: int = 123):
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(data) - block - 1, n)
    x = np.stack([data[i:i + block] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + block] for i in ix]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def mean_loss(model: GPT, x: torch.Tensor, y: torch.Tensor, bs: int = 32) -> float:
    model.eval()
    tot = 0.0
    for i in range(0, len(x), bs):
        _, loss = model(x[i:i + bs], y[i:i + bs])
        tot += loss.item() * len(x[i:i + bs])
    model.train()
    return tot / len(x)


def lr_at(step: int, peak: float, warmup: int, total: int, floor: float = 0.1) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", required=True)
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-embd", type=int, default=192)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-windows", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    data = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = json.loads((data / "corpus.json").read_text())
    train = np.load(data / "train.npy")
    val = np.load(data / "val.npy")
    bpt_val = corpus["val"]["bytes_per_token"]

    torch.manual_seed(a.seed)
    cfg = GPTConfig(vocab_size=corpus["vocab_size"], block_size=a.block, n_layer=a.n_layer,
                    n_head=a.n_head, n_embd=a.n_embd, dropout=a.dropout)
    model = GPT(cfg)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))
    print(f"{model.n_params():,} non-embedding parameters, {model.n_params(False):,} in total", flush=True)

    gen = batches(train, a.block, a.batch, np.random.default_rng(a.seed))
    vx, vy = fixed_windows(val, a.block, a.eval_windows)
    hist, best, t0 = [], float("inf"), time.time()
    tokens_seen, ema = 0, None
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            vl = mean_loss(model, vx, vy)
            rec = {"step": step, "tokens": tokens_seen, "val_loss": vl,
                   "val_bpb": vl / math.log(2) / bpt_val, "seconds": time.time() - t0}
            if ema is not None:
                rec["train_loss"] = ema  # exponential moving average of the training loss
            hist.append(rec)
            if vl < best:
                best = vl
                torch.save({"config": model.to_dict(), "state": model.state_dict(), "step": step},
                           out / "best.pt")
            print(f"step {step:5d}  val {vl:.4f}  ({rec['val_bpb']:.3f} bits/byte)  "
                  f"{rec['seconds'] / 60:.1f} min", flush=True)
            (out / "history.json").write_text(json.dumps({"args": vars(a), "config": model.to_dict(),
                                                          "params": model.n_params(),
                                                          "params_total": model.n_params(False),
                                                          "history": hist}, indent=1))
        if step == a.steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.lr, a.warmup, a.steps)
        x, y = next(gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_seen += x.numel()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()


if __name__ == "__main__":
    main()
