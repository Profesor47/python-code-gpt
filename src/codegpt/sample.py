"""Continue a piece of Python with a trained checkpoint.

    python -m codegpt.sample --run runs/gpt_6x192 --prompt "def read_lines(path):"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .bpe import BPE
from .evaluate import load_model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/gpt_6x192")
    p.add_argument("--data", default="data")
    p.add_argument("--prompt", required=True)
    p.add_argument("--tokens", type=int, default=150)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    tok = BPE.load(Path(a.data) / "tokenizer.json")
    model, _ = load_model(Path(a.run))
    prompt = a.prompt.rstrip("\n")  # leave the newline-plus-indent token to the model
    out = model.generate(tok.encode(prompt), a.tokens, a.temperature, a.top_k,
                         stop=lambda ids: ids[-1] == tok.eot, generator=torch.Generator().manual_seed(a.seed))
    print(tok.decode([i for i in out if i != tok.eot]))


if __name__ == "__main__":
    main()
