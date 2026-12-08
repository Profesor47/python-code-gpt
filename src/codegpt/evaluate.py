"""Evaluate the trained models and the baselines on the held-out test files.

    python -m codegpt.evaluate --data data --runs runs/gpt_6x192 runs/gpt_4x128 --out results --figures assets

1. Bits per byte of test source, overall and by Python token type, for each GPT, a Kneser-Ney
   trigram on the same tokens, and three general-purpose compressors.
2. Function completion: the model is given the signature and docstring of a test-file function and
   writes the body; the result counts if the whole function compiles.
"""

from __future__ import annotations

import argparse
import ast
import bz2
import io
import json
import keyword
import lzma
import math
import textwrap
import time
import tokenize
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import plots
from .bpe import BPE
from .data import load_corpus
from .model import GPT, GPTConfig
from .ngram import KNTrigram

CATEGORIES = ["whitespace", "keyword", "identifier", "operator", "number", "string", "comment"]
_STRING_TYPES = {tokenize.STRING} | {getattr(tokenize, n) for n in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END")
                                     if hasattr(tokenize, n)}


# ---- scoring -------------------------------------------------------------------------------
def load_model(run: Path) -> tuple[GPT, dict]:
    ck = torch.load(run / "best.pt", map_location="cpu")
    m = GPT(GPTConfig(**ck["config"]))
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


@torch.no_grad()
def gpt_token_bits(model: GPT, ids: np.ndarray, stride: int = 128, batch: int = 16) -> np.ndarray:
    """bits[p] = -log2 P(ids[p] | earlier tokens). Overlapping windows give every token at least
    block_size - stride tokens of context, except near the start of the stream."""
    B, n = model.config.block_size, len(ids)
    t = torch.from_numpy(ids.astype(np.int64))
    wins, s = [], 0
    while True:
        e = min(s + B, n - 1)
        wins.append((s, e, s + 1 if s == 0 else s + 1 + B - stride))
        if e >= n - 1:
            break
        s += stride
    bits = np.full(n, np.nan)

    def run(group):
        x = torch.stack([t[s:e] for s, e, _ in group])
        y = torch.stack([t[s + 1:e + 1] for s, e, _ in group])
        logits, _ = model(x)
        nll = -F.log_softmax(logits, -1).gather(-1, y[..., None])[..., 0] / math.log(2)
        for j, (s, e, first) in enumerate(group):
            bits[first:e + 1] = nll[j, first - s - 1:].numpy()

    full = [w for w in wins if w[1] - w[0] == B]
    for i in range(0, len(full), batch):
        run(full[i:i + batch])
    for w in wins:
        if w[1] - w[0] != B:
            run([w])
    return bits


def byte_categories(text: str) -> np.ndarray | None:
    """Python token type of every UTF-8 byte of a file (bytes outside tokens count as whitespace)."""
    cat = np.zeros(len(text.encode()), dtype=np.int8)
    char_off = np.concatenate([[0], np.cumsum([len(ch.encode()) for ch in text])])
    line_start = [0] + [i + 1 for i, ch in enumerate(text) if ch == "\n"]
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError):
        return None
    for tk in toks:
        if tk.type == tokenize.NAME:
            c = 1 if keyword.iskeyword(tk.string) else 2
        elif tk.type == tokenize.OP:
            c = 3
        elif tk.type == tokenize.NUMBER:
            c = 4
        elif tk.type in _STRING_TYPES:
            c = 5
        elif tk.type == tokenize.COMMENT:
            c = 6
        else:
            continue
        (r0, c0), (r1, c1) = tk.start, tk.end
        cat[char_off[line_start[r0 - 1] + c0]:char_off[line_start[r1 - 1] + c1]] = c
    return cat


def per_byte(bits: np.ndarray, ids: np.ndarray, index: list[dict], tok: BPE) -> list[np.ndarray]:
    """Spread each token's bits evenly over the bytes it covers, file by file."""
    out = []
    for r in index:
        tids = ids[r["start"]:r["end"]]
        lens = np.array([tok.token_bytes(int(i)) for i in tids])
        assert lens.sum() == r["bytes"], f"tokenizer round trip failed for {r['file']}"
        b = bits[r["start"]:r["end"]]
        out.append(np.repeat(b / np.maximum(lens, 1), lens))
    return out


def summarise(byte_bits: list[np.ndarray], cats: list[np.ndarray | None]) -> dict:
    allb = np.concatenate(byte_bits)
    res = {"bits_per_byte": float(np.nanmean(allb))}
    keep = [(b, c) for b, c in zip(byte_bits, cats) if c is not None]
    bb = np.concatenate([b for b, _ in keep])
    cc = np.concatenate([c for _, c in keep])
    ok = ~np.isnan(bb)
    res["by_category"] = {name: {"bits_per_byte": float(bb[ok & (cc == k)].mean()),
                                 "share_of_bytes": float((cc[ok] == k).mean()),
                                 "share_of_bits": float(bb[ok & (cc == k)].sum() / bb[ok].sum())}
                          for k, name in enumerate(CATEGORIES)}
    return res


def compressor_bpb(texts: list[str]) -> dict:
    raw = b"".join(t.encode() for t in texts)
    return {"gzip (zlib -9)": 8 * len(zlib.compress(raw, 9)) / len(raw),
            "bzip2 -9": 8 * len(bz2.compress(raw, 9)) / len(raw),
            "xz (lzma -9e)": 8 * len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)) / len(raw)}


# ---- function completion -------------------------------------------------------------------
def compiles(src: str) -> bool:
    """The function compiles and has at least one statement after its docstring
    (a docstring alone is valid Python, so an empty body must not count)."""
    src = textwrap.dedent(src)
    try:
        compile(src, "<generated>", "exec")
        fn = ast.parse(src).body[0]
    except (SyntaxError, ValueError, IndexError):
        return False
    return isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and len(fn.body) >= 2


def function_tasks(files, tok: BPE, block: int, max_prompt: int = 96) -> list[dict]:
    tasks = []
    for f in files:
        try:
            tree = ast.parse(f.text)
        except SyntaxError:
            continue
        lines = f.text.split("\n")
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if ast.get_docstring(node) is None or len(node.body) < 2:
                continue
            doc_end = node.body[0].end_lineno
            prompt = "\n".join(lines[node.lineno - 1:doc_end]) + "\n"
            body = "\n".join(lines[doc_end:node.end_lineno]) + "\n"
            n_p, n_b = len(tok.encode(prompt)), len(tok.encode(body))
            # the real function must fit in the context and pass the same check as generated code
            if n_p > max_prompt or n_p + n_b > block or not compiles(prompt + body):
                continue
            tasks.append({"file": f.rel, "name": node.name, "indent": node.col_offset,
                          "prompt": prompt, "body": body})
    return tasks


def body_end(text: str, indent: int) -> int | None:
    """Character offset where the generated function ends: the first complete, non-blank line
    indented no deeper than the def line."""
    pos = 0
    for line in text.split("\n")[:-1]:
        if line.strip():
            if len(line) - len(line.lstrip(" \t")) <= indent:
                return pos
        pos += len(line) + 1
    return None


def complete(sample_fn, task: dict, tok: BPE, max_new: int, heal: bool = True) -> dict:
    """With heal=True the prompt's final newline is left for the model to write. In training a newline
    before an indented line is always merged with the indentation into one token, so a prompt that
    ends in a bare newline token tells the model the function is over (token healing)."""
    prompt = task["prompt"][:-1] if heal else task["prompt"]
    p_ids = tok.encode(prompt)

    def stop(out):
        return out[-1] == tok.eot or body_end(tok.decode(out[len(p_ids):]), task["indent"]) is not None

    out = sample_fn(p_ids, max_new, stop)
    gen = out[len(p_ids):]
    if tok.eot in gen:
        text, finished = tok.decode(gen[:gen.index(tok.eot)]), True
    else:
        text = tok.decode(gen)
        cut = body_end(text, task["indent"])
        finished = cut is not None
        text = text[:cut] if finished else text
    return {"finished": finished, "compiles": finished and compiles(prompt + text),
            "completion": (prompt + text)[len(task["prompt"]):] if heal else text, "tokens": len(gen)}


# ---- main ----------------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--figures", default="assets")
    p.add_argument("--n-tasks", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--completion-only", action="store_true",
                   help="reuse the bits-per-byte results in --out and redo only function completion")
    a = p.parse_args()
    data, out, figs = Path(a.data), Path(a.out), Path(a.figures)
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)

    tok = BPE.load(data / "tokenizer.json")
    corpus = json.loads((data / "corpus.json").read_text())
    test_files = load_corpus()["test"]
    test_ids = np.load(data / "test.npy")
    index = json.loads((data / "test_index.json").read_text())
    assert [f.rel for f in test_files] == [r["file"] for r in index], "corpus changed since prepare"
    cats = [byte_categories(f.text) for f in test_files]

    if a.completion_only:
        results = json.loads((out / "test_metrics.json").read_text())
        kn = KNTrigram(tok.vocab_size).fit(np.load(data / "train.npy"))
        models, labels = {}, []
        for run in map(Path, a.runs):
            m, _ = load_model(run)
            labels.append(f"GPT {m.config.n_layer}x{m.config.n_embd}")
            models[labels[-1]] = m
    else:
        results: dict = {"corpus": corpus, "models": {}, "compressors": compressor_bpb([f.text for f in test_files])}
        byte_bits: dict[str, list[np.ndarray]] = {}

        t0 = time.time()
        kn = KNTrigram(tok.vocab_size).fit(np.load(data / "train.npy"))
        kn_bits = np.concatenate([[np.nan, np.nan], kn.token_bits(test_ids)])
        val_ids = np.load(data / "val.npy")
        kn_val = float(np.mean(kn.token_bits(val_ids))) / corpus["val"]["bytes_per_token"]
        byte_bits["Kneser-Ney trigram"] = per_byte(kn_bits, test_ids, index, tok)
        results["models"]["Kneser-Ney trigram"] = {**summarise(byte_bits["Kneser-Ney trigram"], cats),
                                                   "val_bits_per_byte": kn_val, "fit_seconds": time.time() - t0}
        print(f"KN trigram: {results['models']['Kneser-Ney trigram']['bits_per_byte']:.3f} bits/byte", flush=True)

        models, labels = {}, []
        for run in map(Path, a.runs):
            m, ck = load_model(run)
            hist = json.loads((run / "history.json").read_text())
            label = f"GPT {m.config.n_layer}x{m.config.n_embd}"
            labels.append(label)
            models[label] = m
            bits = gpt_token_bits(m, test_ids)
            byte_bits[label] = per_byte(bits, test_ids, index, tok)
            h = hist["history"]
            results["models"][label] = {**summarise(byte_bits[label], cats),
                                        "params_non_embedding": hist["params"], "params_total": hist["params_total"],
                                        "best_step": ck["step"], "steps": h[-1]["step"], "tokens_seen": h[-1]["tokens"],
                                        "train_minutes": h[-1]["seconds"] / 60,
                                        "best_val_bits_per_byte": min(r["val_bpb"] for r in h)}
            print(f"{label}: {results['models'][label]['bits_per_byte']:.3f} bits/byte", flush=True)

    # function completion
    tasks = function_tasks(test_files, tok, max(m.config.block_size for m in models.values()))
    tasks = tasks[:a.n_tasks]
    gen = torch.Generator().manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    samplers = {lab: (lambda m: lambda ids, n, stop: m.generate(ids, n, a.temperature, a.top_k, stop, gen))(m)
                for lab, m in models.items()}
    samplers["Kneser-Ney trigram"] = lambda ids, n, stop: kn.sample(ids, n, rng, a.temperature, a.top_k, stop)
    completion = {}
    examples = []
    for heal in (False, True):
        key = "healed prompt" if heal else "prompt ending in a newline token"
        completion[key] = {}
        for lab, fn in samplers.items():
            t0 = time.time()
            rows = [complete(fn, t, tok, 256, heal) for t in tasks]
            completion[key][lab] = {"tasks": len(rows), "finished": float(np.mean([r["finished"] for r in rows])),
                                    "compiles": float(np.mean([r["compiles"] for r in rows])),
                                    "mean_new_tokens": float(np.mean([r["tokens"] for r in rows])),
                                    "seconds": time.time() - t0}
            print(f"{key} | {lab}: {completion[key][lab]['compiles']:.1%} of {len(rows)} functions compile",
                  flush=True)
            if heal:
                for i, r in enumerate(rows[:4]):
                    examples.append({"model": lab, "task": i, **r})
    results["completion"] = {"settings": {"temperature": a.temperature, "top_k": a.top_k, "max_new_tokens": 256,
                                          "tasks_available": len(function_tasks(test_files, tok, 256)),
                                          "max_prompt_tokens": 96},
                             "results": completion}
    (out / "test_metrics.json").write_text(json.dumps(results, indent=1))

    # first four tasks, in file order, with every model's completion (not selected by quality)
    md = ["# Function completions on held-out files", "",
          "The first four tasks in file order, with one sample per model "
          f"(temperature {a.temperature}, top-k {a.top_k}). Nothing was selected by quality.", ""]
    for i, t in enumerate(tasks[:4]):
        md += [f"## {i + 1}. `{t['name']}` from `{t['file']}`", "", "Prompt:", "", "```python",
               t["prompt"].rstrip("\n"), "```", ""]
        for ex in examples:
            if ex["task"] == i:
                flag = "compiles" if ex["compiles"] else ("does not compile" if ex["finished"] else "did not finish")
                md += [f"**{ex['model']}** ({flag}):", "", "```python", ex["completion"].strip("\n") or "# (empty)",
                       "```", ""]
        md += ["Original body:", "", "```python", t["body"].rstrip("\n"), "```", ""]
    (out / "samples.md").write_text("\n".join(md), encoding="utf-8")

    if a.completion_only:
        return
    # figures
    plots.learning_curves([Path(r) for r in a.runs], kn_val, figs / "learning_curves.png")
    plots.by_category(results, labels + ["Kneser-Ney trigram"], figs / "bits_by_category.png")
    big = labels[np.argmax([results["models"][l]["params_total"] for l in labels])]
    plots.surprise(test_files, index, byte_bits[big], big, figs / "surprise.png")


if __name__ == "__main__":
    main()
