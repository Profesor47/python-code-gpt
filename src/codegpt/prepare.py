"""Train the tokenizer on the training files and write the token streams.

    python -m codegpt.prepare --out data --vocab 4096
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .bpe import BPE
from .data import describe, load_corpus


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--vocab", type=int, default=4096)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    splits = load_corpus()
    info = describe(splits)
    print(json.dumps(info, indent=1))

    t0 = time.time()
    tok = BPE.train((f.text for f in splits["train"]), a.vocab, verbose=True)
    tok.save(out / "tokenizer.json")
    print(f"tokenizer: {tok.vocab_size} ids in {time.time() - t0:.0f} s")

    for name, files in splits.items():
        ids: list[int] = []
        index = []
        for f in files:
            start = len(ids)
            ids.extend(tok.encode(f.text))
            index.append({"file": f.rel, "start": start, "end": len(ids), "bytes": len(f.text.encode())})
            ids.append(tok.eot)
        arr = np.array(ids, dtype=np.uint16)
        np.save(out / f"{name}.npy", arr)
        (out / f"{name}_index.json").write_text(json.dumps(index))
        nbytes = sum(r["bytes"] for r in index)
        info[name].update(tokens=int(arr.size), bytes_per_token=round(nbytes / arr.size, 3))
        print(f"{name}: {len(files)} files, {nbytes:,} bytes, {arr.size:,} tokens, "
              f"{nbytes / arr.size:.2f} bytes/token")
    info["vocab_size"] = tok.vocab_size
    (out / "corpus.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
