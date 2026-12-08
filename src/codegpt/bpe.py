"""Byte-level byte-pair encoding, trained from scratch (Sennrich et al., 2016; Radford et al., 2019).

Text is first cut into chunks (identifiers, numbers, punctuation runs, whitespace runs), so merges
never cross a chunk boundary. Training keeps pair counts and an index from each pair to the chunks
that contain it, so each merge only touches the chunks it changes.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# A leading space is kept with the next word, as in GPT-2; runs of spaces before a word keep all but
# one space as their own chunk, which leaves indentation as separate, highly repeated tokens.
PATTERN = re.compile(r""" ?[A-Za-z_][A-Za-z_0-9]*| ?[0-9]+| ?[^\sA-Za-z_0-9]+|\s+(?!\S)|\s+""")


class BPE:
    def __init__(self, merges: list[tuple[int, int]], special: tuple[str, ...] = ("<|file|>",)):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.special = {s: len(self.vocab) + i for i, s in enumerate(special)}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special)

    @property
    def eot(self) -> int:
        return self.special["<|file|>"]

    # ---- training -------------------------------------------------------------------------
    @classmethod
    def train(cls, texts, vocab_size: int, verbose: bool = False) -> "BPE":
        n_merges = vocab_size - 256 - 1  # one id is reserved for the file separator
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(PATTERN.findall(t))
        words = [list(w.encode("utf-8")) for w in counts]
        freqs = list(counts.values())
        stats: dict[tuple[int, int], int] = defaultdict(int)
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for i, w in enumerate(words):
            for p in zip(w, w[1:]):
                stats[p] += freqs[i]
                where[p].add(i)
        merges: list[tuple[int, int]] = []
        for k in range(n_merges):
            if not stats:
                break
            pair = max(stats, key=stats.get)
            if stats[pair] < 2:
                break
            new = 256 + k
            merges.append(pair)
            for i in list(where[pair]):
                w, f = words[i], freqs[i]
                for p in zip(w, w[1:]):
                    stats[p] -= f
                nw, j = [], 0
                while j < len(w):
                    if j + 1 < len(w) and w[j] == pair[0] and w[j + 1] == pair[1]:
                        nw.append(new)
                        j += 2
                    else:
                        nw.append(w[j])
                        j += 1
                words[i] = nw
                for p in zip(nw, nw[1:]):
                    stats[p] += f
                    where[p].add(i)
            del stats[pair], where[pair]
            if k % 512 == 0:
                for p in [p for p, c in stats.items() if c <= 0]:
                    del stats[p]
                    where.pop(p, None)
                if verbose:
                    print(f"merge {k:5d}/{n_merges}  {len(stats):,} live pairs", flush=True)
        return cls(merges)

    # ---- encoding -------------------------------------------------------------------------
    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = self._cache.get(chunk)
        if ids is not None:
            return ids
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            best = min(range(len(ids) - 1), key=lambda j: self.ranks.get((ids[j], ids[j + 1]), 1 << 30))
            pair = (ids[best], ids[best + 1])
            if pair not in self.ranks:
                break
            new = 256 + self.ranks[pair]
            out, j = [], 0
            while j < len(ids):
                if j + 1 < len(ids) and ids[j] == pair[0] and ids[j + 1] == pair[1]:
                    out.append(new)
                    j += 2
                else:
                    out.append(ids[j])
                    j += 1
            ids = out
        self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in PATTERN.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def decode_bytes(self, ids) -> bytes:
        inv = {v: k.encode() for k, v in self.special.items()}
        return b"".join(self.vocab[i] if i < len(self.vocab) else inv[i] for i in ids)

    def decode(self, ids) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def token_bytes(self, i: int) -> int:
        """Number of source bytes a token stands for (0 for the file separator)."""
        return len(self.vocab[i]) if i < len(self.vocab) else 0

    # ---- persistence ----------------------------------------------------------------------
    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"merges": self.merges, "special": list(self.special)}))

    @classmethod
    def load(cls, path: Path) -> "BPE":
        d = json.loads(path.read_text())
        return cls([tuple(m) for m in d["merges"]], tuple(d["special"]))
