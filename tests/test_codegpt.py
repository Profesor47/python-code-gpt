import numpy as np
import pytest
import torch

from codegpt.bpe import BPE
from codegpt.data import split_of
from codegpt.evaluate import body_end, byte_categories, compiles, gpt_token_bits
from codegpt.model import GPT, GPTConfig
from codegpt.ngram import KNTrigram
from codegpt.train import lr_at

SAMPLE = '''def area(r):
    """Area of a circle."""
    # pi times r squared
    return 3.14159 * r ** 2


class Point:
    def __init__(self, x, y):
        self.x, self.y = x, y
'''


@pytest.fixture(scope="module")
def tok():
    return BPE.train([SAMPLE * 3, "x = 'caf\u00e9'\n"], vocab_size=300)


def test_bpe_round_trip_and_compression(tok):
    for text in (SAMPLE, "x = 'caf\u00e9 \u2603'\n\tif y:\n"):
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        assert sum(tok.token_bytes(i) for i in ids) == len(text.encode())
    assert len(tok.encode(SAMPLE)) < len(SAMPLE.encode())
    assert tok.token_bytes(tok.eot) == 0


def test_bpe_save_load(tok, tmp_path):
    tok.save(tmp_path / "t.json")
    again = BPE.load(tmp_path / "t.json")
    assert again.encode(SAMPLE) == tok.encode(SAMPLE)


def test_split_is_stable():
    assert split_of("json/decoder.py") == split_of("json/decoder.py")
    shares = np.bincount([["train", "val", "test"].index(split_of(f"f{i}.py")) for i in range(4000)]) / 4000
    assert 0.85 < shares[0] < 0.95 and 0.03 < shares[1] < 0.07 and 0.03 < shares[2] < 0.07


def _model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=64, block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0)).eval()


def test_model_is_causal():
    m = _model()
    x = torch.randint(0, 64, (1, 20))
    y = x.clone()
    y[0, 15:] = (y[0, 15:] + 1) % 64
    a, _ = m(x)
    b, _ = m(y)
    assert torch.allclose(a[0, :15], b[0, :15], atol=1e-5)
    assert not torch.allclose(a[0, 15:], b[0, 15:])


def test_kv_cache_matches_full_forward():
    m = _model()
    x = torch.randint(0, 64, (1, 24))
    full, _ = m(x)
    caches = [{} for _ in m.blocks]
    step, _ = m(x[:, :10], caches=caches)
    outs = [step]
    for t in range(10, 24):
        o, _ = m(x[:, t:t + 1], caches=caches, pos0=t)
        outs.append(o)
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-4)


def test_generate_respects_context_and_stop():
    m = _model()
    out = m.generate([1, 2, 3], 100, generator=torch.Generator().manual_seed(0))
    assert len(out) == 32 and out[:3] == [1, 2, 3]
    out = m.generate([1, 2, 3], 100, stop=lambda ids: len(ids) >= 6)
    assert len(out) == 6


def test_sliding_window_scores_every_token_once():
    m = _model()
    ids = np.random.default_rng(0).integers(0, 64, 100)
    bits = gpt_token_bits(m, ids, stride=16, batch=4)
    assert np.isnan(bits[0]) and np.all(np.isfinite(bits[1:]))
    with torch.no_grad():  # the first window sees no earlier context, so it must match one forward pass
        logits, _ = m(torch.from_numpy(ids[:32].astype(np.int64))[None])
        ref = -torch.log_softmax(logits, -1)[0, :-1].gather(-1, torch.from_numpy(ids[1:32].astype(np.int64))[:, None])
    assert np.allclose(bits[1:32], ref[:, 0].numpy() / np.log(2), atol=1e-4)


def test_kneser_ney_is_normalised():
    ids = np.random.default_rng(0).integers(0, 30, 5000)
    kn = KNTrigram(30).fit(ids)
    for a, b in ((1, 2), (5, 5), (29, 0)):
        assert np.isclose(kn.prob(a, b, np.arange(30)).sum(), 1.0)
    assert np.all(kn.token_bits(ids[:200]) > 0)


def test_byte_categories():
    cats = byte_categories(SAMPLE)
    names = ["whitespace", "keyword", "identifier", "operator", "number", "string", "comment"]
    data = SAMPLE.encode()
    assert names[cats[data.index(b"def")]] == "keyword"
    assert names[cats[data.index(b"area")]] == "identifier"
    assert names[cats[data.index(b"3.14159")]] == "number"
    assert names[cats[data.index(b'"""')]] == "string"
    assert names[cats[data.index(b"# pi")]] == "comment"
    assert names[cats[data.index(b"**")]] == "operator"


def test_completion_checks():
    prompt = 'def f(x):\n    """Double."""\n'
    assert compiles(prompt + "    return 2 * x\n")
    assert not compiles(prompt)                      # a docstring alone does not count
    assert not compiles(prompt + "    return (2 * x\n")
    assert body_end("    y = 1\n    return y\n\ndef g():\n", 0) == len("    y = 1\n    return y\n\n")
    assert body_end("    y = 1\n    return", 0) is None


def test_lr_schedule():
    assert lr_at(0, 1.0, 10, 100) == pytest.approx(0.1)
    assert lr_at(10, 1.0, 10, 100) == pytest.approx(1.0)
    assert lr_at(100, 1.0, 10, 100) == pytest.approx(0.1)
