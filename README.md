<h1 align="center">Python Code GPT</h1>

<p align="center">
  <b>A GPT and its byte-pair tokenizer written from scratch and trained on a laptop CPU on the Python standard library, then measured on files it never saw: bits per byte, where the bits go, and whether its functions compile</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="parameters" src="https://img.shields.io/badge/parameters-3.5M-555555">
  <img alt="tests" src="https://github.com/Profesor47/python-code-gpt/actions/workflows/tests.yml/badge.svg">
</p>

---

Large language models for code are built from a small number of parts: a tokenizer, a decoder-only transformer and a next-token objective. This repository writes each part out by hand and asks what a model small enough to train on a CPU in about 90 minutes can learn about Python. Each step is measured against held-out code: a byte-level BPE tokenizer, a GPT with pre-norm blocks and a key/value cache, and an interpolated Kneser–Ney trigram and three file compressors as baselines.

<p align="center"><img src="assets/surprise.png" width="90%" alt="A held-out function coloured by how surprising each character was to the model"></p>

The figure shows the larger model reading a function from a file it never saw. Indentation, keywords and the familiar `loop.create_task(...)` cost almost nothing. The cost concentrates on information that cannot be inferred from context: the wording of the docstring and the comment, and the first use of the argument name `coro`.

## Results

All numbers are on 23 held-out standard-library files (470 KB) that were assigned to the test split by a hash of their path before training started.

| Model | Parameters | Test bits per byte | Function bodies that compile |
|---|---|---|---|
| **GPT, 6 layers × 192 wide** | 3.5 M | **1.230** | **42.2 %** |
| GPT, 4 layers × 128 wide | 1.3 M | 1.351 | 30.4 % |
| Kneser–Ney trigram on the same tokens | 0.84 M distinct trigrams | 1.549 | 5.2 % |
| xz (LZMA, `-9e`) on the test files themselves | - | 1.678 | - |
| bzip2 `-9` | - | 1.688 | - |
| gzip `-9` | - | 1.965 | - |

- **Bits per byte** is the average number of bits the model needs to encode each byte of source code (lower is better; 8 means no knowledge at all). It does not depend on the tokenizer, so it compares models with different vocabularies, n-grams and compressors on one scale. The compressors are given the whole test set and adapt to it as they go, while the models only see 256 tokens (about 900 bytes) of context but learned from 9.4 MB of training code. They are a reference point, not a like-for-like contest.
- **Function bodies that compile.** For each of the 135 held-out functions whose signature and docstring fit in 96 tokens, the model was given the signature and docstring and sampled a body (temperature 0.8, top-k 50). The body counts if the whole function compiles and contains at least one statement besides the docstring. Compiling is a test of syntax, not of meaning. The [samples](results/samples.md), the first four tasks in file order with no selection, show bodies that are well-formed Python and plausible standard-library style, but do not do what the docstring says.

<p align="center"><img src="assets/learning_curves.png" width="70%" alt="Validation bits per byte during training for both models"></p>

The larger model passes the trigram after about 4 million training tokens and is still improving at the end of training. More steps or a wider model would lower the loss further. The limit here was the time budget, not overfitting.

### Where the bits go

<p align="center"><img src="assets/bits_by_category.png" width="85%" alt="Bits per byte for each kind of Python token, by model"></p>

Every byte of the test files was labelled with the Python token it belongs to (using the standard `tokenize` module), and each model token's cost was spread over its bytes.

| Token type | Share of bytes | GPT 6×192 | GPT 4×128 | Trigram | GPT 6×192 share of all bits |
|---|---|---|---|---|---|
| whitespace and indentation | 23.5 % | 0.42 | 0.47 | 0.72 | 7.9 % |
| keywords | 4.5 % | 0.66 | 0.73 | 0.90 | 2.4 % |
| identifiers | 23.6 % | 1.57 | 1.75 | 1.94 | 30.0 % |
| operators and brackets | 4.6 % | 1.54 | 1.76 | 2.66 | 5.7 % |
| numbers | 1.1 % | 0.95 | 1.10 | 1.64 | 0.9 % |
| strings and docstrings | 23.1 % | 1.75 | 1.87 | 1.99 | 32.8 % |
| comments | 19.7 % | 1.26 | 1.37 | 1.44 | 20.2 % |

The transformer's largest gain over the trigram is on operators and brackets (1.54 against 2.66 bits per byte). Closing a bracket opened 40 tokens earlier needs more than two tokens of history. Strings, docstrings and comments, which are mostly English, make up 43 % of the bytes but 53 % of the bits. They are where a model of this size gains least.

### A tokenizer detail that decides everything

The first completion run scored **0 %** for every model, including the trigram. The prompt ended with the newline after the docstring. In training, a newline followed by indentation is always merged into a single token (`"\n   "`), so a lone newline token only ever appeared before an *unindented* line. Given a prompt ending in that token, all three models concluded that the function was over and wrote nothing. Ending the prompt before that newline and letting the model write the newline-plus-indent token itself ("token healing") gave the results in the table. Both runs are recorded in [`results/test_metrics.json`](results/test_metrics.json). This is the same prompt-boundary problem that affects large production models, reproduced at a small scale.

## Method

| Part | Details |
|---|---|
| Corpus | the pure-Python standard library of CPython 3.13.7, without its test suites, `idlelib`, `turtledemo` and `site-packages`: 551 files, 10.4 MB. Split by file into train (492 files, 9.35 MB), validation (36 files, 0.54 MB) and test (23 files, 0.47 MB) |
| Tokenizer | byte-level BPE trained on the training files only; text is first cut into identifiers, numbers, punctuation runs and whitespace runs, so merges never cross those boundaries; 4,095 learned ids plus a file separator; 3.52 bytes per token |
| Model | decoder-only transformer, pre-LayerNorm, learned positions, GELU MLP (4× width), weight-tied output layer, residual projections initialised with std 0.02/√(2L); 256-token context |
| Training | AdamW (β = 0.9, 0.95; weight decay 0.1 on matrices only), peak learning rate 1e-3 with 200 warm-up steps and cosine decay to 1e-4, batch 16 × 256 tokens, 3,000 steps (12.3 M tokens, about 4.6 passes over the training set), dropout 0.1, gradient clipping 1.0; the checkpoint with the lowest validation loss is kept (the last one, for both models) |
| Compute | a laptop CPU shared with other jobs: 95 minutes for the larger model and 71 for the smaller |
| Test scoring | overlapping windows with stride 128, so every scored token has at least 128 tokens of context |
| Baseline | interpolated Kneser–Ney trigram with discounts estimated from count-of-counts; unigram level smoothed with add-one |

## Using the model

The trained checkpoints are in `runs/`.

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m codegpt.prepare --out data      # tokenizer and token streams, about a minute
PYTHONPATH=src python -m codegpt.sample --prompt 'def read_config(path):
    """Read a config file and return a dict."""'
```

Training and evaluation from scratch:

```bash
cd src
python -m codegpt.prepare --out ../data --vocab 4096
python -m codegpt.train --data ../data --out ../runs/gpt_6x192 --n-layer 6 --n-head 6 --n-embd 192 --batch 16 --steps 3000
python -m codegpt.train --data ../data --out ../runs/gpt_4x128 --n-layer 4 --n-head 4 --n-embd 128 --batch 16 --steps 3000
python -m codegpt.evaluate --data ../data --runs ../runs/gpt_6x192 ../runs/gpt_4x128 --out ../results --figures ../assets
cd .. && PYTHONPATH=src pytest -q tests
```

The corpus is read from the standard library of the Python that runs the scripts, so another Python version gives a slightly different corpus and split. The standard library is distributed under the PSF License; the token streams are not committed, and the short excerpts in `results/samples.md` and the figure above are quoted from it.

## Layout

```text
src/codegpt/
  data.py      standard-library corpus and the file-level split
  bpe.py       byte-level BPE: training, encoding, decoding
  prepare.py   tokenizer training and token streams
  model.py     the transformer, with a key/value cache for generation
  train.py     training loop, schedule, validation and checkpoints
  ngram.py     Kneser-Ney trigram
  evaluate.py  bits per byte, token-type breakdown, function completion
  sample.py    continue a prompt from the command line
  plots.py     figures
tests/         tokenizer round trip, causality, cache equivalence, scoring windows,
               n-gram normalisation, token labelling, completion checks
results/       test_metrics.json and samples.md
```

## Limitations

The model is tiny by modern standards, and 9.4 MB of code is a small corpus, so the completions are syntax without semantics. Compiling says nothing about whether a function works, and running the generated code against tests would be the next measure. The standard library has a uniform style, and code from other projects would be harder to predict. Each model was trained once, with one seed.

## References

- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D. and Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI technical report.
- Sennrich, R., Haddow, B. and Birch, A. (2016). Neural machine translation of rare words with subword units. *ACL*.
- Vaswani, A. et al. (2017). Attention is all you need. *NeurIPS*.
- Xiong, R. et al. (2020). On layer normalization in the transformer architecture. *ICML*.
- Press, O. and Wolf, L. (2017). Using the output embedding to improve language models. *EACL*.
- Chen, S. F. and Goodman, J. (1999). An empirical study of smoothing techniques for language modeling. *Computer Speech and Language*.
- Chen, M. et al. (2021). Evaluating large language models trained on code. arXiv:2107.03374.
