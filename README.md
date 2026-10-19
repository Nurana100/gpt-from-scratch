# gpt-from-scratch

A small GPT-style language model built from scratch in PyTorch, with the full pipeline around it: a byte-level BPE tokenizer, a decoder-only Transformer, a training loop with logging and checkpoints, and KV-cache inference with greedy, top-k and top-p sampling.

Trained on the Tiny Shakespeare corpus (about 1.1 MB of text).

## What's inside

| File | What it does |
|---|---|
| `tokenizer.py` | Byte-level BPE tokenizer (1024 tokens, 768 merges), written from scratch |
| `train_tokenizer.py` | Trains the tokenizer on the training split and saves `tokenizer.json` |
| `model.py` | Decoder-only Transformer: pre-LayerNorm blocks, causal self-attention, GELU MLP, tied embeddings (936,192 parameters), optional KV cache |
| `train.py` | Training pipeline: AdamW, warm-up + cosine learning rate, gradient clipping, validation, checkpoints, CSV logs |
| `bigram.py` | Count-based bigram baseline for comparison |
| `generate.py` | Text generation: greedy, temperature, top-k, top-p, with or without KV cache |
| `test_model.py`, `test_generate.py` | Sanity checks for the model and for generation |
| `configs/` | One JSON config per run |
| `logs/` | Per-run training logs |
| `runs.csv` | Summary of all runs |

## Results so far

| Model | Parameters | Validation loss (nats/token) |
|---|---|---|
| Bigram baseline | 1,048,576 | 4.926 |
| GPT (4 layers, 4 heads, d=128) | 936,192 | 3.733 |

The GPT's validation loss is 24.2% lower than the bigram baseline's.

KV cache (model M, 120 new tokens, greedy, on CPU): 247.2 tokens/s without cache, 427.6 tokens/s with cache, a 1.73x speed-up. Cached and uncached outputs are identical.

## Run it

```
python train_tokenizer.py
python train.py --config configs/M.json
python bigram.py
python test_generate.py
```
