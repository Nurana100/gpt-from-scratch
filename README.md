# gpt-from-scratch

A small GPT-style language model built from scratch in PyTorch, with the full pipeline around it: a byte-level BPE tokenizer, a decoder-only Transformer, a training loop with logging and checkpoints, KV-cache inference with greedy, top-k and top-p sampling, and a set of controlled experiments.

Trained on the Tiny Shakespeare corpus (about 1.1 MB of text).

## What's inside

| File | What it does |
|---|---|
| `tokenizer.py` | Byte-level BPE tokenizer (1024 tokens, 768 merges), written from scratch |
| `train_tokenizer.py` | Trains the tokenizer on the training split and saves `tokenizer.json` |
| `model.py` | Decoder-only Transformer: pre-LayerNorm blocks, causal self-attention, GELU MLP, tied embeddings, optional KV cache and ablation switches |
| `train.py` | Training pipeline: AdamW, warm-up + cosine learning rate, gradient clipping, validation, checkpoints, CSV logs |
| `bigram.py` | Count-based bigram baseline for comparison |
| `generate.py` | Text generation: greedy, temperature, top-k, top-p, with or without KV cache |
| `make_configs.py`, `make_figures.py`, `make_samples.py` | Helper scripts for run configs, figures and samples |
| `test_model.py`, `test_ablations.py`, `test_generate.py`, `verify_ckpt.py` | Sanity checks |
| `configs/` | One JSON config per run |
| `logs/` | Per-run training logs |
| `runs.csv` | Summary of all runs |
| `samples.txt` | Three generated samples from run L |

## Results

All runs: 3000 steps, batch size 32, block size 128, trained on a Colab T4 GPU. Validation loss is in nats per token.

| Run | Setting | Parameters | Best val loss |
|---|---|---|---|
| bigram | count-based baseline | 1,048,576 | 4.9261 |
| S | 2 layers, 2 heads, d=64 | 172,672 | 4.2521 |
| M | 4 layers, 4 heads, d=128 | 936,192 | 3.7218 |
| L | 6 layers, 6 heads, d=192 | 2,880,384 | 3.6699 |
| A1 | M without position embedding | 919,808 | 3.8800 |
| A2 | M with Post-LN | 936,192 | 3.7788 |
| A3 | M with max_lr 1e-2 | 936,192 | 3.7019 |
| A4 | M with dropout 0 | 936,192 | 3.7478 |
| A5 | M with 1 attention head | 936,192 | 3.7442 |

Model M's validation loss is 24.4% lower than the bigram baseline's.

![Validation loss curves](fig1_val_curves.png)
![Scaling](fig2_scaling.png)

KV cache (model M, 120 new tokens, greedy, on CPU): 249.4 tokens/s without cache, 424.6 tokens/s with cache, a 1.70x speed-up. Cached and uncached outputs are identical.

## Run it

First save the [Tiny Shakespeare text](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) as `data/input.txt`.

```
python train_tokenizer.py
python train.py --config configs/M.json
python bigram.py
python make_figures.py
python test_generate.py
```