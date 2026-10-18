\# gpt-from-scratch



A small GPT-style language model built from scratch in PyTorch, with the full pipeline around it: a byte-level BPE tokenizer, a decoder-only Transformer, a training loop with logging and checkpoints, and (in progress) KV-cache inference.



Trained on the Tiny Shakespeare corpus (about 1.1 MB of text).



\## What's inside



| File | What it does |

|---|---|

| `tokenizer.py` | Byte-level BPE tokenizer (1024 tokens, 768 merges), written from scratch |

| `train\_tokenizer.py` | Trains the tokenizer on the training split and saves `tokenizer.json` |

| `model.py` | Decoder-only Transformer: pre-LayerNorm blocks, causal self-attention, GELU MLP, tied embeddings (936,192 parameters) |

| `train.py` | Training pipeline: AdamW, warm-up + cosine learning rate, gradient clipping, validation, checkpoints, CSV logs |

| `bigram.py` | Count-based bigram baseline for comparison |

| `configs/` | One JSON config per run |

| `logs/` | Per-run training logs |

| `runs.csv` | Summary of all runs |



\## Results so far



| Model | Parameters | Validation loss (nats/token) |

|---|---|---|

| Bigram baseline | 1,048,576 | 4.926 |

| GPT (4 layers, 4 heads, d=128) | 936,192 | 3.733 |



The GPT's validation loss is 24.2% lower than the bigram baseline's.



\## Run it



```bash

python train\_tokenizer.py

python train.py --config configs/M.json

python bigram.py

```



