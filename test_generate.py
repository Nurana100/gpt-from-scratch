import time

import torch

from generate import _filter_logits, generate
from model import GPT, GPTConfig
from tokenizer import BPETokenizer

# 1. filter logic on known probabilities
lg = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()
kept = lambda l: (l > float("-inf")).nonzero().flatten().tolist()
print("top_k=2      ->", kept(_filter_logits(lg, 2, None)), "expect [0, 1]")
print("top_p=0.7    ->", kept(_filter_logits(lg, None, 0.7)), "expect [0, 1]")
print("top_p=0.4    ->", kept(_filter_logits(lg, None, 0.4)), "expect [0]")
print("k=3, p=0.7   ->", kept(_filter_logits(lg, 3, 0.7)), "expect [0, 1]")

# 2. load run M
ck = torch.load("checkpoints/M.pt", map_location="cpu")
model = GPT(GPTConfig(**ck["config"]))
model.load_state_dict(ck["model"])
model.eval()
tok = BPETokenizer.load("tokenizer.json")
prompt = tok.encode("ROMEO:")
N = 120
assert len(prompt) + N <= 128

# 3. cached == uncached (greedy)
a = generate(model, prompt, N, temperature=0, use_cache=True)
b = generate(model, prompt, N, temperature=0, use_cache=False)
print("cached == uncached:", a == b, "| new tokens:", len(a) - len(prompt))

# 4. top_k=1 and a tiny top_p behave like greedy
print("top_k=1 == greedy:", generate(model, prompt, N, top_k=1, seed=0) == a)
print("top_p=1e-6 == greedy:", generate(model, prompt, N, top_p=1e-6, seed=0) == a)

# 5. speed (best of 3 runs each)
def timed(use_cache):
    best = float("inf")
    for _ in range(3):
        t0 = time.time()
        generate(model, prompt, N, temperature=0, use_cache=use_cache)
        best = min(best, time.time() - t0)
    return best

t_nc, t_c = timed(False), timed(True)
print(f"no cache: {t_nc:.2f}s ({N / t_nc:.1f} tok/s) | cache: {t_c:.2f}s ({N / t_c:.1f} tok/s)"
      f" | speed-up: {t_nc / t_c:.2f}x")

# 6. a sample
print("\n" + tok.decode(generate(model, prompt, N, temperature=0.8, top_k=40, seed=1)))