import torch
from generate import generate
from model import GPT, GPTConfig
from tokenizer import BPETokenizer

ck = torch.load("checkpoints/M.pt", map_location="cpu")
model = GPT(GPTConfig(**ck["config"]))
model.load_state_dict(ck["model"])
model.eval()
tok = BPETokenizer.load("tokenizer.json")
prompt = tok.encode("ROMEO:")

out = []
for seed in (1, 2, 3):
    ids = generate(model, prompt, 120, temperature=0.8, seed=seed)
    out.append(f"--- sample {seed} (run M, temperature 0.8, seed {seed}, 120 new tokens) ---\n"
               + tok.decode(ids) + "\n")
open("samples.txt", "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out))