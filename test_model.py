import torch
from model import GPT, GPTConfig

cfg = GPTConfig()
m = GPT(cfg)
print("params:", m.num_params())
V, d, T, L = cfg.vocab_size, cfg.n_embd, cfg.block_size, cfg.n_layer
print("formula:", V*d + T*d + L*(12*d*d + 4*d) + 2*d)

m.eval()
idx = torch.randint(0, V, (2, 16))
logits, loss = m(idx, idx)
print("logits shape:", logits.shape, "loss:", loss.item())

idx2 = idx.clone()
idx2[:, 10] = (idx2[:, 10] + 1) % V
l1, _ = m(idx)
l2, _ = m(idx2)
print("earlier positions unchanged:", torch.allclose(l1[:, :10], l2[:, :10]))
print("position 10 changed:", not torch.allclose(l1[:, 10], l2[:, 10]))