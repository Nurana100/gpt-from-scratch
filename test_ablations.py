import torch
from model import GPT, GPTConfig

for abl in ["none", "no_pos", "post_ln"]:
    torch.manual_seed(0)
    m = GPT(GPTConfig(), ablation=abl)
    m.eval()
    idx = torch.randint(0, 1024, (2, 16))
    _, loss = m(idx, idx)
    idx2 = idx.clone()
    idx2[:, 10] = (idx2[:, 10] + 1) % 1024
    l1, _ = m(idx)
    l2, _ = m(idx2)
    print(f"{abl:8s} params {m.num_params()}  loss {loss.item():.3f}  causal {torch.allclose(l1[:, :10], l2[:, :10])}")