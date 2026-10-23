import numpy as np
import torch
from model import GPT, GPTConfig
from train import estimate_val_loss

val_ids = np.load("data/val_ids.npy")
ck = torch.load("checkpoints/M.pt", map_location="cpu")
m = GPT(GPTConfig(**ck["config"]))
m.load_state_dict(ck["model"])
cfg = {"seed": 42, "batch_size": 32, "block_size": 128}
print("val loss of checkpoints/M.pt:", estimate_val_loss(m, val_ids, cfg, "cpu"))