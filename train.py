import argparse
import csv
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer

DEFAULTS = dict(run_id="run", n_layer=4, n_head=4, n_embd=128, block_size=128,
                dropout=0.1, batch_size=32, max_steps=3000, max_lr=1e-3,
                warmup_steps=200, eval_interval=100, seed=42, ablation="none")
WEIGHT_DECAY = 0.1


def load_ids():
    """Tokenize train/val text once and cache the ids on disk."""
    tr, va = "data/train_ids.npy", "data/val_ids.npy"
    if os.path.exists(tr) and os.path.exists(va):
        return np.load(tr), np.load(va)
    text = open("data/input.txt", encoding="utf-8").read()
    n = int(0.9 * len(text))
    tok = BPETokenizer.load("tokenizer.json")
    train_ids = np.array(tok.encode(text[:n]), dtype=np.int64)
    val_ids = np.array(tok.encode(text[n:]), dtype=np.int64)
    np.save(tr, train_ids)
    np.save(va, val_ids)
    return train_ids, val_ids


def get_batch(data, batch_size, block_size, gen, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i:i + block_size]) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size]) for i in ix])
    return x.to(device), y.to(device)


def get_lr(step, cfg):
    """step is 0-based. Linear warm-up, then cosine decay to 0.1 * max_lr."""
    if step < cfg["warmup_steps"]:
        return cfg["max_lr"] * (step + 1) / cfg["warmup_steps"]
    progress = (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - cfg["warmup_steps"])
    progress = min(progress, 1.0)
    min_lr = 0.1 * cfg["max_lr"]
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (cfg["max_lr"] - min_lr)


@torch.no_grad()
def estimate_val_loss(model, val_ids, cfg, device):
    model.eval()
    gen = torch.Generator().manual_seed(cfg["seed"] + 1)   # same 50 batches every time
    losses = []
    for _ in range(50):
        x, y = get_batch(val_ids, cfg["batch_size"], cfg["block_size"], gen, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    cfg.update(json.load(open(args.config)))

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ids, val_ids = load_ids()

    gpt_cfg = GPTConfig(vocab_size=1024, block_size=cfg["block_size"], n_layer=cfg["n_layer"],
                        n_head=cfg["n_head"], n_embd=cfg["n_embd"], dropout=cfg["dropout"])
    abl = cfg["ablation"]
    model = GPT(gpt_cfg, ablation=abl if abl in ("no_pos", "post_ln") else "none").to(device)
    n_params = model.num_params()

    # weight decay only on parameters with 2+ dimensions
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg["max_lr"], betas=(0.9, 0.95))

    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    log_path = f"logs/{cfg['run_id']}.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "train_loss", "val_loss", "lr", "tokens_seen"])

    gen = torch.Generator().manual_seed(cfg["seed"])
    best_val, running, last_train = float("inf"), [], float("nan")
    train_time, start = 0.0, time.time()
    model.train()

    for step in range(1, cfg["max_steps"] + 1):
        lr = get_lr(step - 1, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train_ids, cfg["batch_size"], cfg["block_size"], gen, device)

        t0 = time.time()
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running.append(loss.item())
        train_time += time.time() - t0

        if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
            last_train = sum(running) / len(running)
            running = []
            val = estimate_val_loss(model, val_ids, cfg, device)
            tokens_seen = step * cfg["batch_size"] * cfg["block_size"]
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, last_train, val, lr, tokens_seen])
            if val < best_val:
                best_val = val
                torch.save({"model": model.state_dict(), "config": gpt_cfg.__dict__},
                           f"checkpoints/{cfg['run_id']}.pt")
            print(f"step {step:5d} | train {last_train:.4f} | val {val:.4f} | lr {lr:.2e}")

    tokens_per_sec = cfg["max_steps"] * cfg["batch_size"] * cfg["block_size"] / train_time
    row = dict(run_id=cfg["run_id"], n_layer=cfg["n_layer"], n_head=cfg["n_head"],
               n_embd=cfg["n_embd"], block_size=cfg["block_size"], max_lr=cfg["max_lr"],
               max_steps=cfg["max_steps"], ablation=cfg["ablation"], params=n_params,
               best_val_loss=best_val, final_train_loss=last_train,
               tokens_per_sec=tokens_per_sec, wall_time_min=(time.time() - start) / 60)
    if os.path.exists("runs.csv"):
        df = pd.read_csv("runs.csv")
        df = df[df["run_id"] != cfg["run_id"]]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv("runs.csv", index=False)
    print("done:", row)


if __name__ == "__main__":
    main()