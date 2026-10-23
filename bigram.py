import os

import numpy as np
import pandas as pd

from train import load_ids

V = 1024
ALPHA = 1.0   # add-one (Laplace) smoothing


def main():
    train_ids, val_ids = load_ids()

    counts = np.zeros((V, V), dtype=np.float64)
    np.add.at(counts, (train_ids[:-1], train_ids[1:]), 1)
    probs = (counts + ALPHA) / (counts.sum(axis=1, keepdims=True) + ALPHA * V)
    nll = -np.log(probs[val_ids[:-1], val_ids[1:]]).mean()
    print(f"bigram val loss (nats/token): {nll:.4f}")

    row = dict(run_id="bigram", n_layer="", n_head="", n_embd="", block_size=1, max_lr="",
               max_steps="", ablation="none", params=V * V,
               best_val_loss=nll, final_train_loss="", tokens_per_sec="", wall_time_min="")
    if os.path.exists("runs.csv"):
        df = pd.read_csv("runs.csv")
        df = df[df["run_id"] != "bigram"]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv("runs.csv", index=False)

    m = pd.read_csv("runs.csv")
    gpt = m.loc[m["run_id"] == "M", "best_val_loss"].astype(float).iloc[0]
    print(f"M best val: {gpt:.4f}  improvement over bigram: {(1 - gpt / nll) * 100:.1f}%")


if __name__ == "__main__":
    main()