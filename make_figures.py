import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = pd.read_csv("runs.csv")
names = ["S", "M", "L", "A1", "A2", "A3", "A4", "A5"]

# Figure 1: validation loss curves of all runs
plt.figure(figsize=(8, 5))
for n in names:
    df = pd.read_csv(f"logs/{n}.csv")
    plt.plot(df["step"], df["val_loss"], label=n)
bigram = float(runs.loc[runs["run_id"] == "bigram", "best_val_loss"].iloc[0])
plt.axhline(bigram, color="gray", linestyle="--", label="bigram")
plt.xlabel("step")
plt.ylabel("validation loss (nats/token)")
plt.title("Validation loss, all runs")
plt.ylim(3.5, 6.5)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig1_val_curves.png", dpi=150)
plt.close()

# Figure 2: best val loss vs parameter count (S, M, L)
sub = runs[runs["run_id"].isin(["S", "M", "L"])].copy()
sub["params"] = sub["params"].astype(float)
sub["best_val_loss"] = sub["best_val_loss"].astype(float)
sub = sub.sort_values("params")
plt.figure(figsize=(6, 4.5))
plt.plot(sub["params"], sub["best_val_loss"], "o-")
for _, r in sub.iterrows():
    plt.annotate(r["run_id"], (r["params"], r["best_val_loss"]),
                 textcoords="offset points", xytext=(6, 6))
plt.xscale("log")
plt.xlabel("parameters (log scale)")
plt.ylabel("best validation loss")
plt.title("Scaling: S, M, L")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.grid(alpha=0.3)
plt.xticks([2e5, 1e6, 3e6], ["2e5", "1e6", "3e6"])
plt.minorticks_off()
plt.tight_layout()
plt.savefig("fig2_scaling.png", dpi=150)
plt.close()

print("saved fig1_val_curves.png and fig2_scaling.png")