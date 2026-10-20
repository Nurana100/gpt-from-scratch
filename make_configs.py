import json

base = {"run_id": "M", "n_layer": 4, "n_head": 4, "n_embd": 128, "block_size": 128,
        "dropout": 0.1, "batch_size": 32, "max_steps": 3000, "max_lr": 1e-3,
        "warmup_steps": 200, "eval_interval": 100, "seed": 42, "ablation": "none"}

runs = {
    "S":  {"n_layer": 2, "n_head": 2, "n_embd": 64},
    "L":  {"n_layer": 6, "n_head": 6, "n_embd": 192},
    "A1": {"ablation": "no_pos"},
    "A2": {"ablation": "post_ln"},
    "A3": {"max_lr": 1e-2, "ablation": "high_lr"},
    "A4": {"dropout": 0.0, "ablation": "no_dropout"},
    "A5": {"n_head": 1, "ablation": "one_head"},
}

for name, changes in runs.items():
    cfg = dict(base, run_id=name, **changes)
    with open(f"configs/{name}.json", "w") as f:
        json.dump(cfg, f)
    print("wrote", name, changes)