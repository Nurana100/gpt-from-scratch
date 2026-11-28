import numpy as np
from tokenizer import BPETokenizer

text = open("data/input.txt", encoding="utf-8").read()
val_text = text[int(0.9 * len(text)):]
val_ids = np.load("data/val_ids.npy")
nbytes = len(val_text.encode("utf-8"))
print("val bytes:", nbytes, "| val tokens:", len(val_ids), "| bytes per token:", round(nbytes / len(val_ids), 3))

tok = BPETokenizer.load("tokenizer.json")
print([tok.vocab[256 + k] for k in range(10)])