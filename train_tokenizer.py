from tokenizer import BPETokenizer

text = open("data/input.txt", encoding="utf-8").read()
n = int(0.9 * len(text))
train_text = text[:n]          # tokenizer sees TRAIN ONLY

tok = BPETokenizer()
tok.train(train_text, 1024)
tok.save("tokenizer.json")

assert tok.decode(tok.encode(text)) == text
t2 = BPETokenizer.load("tokenizer.json")
assert t2.encode(train_text[:5000]) == tok.encode(train_text[:5000])
print("ok", len(tok.merges))
print("first 10 merges:", [tok.vocab[256 + k] for k in range(10)])