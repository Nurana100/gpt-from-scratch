import json


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self):
        self.merges = []                                  # merges[k] = pair that became 256+k
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> bytes

    def train(self, text: str, vocab_size: int) -> None:
        ids = list(text.encode("utf-8"))
        self.merges = []
        self.vocab = {i: bytes([i]) for i in range(256)}
        for k in range(vocab_size - 256):
            counts = {}
            for pair in zip(ids, ids[1:]):
                counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            # most frequent; ties -> smallest a, then smallest b
            best = min(counts, key=lambda p: (-counts[p], p[0], p[1]))
            new_id = 256 + k
            ids = _merge(ids, best, new_id)
            self.merges.append(best)
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        for k, pair in enumerate(self.merges):
            if len(ids) < 2:
                break
            ids = _merge(ids, pair, 256 + k)
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"merges": [list(p) for p in self.merges]}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        tok = cls()
        with open(path) as f:
            data = json.load(f)
        tok.merges = [tuple(p) for p in data["merges"]]
        for k, (a, b) in enumerate(tok.merges):
            tok.vocab[256 + k] = tok.vocab[a] + tok.vocab[b]
        return tok