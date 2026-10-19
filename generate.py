import torch
import torch.nn.functional as F


def _filter_logits(logits, top_k=None, top_p=None):
    """logits: 1-D tensor (V,). Returns logits with removed tokens set to -inf.
    Order: top-k first, then top-p on what is left."""
    logits = logits.clone()
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        idx = torch.topk(logits, k).indices
        keep = torch.full_like(logits, float("-inf"))
        keep[idx] = logits[idx]
        logits = keep
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_before = torch.cumsum(probs, dim=-1) - probs   # prob mass strictly before each token
        remove = cum_before >= top_p                       # smallest set whose total >= top_p
        remove[0] = False                                  # always keep at least one token
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf"))
        logits[sorted_idx] = sorted_logits
    return logits


def _sample(logits, temperature, top_k, top_p, gen):
    if temperature == 0:                                   # greedy
        return int(torch.argmax(logits))
    logits = _filter_logits(logits / temperature, top_k, top_p)
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=gen))


@torch.no_grad()
def generate(model, prompt_ids: list[int], max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None,
             use_cache: bool = True, seed: int | None = None) -> list[int]:
    """Returns prompt_ids + the new tokens."""
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids must not be empty")
    if len(prompt_ids) + max_new_tokens > model.config.block_size:
        raise ValueError("prompt + new tokens exceed block_size")

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

    ids = list(prompt_ids)
    cache = [{} for _ in model.blocks] if use_cache else None
    logits, _ = model(torch.tensor([ids], dtype=torch.long, device=device), kv_cache=cache)

    for step in range(max_new_tokens):
        nxt = _sample(logits[0, -1], temperature, top_k, top_p, gen)
        ids.append(nxt)
        if step == max_new_tokens - 1:
            break
        if use_cache:   # feed ONLY the newest token; the cache holds the rest
            logits, _ = model(torch.tensor([[nxt]], dtype=torch.long, device=device), kv_cache=cache)
        else:           # recompute the whole sequence
            logits, _ = model(torch.tensor([ids], dtype=torch.long, device=device))

    if was_training:
        model.train()
    return ids