import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 1024
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x, cache=None):                       # CHANGED: optional cache
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, H, T, C/H)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        if cache is not None:                               # CHANGED: new block
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        S = k.size(2)                                       # CHANGED: total length so far
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        att = att.masked_fill(self.mask[:, :, S - T:S, :S] == 0, float("-inf"))   # CHANGED
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v                                   # (B, H, T, C/H)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.fc2 = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x):
        x = F.gelu(self.fc1(x), approximate="tanh")
        x = self.fc2(x)
        return self.drop(x)


class Block(nn.Module):
    def __init__(self, config, post_ln=False):
        super().__init__()
        self.post_ln = post_ln
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, cache=None):
        if self.post_ln:                                    # A2: x = LN(x + Attn(x)), x = LN(x + MLP(x))
            x = self.ln1(x + self.attn(x, cache))
            x = self.ln2(x + self.mlp(x))
        else:                                               # default Pre-LN
            x = x + self.attn(self.ln1(x), cache)
            x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig, ablation: str = "none"):
        super().__init__()
        assert ablation in ("none", "no_pos", "post_ln"), f"unknown ablation {ablation}"
        self.config = config
        self.ablation = ablation
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        # A1: no position embedding at all
        self.pos_emb = None if ablation == "no_pos" else nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config, post_ln=(ablation == "post_ln"))
                                     for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight        # weight tying

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None, kv_cache=None):
        B, T = idx.shape
        past = 0
        if kv_cache is not None and "k" in kv_cache[0]:
            past = kv_cache[0]["k"].size(2)
        assert past + T <= self.config.block_size, "sequence longer than block_size"
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(past, past + T, device=idx.device)
            x = x + self.pos_emb(pos)
        x = self.drop(x)
        for i, block in enumerate(self.blocks):
            x = block(x, None if kv_cache is None else kv_cache[i])
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())   # parameters() already dedups tied weights