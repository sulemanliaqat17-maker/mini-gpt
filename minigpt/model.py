"""A small GPT: token and position embeddings, causal self-attention, and a cache for fast generation."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 1024
    context: int = 128
    layers: int = 4
    heads: int = 4
    width: int = 128
    dropout: float = 0.1


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.project = nn.Linear(c.width, 3 * c.width)
        self.out = nn.Linear(c.width, c.width)
        self.dropout = nn.Dropout(c.dropout)
        self.register_buffer("mask", torch.tril(torch.ones(c.context, c.context, dtype=torch.bool)),
                             persistent=False)

    def forward(self, x, cache=None):
        batch, time, width = x.shape
        q, k, v = (t.view(batch, time, self.heads, -1).transpose(1, 2)
                   for t in self.project(x).split(width, dim=2))
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        total = k.size(2)
        scores = q @ k.transpose(-2, -1) / k.size(-1) ** 0.5
        scores = scores.masked_fill(~self.mask[total - time:total, :total], float("-inf"))
        mixed = self.dropout(scores.softmax(-1)) @ v
        return self.out(mixed.transpose(1, 2).reshape(batch, time, width)), (k, v)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.attention = Attention(c)
        self.mlp = nn.Sequential(nn.Linear(c.width, 4 * c.width), nn.GELU(),
                                 nn.Linear(4 * c.width, c.width), nn.Dropout(c.dropout))

    def forward(self, x, cache=None):
        mixed, cache = self.attention(self.norm1(x), cache)
        x = x + mixed
        return x + self.mlp(self.norm2(x)), cache


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab, config.width)
        self.positions = nn.Embedding(config.context, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def forward(self, ids, targets=None, cache=None):
        start = cache[0][0].size(2) if cache else 0
        x = self.tokens(ids) + self.positions(torch.arange(start, start + ids.size(1), device=ids.device))
        new = []
        for i, block in enumerate(self.blocks):
            x, layer = block(x, cache[i] if cache else None)
            new.append(layer)
        logits = self.norm(x) @ self.tokens.weight.T  # output layer shares the embedding weights
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss, new

    @torch.no_grad()
    def generate(self, ids, count, temperature=0.8, top_k=40):
        self.eval()
        cache, step = None, ids[:, -self.config.context:]
        for _ in range(count):
            if cache and cache[0][0].size(2) >= self.config.context:
                cache, step = None, ids[:, -self.config.context // 2:]
            logits, _, cache = self(step, cache=cache)
            logits = logits[:, -1]
            if temperature == 0:
                step = logits.argmax(-1, keepdim=True)
            else:
                cut = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
                step = torch.multinomial((logits.masked_fill(logits < cut, float("-inf")) / temperature).softmax(-1), 1)
            ids = torch.cat([ids, step], 1)
        return ids
