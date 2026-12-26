"""Byte-pair encoding, written from scratch. Any text can be encoded, because it starts from raw bytes."""
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

WORDS = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def _merge(ids, pair, new):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class Tokenizer:
    def __init__(self, merges=()):
        self.merges = [tuple(m) for m in merges]
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.bytes = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.bytes[256 + i] = self.bytes[a] + self.bytes[b]
        self._word = lru_cache(100_000)(self._encode_word)

    @property
    def size(self):
        return 256 + len(self.merges)

    @classmethod
    def train(cls, text, size):
        words = Counter(tuple(w.encode()) for w in WORDS.findall(text))
        merges = []
        while 256 + len(merges) < size:
            pairs = Counter()
            for word, count in words.items():
                for pair in zip(word, word[1:]):
                    pairs[pair] += count
            if not pairs:
                break
            best = max(pairs, key=lambda p: (pairs[p], p))
            new = 256 + len(merges)
            merges.append(best)
            merged = Counter()
            for word, count in words.items():
                merged[_merge(word, best, new) if best[0] in word else word] += count
            words = merged
        return cls(merges)

    def _encode_word(self, word):
        ids = tuple(word.encode())
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.rank.get(p, float("inf")))
            if pair not in self.rank:
                break
            ids = _merge(ids, pair, 256 + self.rank[pair])
        return ids

    def encode(self, text):
        return [i for word in WORDS.findall(text) for i in self._word(word)]

    def decode(self, ids):
        return b"".join(self.bytes[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        Path(path).write_text(json.dumps(self.merges))

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))
