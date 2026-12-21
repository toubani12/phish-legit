"""Branch B: token ids + padding for the recurrent models (SimpleRNN and LSTM share this exact pipeline).

Vocabulary built on TRAIN only. Index 0 = <pad> (ignored thanks to packed sequences), 1 = <oov>.
Sequences longer than max_len are truncated (the beginning of an SMS is kept); shorter ones are right-padded.
"""
import json
from collections import Counter

import numpy as np

from src.preprocessing.text import DEFAULT_NORM, normalize, tokenize

PAD, OOV = "<pad>", "<oov>"


class Vocab:
    def __init__(self, itos, norm=None):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.norm = dict(norm or DEFAULT_NORM)

    @classmethod
    def build(cls, texts, min_freq=2, max_size=None, norm=None):
        norm = dict(norm or DEFAULT_NORM)
        counts = Counter(w for t in texts for w in tokenize(normalize(t, **norm)))
        words = sorted([w for w, c in counts.items() if c >= min_freq], key=lambda w: (-counts[w], w))
        if max_size:
            words = words[: max_size - 2]
        return cls([PAD, OOV] + words, norm)

    def __len__(self):
        return len(self.itos)

    def tokens(self, text):
        return tokenize(normalize(text, **self.norm))

    def encode(self, text):
        return [self.stoi.get(w, 1) for w in self.tokens(text)]

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump({"itos": self.itos, "norm": self.norm}, f)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(d["itos"], d["norm"])


def encode_batch(texts, vocab: Vocab, max_len: int):
    """-> ids (N, max_len) int64 right-padded with 0, lengths (N,) in [1, max_len], truncated flag (N,)."""
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    lengths = np.ones(len(texts), dtype=np.int64)
    truncated = np.zeros(len(texts), dtype=bool)
    for i, t in enumerate(texts):
        seq = vocab.encode(t)
        truncated[i] = len(seq) > max_len
        seq = seq[:max_len] or [1]            # an empty message becomes a single <oov> token
        ids[i, :len(seq)] = seq
        lengths[i] = len(seq)
    return ids, lengths, truncated
