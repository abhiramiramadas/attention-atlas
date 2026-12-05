"""
Algorithmic sequence-to-sequence tasks.

Each task is small enough to train on a laptop CPU in a minute or two, yet each one
forces attention to learn a different "routing" pattern, which is what makes the
attention maps worth looking at:

  copy     a b c d   ->  a b c d     cross-attention learns the diagonal
  reverse  a b c d   ->  d c b a     cross-attention learns the anti-diagonal
  sort     d a c b   ->  a b c d     attention becomes content-based, not position-based
  add      1234+5678 ->  21960       sum written right-to-left (06912 reversed), so carries
                                     flow in the same direction the model writes
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

import torch

PAD, BOS = "<pad>", "<s>"


@dataclass
class Task:
    name: str
    title: str
    description: str
    symbols: list[str]
    sample: Callable[[random.Random], tuple[list[str], list[str]]]
    steps: int = 2000
    warmup: int = 400
    # None = the paper's schedule (5.3). A number = linear warmup to that rate, then hold it.
    # Addition needs this: the paper's peak (~4e-3 at d_model=128) leaves it stuck at ~40%.
    peak_lr: float | None = None
    dropout: float = 0.1
    batch_size: int = 64

    def __post_init__(self):
        self.itos = [PAD, BOS] + self.symbols
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    @property
    def vocab(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    def encode(self, toks):
        return [self.stoi[t] for t in toks]

    def decode(self, ids):
        return [self.itos[i] for i in ids]

    def batch(self, n: int, rng: random.Random, device="cpu"):
        """Returns src, decoder input (target shifted right, starting with <s>), target."""
        pairs = [self.sample(rng) for _ in range(n)]
        src = torch.tensor([self.encode(s) for s, _ in pairs], device=device)
        tgt = torch.tensor([self.encode(t) for _, t in pairs], device=device)
        bos = torch.full((n, 1), self.bos_id, device=device)
        return src, torch.cat([bos, tgt[:, :-1]], dim=1), tgt


LETTERS = list("abcdefghijkl")
DIGITS = list("0123456789")
SEQ = 10


def _copy(rng):
    s = [rng.choice(LETTERS) for _ in range(SEQ)]
    return s, list(s)


def _reverse(rng):
    s = [rng.choice(LETTERS) for _ in range(SEQ)]
    return s, s[::-1]


def _sort(rng):
    s = [rng.choice(LETTERS) for _ in range(SEQ)]
    return s, sorted(s)


def _add(rng):
    a, b = rng.randrange(10_000), rng.randrange(10_000)
    src = list(f"{a:04d}+{b:04d}")
    # The sum is written least-significant digit first, the way people add by hand:
    # every digit then depends only on its own column and the carry already produced.
    return src, list(f"{a + b:05d}")[::-1]


TASKS: dict[str, Task] = {
    t.name: t
    for t in [
        Task("copy", "Copy", "Repeat the input exactly.", LETTERS, _copy, steps=1500),
        Task("reverse", "Reverse", "Write the input backwards.", LETTERS, _reverse, steps=1500),
        Task("sort", "Sort", "Output the letters in alphabetical order.", LETTERS, _sort, steps=3000),
        Task("add", "Addition", "Add two 4-digit numbers. The sum is written right-to-left, like adding by hand.", DIGITS + ["+"], _add, steps=2500, warmup=200, peak_lr=5e-4, dropout=0.0, batch_size=128),
    ]
}
