"""Two neural language models. Both return logits: one raw score per possible next character."""
from __future__ import annotations

import torch
from torch import nn


class NeuralBigram(nn.Module):
    """One row of logits for each previous character, and nothing else."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        # One extra row for the "start of text" marker, which appears only in contexts.
        self.W = nn.Parameter(torch.zeros(vocab_size + 1, vocab_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W[x]


class MLPLanguageModel(nn.Module):
    """Look up a vector for each context character, join the vectors, mix them, score the next one."""

    def __init__(self, vocab_size: int, context: int, embed_dim: int = 24, hidden: int = 256) -> None:
        super().__init__()
        self.context = context
        self.embed = nn.Embedding(vocab_size + 1, embed_dim)
        self.hidden = nn.Linear(context * embed_dim, hidden)
        self.out = nn.Linear(hidden, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.embed(x)                                # (batch, context, embed_dim)
        h = torch.tanh(self.hidden(e.flatten(1)))        # (batch, hidden)
        return self.out(h)                               # (batch, vocab_size)
