"""Build training examples, train by gradient descent, evaluate and sample."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import MLPLanguageModel


def make_examples(ids: list[int], context: int, bos: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (x, y): every window of `context` characters, and the character that follows it."""
    padded = torch.tensor([bos] * context + list(ids))
    x = padded[:-1].unfold(0, context, 1)
    y = padded[context:]
    return x, y


def train_mlp(model: MLPLanguageModel, x: torch.Tensor, y: torch.Tensor, steps: int = 12_000,
              batch_size: int = 512, lr: float = 3e-3, seed: int = 1234) -> None:
    """Minimise cross-entropy on random batches, with the learning rate falling to zero."""
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    for _ in range(steps):
        batch = torch.randint(len(y), (batch_size,), generator=generator)
        loss = F.cross_entropy(model(x[batch]), y[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()


@torch.no_grad()
def losses(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 8192) -> torch.Tensor:
    """The negative log-likelihood of every example, in nats."""
    parts = [F.cross_entropy(model(xb), yb, reduction="none")
             for xb, yb in zip(x.split(batch_size), y.split(batch_size))]
    return torch.cat(parts)


@torch.no_grad()
def sample(model: MLPLanguageModel, prompt: list[int], length: int, bos: int, seed: int = 1234) -> list[int]:
    """Generate `length` characters, feeding each one back in as context."""
    generator = torch.Generator().manual_seed(seed)
    history = [bos] * model.context + list(prompt)
    for _ in range(length):
        logits = model(torch.tensor([history[-model.context:]]))
        probs = F.softmax(logits[0], dim=-1)
        history.append(int(torch.multinomial(probs, 1, generator=generator)))
    return history[model.context + len(prompt):]
