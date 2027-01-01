"""Save and load trained MLPs, so the other scripts needn't train again."""
from __future__ import annotations

from pathlib import Path

import torch

from .models import MLPLanguageModel

CHECKPOINT_DIR = Path(__file__).resolve().parents[2] / "checkpoints"


def _path(context: int, seed: int) -> Path:
    return CHECKPOINT_DIR / f"mlp_context{context}_seed{seed}.pt"


def save(model: MLPLanguageModel, seed: int) -> None:
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), _path(model.context, seed))


def load(vocab_size: int, context: int, seed: int = 1234) -> MLPLanguageModel:
    path = _path(context, seed)
    if not path.exists():
        raise SystemExit(f"{path.name} not found: run `python scripts/train_mlps.py` first")
    model = MLPLanguageModel(vocab_size, context)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model
