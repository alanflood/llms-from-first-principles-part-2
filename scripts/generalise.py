"""Where does the MLP beat the count table? Split validation text by how familiar its context is."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from neural_lm.checkpoints import load
from neural_lm.data import Vocab, load_text, split
from neural_lm.ngram import NGramModel
from neural_lm.train import losses, make_examples

CONTEXT = 6
K = 0.01                                 # the validation choice for this order, from compare.py
GROUPS = [("never", 0, 0), ("1-9", 1, 9), ("10-99", 10, 99), ("100+", 100, math.inf)]


def main() -> None:
    text = load_text()
    vocab = Vocab.from_text(text)
    train, val, _ = split(vocab.encode(text))
    table = NGramModel(CONTEXT + 1, vocab.size, vocab.bos, k=K).fit(train)
    mlp = load(vocab.size, CONTEXT)

    seen = torch.tensor([table.totals.get(h, 0) for h, _ in table.contexts(val)])
    table_loss = torch.tensor([-math.log(table.prob(h, c)) for h, c in table.contexts(val)])
    mlp_loss = losses(mlp, *make_examples(val, CONTEXT, vocab.bos))

    print("times seen   share of    count table   neural network")
    print("in training  validation  perplexity    perplexity")
    for name, low, high in GROUPS:
        group = (seen >= low) & (seen <= high)
        print(f"{name:<11}  {group.float().mean().item():>9.1%}  {table_loss[group].mean().exp().item():>10.2f}  "
              f"{mlp_loss[group].mean().exp().item():>15.2f}")

    print("\nclosest characters by cosine similarity of their embeddings")
    vectors = F.normalize(mlp.embed.weight.detach()[:vocab.size], dim=-1)
    for c in "aetTK.?":
        similarity = vectors @ vectors[vocab.encode(c)[0]]
        nearest = similarity.argsort(descending=True)[1:5]
        print(f"{c!r}: " + "  ".join(f"{vocab.chars[i]!r} {similarity[i]:.2f}" for i in nearest.tolist()))


if __name__ == "__main__":
    main()
