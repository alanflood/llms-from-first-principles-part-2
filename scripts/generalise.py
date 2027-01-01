"""Where does the MLP beat counting? Split held-out text by how familiar its context is."""
from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F

from neural_lm.checkpoints import load
from neural_lm.data import Vocab, load_text, split
from neural_lm.ngram import InterpolatedNGram, NGramModel
from neural_lm.train import losses, make_examples

CONTEXT = 6
K = 0.01                                 # the validation choice for this order, from compare.py
INTERPOLATED_CONTEXT, WEIGHT = 8, 12     # likewise
GROUPS = [("never", 0, 0), ("1-9", 1, 9), ("10-99", 10, 99), ("100+", 100, math.inf)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1234, help="which trained MLP to load")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()

    text = load_text()
    vocab = Vocab.from_text(text)
    train, val, test = split(vocab.encode(text))
    held_out = val if args.split == "validation" else test
    table = NGramModel(CONTEXT + 1, vocab.size, vocab.bos, k=K).fit(train)
    interpolated = InterpolatedNGram(INTERPOLATED_CONTEXT + 1, vocab.size, vocab.bos, WEIGHT).fit(train)
    mlp = load(vocab.size, CONTEXT, args.seed)

    seen = torch.tensor([table.totals.get(h, 0) for h, _ in table.contexts(held_out)])
    table_loss = torch.tensor([-math.log(table.prob(h, c)) for h, c in table.contexts(held_out)])
    mixed_loss = torch.tensor([-math.log(interpolated.prob(h, c))
                               for h, c in interpolated.models[-1].contexts(held_out)])
    mlp_loss = losses(mlp, *make_examples(held_out, CONTEXT, vocab.bos))

    print("times seen   share of    add-k   interpolated  neural")
    print(f"in training  {args.split:<10}  counts  counts        network")
    for name, low, high in GROUPS:
        group = (seen >= low) & (seen <= high)
        print(f"{name:<11}  {group.float().mean().item():>9.1%}  {table_loss[group].mean().exp().item():>6.2f}  "
              f"{mixed_loss[group].mean().exp().item():>12.2f}  {mlp_loss[group].mean().exp().item():>7.2f}")

    print("\nclosest characters by cosine similarity of their embeddings")
    vectors = F.normalize(mlp.embed.weight.detach()[:vocab.size], dim=-1)
    for c in "aetTK.?":
        similarity = vectors @ vectors[vocab.encode(c)[0]]
        nearest = similarity.argsort(descending=True)[1:5]
        print(f"{c!r}: " + "  ".join(f"{vocab.chars[i]!r} {similarity[i]:.2f}" for i in nearest.tolist()))


if __name__ == "__main__":
    main()
