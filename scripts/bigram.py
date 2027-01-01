"""Train a neural bigram model by plain gradient descent and compare it with counting."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from neural_lm.data import Vocab, load_text, split
from neural_lm.models import NeuralBigram
from neural_lm.ngram import NGramModel
from neural_lm.train import make_examples

STEPS = 2000
LEARNING_RATE = 50.0


def main() -> None:
    text = load_text()
    vocab = Vocab.from_text(text)
    train, _, _ = split(vocab.encode(text))

    counted = NGramModel(2, vocab.size, vocab.bos, k=0.0).fit(train)
    print(f"count table, training loss: {counted.nll(train):.4f} nats\n")

    x, y = make_examples(train, 1, vocab.bos)
    x = x[:, 0]
    model = NeuralBigram(vocab.size)
    print(" step  training loss")
    for step in range(STEPS + 1):
        # The same value as F.cross_entropy(model(x), y), but the softmax is
        # computed once per row of W instead of once per training example.
        log_probs = F.log_softmax(model.W, dim=-1)
        loss = -log_probs[x, y].mean()
        if step in (0, 10, 100, 500, 1000, 2000):
            print(f"{step:>5}  {loss.item():.4f}")
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            model.W -= LEARNING_RATE * model.W.grad

    with torch.no_grad():
        learned = F.softmax(model.W, dim=-1)
    print("\npair     seen  counted  learned")
    for prev, nxt in ["th", "qu", "e ", ":\n", "Zo"]:
        h, c = vocab.encode(prev + nxt)
        print(f"{prev + nxt!r:<6} {counted.counts[(h,)][c]:>6,}  {counted.prob((h,), c):>7.3f}  {learned[h, c]:>7.3f}")

    for least, most in [(1000, 10**9), (1, 999)]:
        rows = [h for (h,), n in counted.totals.items() if least <= n <= most]
        target = torch.tensor([[counted.prob((h,), c) for c in range(vocab.size)] for h in rows])
        gap = (learned[rows] - target).abs().max().item()
        label = f"{least:,}+ times" if least == 1000 else "fewer times"
        print(f"largest gap, {len(rows)} characters seen {label}: {gap:.3f}")


if __name__ == "__main__":
    main()
