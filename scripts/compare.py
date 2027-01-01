"""Score the count models and the MLPs on the same held-out text."""
from __future__ import annotations

import math

from neural_lm.checkpoints import load
from neural_lm.data import Vocab, load_text, split
from neural_lm.ngram import InterpolatedNGram, NGramModel
from neural_lm.train import losses, make_examples

K_GRID = [0.001, 0.01, 0.1, 0.5, 1.0]
WEIGHT_GRID = [1, 4, 8, 12, 16, 24]


def main() -> None:
    text = load_text()
    vocab = Vocab.from_text(text)
    train, val, test = split(vocab.encode(text))

    print("            count table            |        neural network")
    print("context  contexts  val PPL test PPL | parameters  val PPL test PPL")
    for context in (1, 2, 3, 4, 5, 6, 8):
        table = NGramModel(context + 1, vocab.size, vocab.bos).fit(train)
        scores = {}
        for k in K_GRID:                 # choose k on the validation text, as in part 1
            table.k = k
            scores[k] = table.perplexity(val)
        table.k = min(scores, key=scores.get)

        mlp = load(vocab.size, context)
        mlp_val, mlp_test = (losses(mlp, *make_examples(ids, context, vocab.bos)).mean().exp().item()
                             for ids in (val, test))
        size = sum(p.numel() for p in mlp.parameters())
        print(f"{context:>7}  {len(table.counts):>8,}  {scores[table.k]:>7.2f} {table.perplexity(test):>8.2f} | "
              f"{size:>10,}  {mlp_val:>7.2f} {mlp_test:>8.2f}", flush=True)

    print("\ninterpolated count model")
    print("context  best weight  val PPL test PPL")
    best = math.inf, None
    for context in (3, 4, 5, 6, 8):
        model = InterpolatedNGram(context + 1, vocab.size, vocab.bos).fit(train)
        scores = {}
        for weight in WEIGHT_GRID:       # tuned on the validation text, just like k
            model.weight = weight
            scores[weight] = model.perplexity(val)
        model.weight = min(scores, key=scores.get)
        score = scores[model.weight]
        best = min(best, (score, context))
        print(f"{context:>7}  {model.weight:>11}  {score:>7.2f} {model.perplexity(test):>8.2f}", flush=True)
    print(f"best on validation: context {best[1]}")


if __name__ == "__main__":
    main()
