"""Generate text from a trained MLP language model."""
from __future__ import annotations

import argparse

from neural_lm.checkpoints import load
from neural_lm.data import Vocab, load_text
from neural_lm.train import sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", type=int, default=6)
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--prompt", default="ROMEO:\n")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    vocab = Vocab.from_text(load_text())
    model = load(vocab.size, args.context)
    ids = sample(model, vocab.encode(args.prompt), args.length, vocab.bos, seed=args.seed)
    print(args.prompt + vocab.decode(ids))


if __name__ == "__main__":
    main()
