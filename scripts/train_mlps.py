"""Train one MLP language model for each context length, several at a time, and save them."""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch

from neural_lm.checkpoints import save
from neural_lm.data import Vocab, load_text, split
from neural_lm.models import MLPLanguageModel
from neural_lm.train import losses, make_examples, train_mlp


def run(job: tuple[int, int]) -> str:
    context, seed = job
    torch.set_num_threads(1)             # one core each, and repeatable results
    text = load_text()
    vocab = Vocab.from_text(text)
    train, val, _ = split(vocab.encode(text))

    torch.manual_seed(seed)
    model = MLPLanguageModel(vocab.size, context)
    start = time.perf_counter()
    train_mlp(model, *make_examples(train, context, vocab.bos), seed=seed)
    secs = time.perf_counter() - start
    save(model, seed)
    val_ppl = losses(model, *make_examples(val, context, vocab.bos)).mean().exp().item()
    return f"context {context}, seed {seed}: validation perplexity {val_ppl:.2f} ({secs:.0f} s)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contexts", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234])
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()

    load_text()                          # download once, before the workers start
    jobs = [(c, s) for s in args.seeds for c in args.contexts]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for line in pool.map(run, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
