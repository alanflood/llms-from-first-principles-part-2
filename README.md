# LLMs from First Principles, Part 2: From Counts to a Neural Network

Companion code for the second post in the *LLMs from First Principles* series on [The Confidence Interval](https://theconfidenceinterval.com). [Part 1](https://github.com/alanflood/llms-from-first-principles-part-1) built a language model by counting. This part replaces the count table with models trained by gradient descent:

- a neural bigram model, which learns the same probabilities as the count table,
- an MLP language model with learned embeddings, in the style of Bengio et al. (2003), at context lengths from 1 to 8 characters,
- a comparison with two count models on the same held-out text.

| Path | What it is |
|---|---|
| `src/neural_lm/models.py` | the two neural models |
| `src/neural_lm/train.py` | training examples, training loop, evaluation, sampling |
| `src/neural_lm/ngram.py` | the count models: part 1's n-gram, and an interpolated one |
| `results/` | the output of each script |

## Setup

Needs Python 3.11 or later. Everything runs on a laptop CPU.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

On Linux, `pip` downloads PyTorch with its GPU libraries, which take several gigabytes. To avoid that, install the CPU-only build of PyTorch first, using the selector on [pytorch.org](https://pytorch.org/get-started/locally/).

## Run

```bash
python scripts/bigram.py        # the neural bigram model against the count table
python scripts/train_mlps.py    # train the MLPs: run this before the three scripts below
python scripts/compare.py       # count models against MLPs, by context length
python scripts/generalise.py    # familiar and unfamiliar contexts, and the embeddings
python scripts/generate.py      # write some text
pytest
```

On a 4-core CPU, `bigram.py` took about half a minute and each MLP 17 to 34 seconds. Results may differ in the last digit on other machines. `results/train_mlps.txt` also has two more random seeds: `python scripts/train_mlps.py --seeds 1234 1 2`. After that, `generalise.py --seed 1` shows whether a finding holds for another seed, and `generalise.py --split test` repeats the table on the test text.

## Data

Tiny Shakespeare is a plain-text collection of Shakespeare's plays (public domain), as distributed in [karpathy/char-rnn](https://github.com/karpathy/char-rnn). It is downloaded on first use and checked against a SHA-256 hash.

## Licence

MIT
