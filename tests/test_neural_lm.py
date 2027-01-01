import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from neural_lm.data import Vocab
from neural_lm.models import MLPLanguageModel, NeuralBigram
from neural_lm.ngram import InterpolatedNGram, NGramModel
from neural_lm.train import losses, make_examples, sample, train_mlp

torch.set_num_threads(1)                 # these models are tiny, so extra threads only slow them down

TEXT = "the cat sat on the mat. the hat sat on the cat. "
VOCAB = Vocab.from_text(TEXT)
IDS = VOCAB.encode(TEXT)


def test_examples_are_sliding_windows():
    x, y = make_examples([0, 1, 2], context=2, bos=9)
    assert x.tolist() == [[9, 9], [9, 0], [0, 1]]
    assert y.tolist() == [0, 1, 2]


def test_zero_logits_give_the_uniform_model():
    x, y = make_examples(IDS, 1, VOCAB.bos)
    loss = F.cross_entropy(NeuralBigram(VOCAB.size)(x[:, 0]), y)
    assert loss.item() == pytest.approx(math.log(VOCAB.size))


def test_row_lookup_is_one_hot_times_matrix():
    W = torch.randn(VOCAB.size + 1, VOCAB.size)
    x = torch.tensor([3, 0, 3])
    one_hot = F.one_hot(x, VOCAB.size + 1).float()
    assert torch.equal(one_hot @ W, W[x])


def test_gradient_is_predicted_minus_observed():
    """For row h: (share of examples with context h) * (model probabilities - count frequencies)."""
    counted = NGramModel(2, VOCAB.size, VOCAB.bos, k=0.0).fit(IDS)
    x, y = make_examples(IDS, 1, VOCAB.bos)
    model = NeuralBigram(VOCAB.size)
    with torch.no_grad():
        model.W.normal_(generator=torch.Generator().manual_seed(0))
    F.cross_entropy(model(x[:, 0]), y).backward()
    for (h,), n in counted.totals.items():
        observed = torch.tensor(counted.distribution((h,)), dtype=torch.float32)
        expected = n / len(IDS) * (F.softmax(model.W[h], dim=-1) - observed)
        assert torch.allclose(model.W.grad[h], expected, atol=1e-6)


def test_bigram_training_reaches_the_count_table():
    counted = NGramModel(2, VOCAB.size, VOCAB.bos, k=0.0).fit(IDS)
    x, y = make_examples(IDS, 1, VOCAB.bos)
    model = NeuralBigram(VOCAB.size)
    for _ in range(2000):
        model.zero_grad()
        loss = F.cross_entropy(model(x[:, 0]), y)
        loss.backward()
        with torch.no_grad():
            model.W -= 5.0 * model.W.grad
    assert counted.nll(IDS) < loss.item() < counted.nll(IDS) + 0.01


def test_mlp_parameter_count():
    model = MLPLanguageModel(65, context=6, embed_dim=24, hidden=256)
    assert sum(p.numel() for p in model.parameters()) == 66 * 24 + (6 * 24 * 256 + 256) + (256 * 65 + 65)


def test_mlp_learns_and_sampling_is_repeatable():
    torch.manual_seed(0)
    model = MLPLanguageModel(VOCAB.size, context=3, embed_dim=8, hidden=32)
    x, y = make_examples(IDS, 3, VOCAB.bos)
    before = losses(model, x, y).mean().item()
    train_mlp(model, x, y, steps=200, batch_size=32)
    assert losses(model, x, y).mean().item() < before / 2
    first = sample(model, IDS[:3], 20, VOCAB.bos, seed=1)
    assert first == sample(model, IDS[:3], 20, VOCAB.bos, seed=1)
    assert len(first) == 20


@pytest.mark.parametrize("weight", [1, 12])
def test_interpolated_model_is_a_distribution_even_for_new_contexts(weight):
    model = InterpolatedNGram(3, VOCAB.size, VOCAB.bos, weight).fit(IDS)
    for context in [(IDS[0], IDS[1]), (0, 0), (VOCAB.bos, VOCAB.bos)]:
        assert np.isclose(sum(model.prob(context, c) for c in range(VOCAB.size)), 1.0)
