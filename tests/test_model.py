"""Checks that the implementation behaves the way the paper says it should."""

import math
import random

import torch

from atlas.model import (Config, MultiHeadAttention, PositionalEncoding, Transformer,
                         noam_lr, scaled_dot_product_attention, sinusoidal_table)
from atlas.tasks import TASKS


def test_attention_rows_sum_to_one():
    q, k, v = torch.randn(2, 4, 5, 8), torch.randn(2, 4, 7, 8), torch.randn(2, 4, 7, 8)
    out, w = scaled_dot_product_attention(q, k, v)
    assert out.shape == (2, 4, 5, 8)
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, 5), atol=1e-6)


def test_attention_matches_formula():
    q, k, v = torch.randn(1, 1, 3, 4), torch.randn(1, 1, 3, 4), torch.randn(1, 1, 3, 4)
    expected = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(4), -1) @ v
    out, _ = scaled_dot_product_attention(q, k, v)
    assert torch.allclose(out, expected, atol=1e-6)


def test_masked_positions_get_zero_weight():
    q, k, v = torch.randn(1, 1, 4, 8), torch.randn(1, 1, 4, 8), torch.randn(1, 1, 4, 8)
    mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))
    _, w = scaled_dot_product_attention(q, k, v, mask)
    assert torch.all(w[0, 0][~mask] == 0)


def test_multi_head_shapes():
    mha = MultiHeadAttention(d_model=32, n_heads=4, dropout=0.0)
    x = torch.randn(3, 6, 32)
    assert mha(x, x, x).shape == (3, 6, 32)
    assert mha.last_attn.shape == (3, 4, 6, 6)


def test_positional_encoding_formula():
    pe = sinusoidal_table(50, 16)
    pos, i = 7, 3
    assert math.isclose(pe[pos, 2 * i].item(), math.sin(pos / 10000 ** (2 * i / 16)), abs_tol=1e-5)
    assert math.isclose(pe[pos, 2 * i + 1].item(), math.cos(pos / 10000 ** (2 * i / 16)), abs_tol=1e-5)


def test_positional_encoding_is_not_trained():
    pe = PositionalEncoding(16)
    assert not any(p is pe.pe for p in pe.parameters())


def test_decoder_is_causal():
    """Changing a future decoder token must not change earlier outputs (the auto-regressive property)."""
    torch.manual_seed(0)
    model = Transformer(Config(vocab=12, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0)).eval()
    src = torch.randint(2, 12, (1, 6))
    tgt = torch.randint(2, 12, (1, 6))
    tgt2 = tgt.clone()
    tgt2[0, 4:] = (tgt2[0, 4:] + 1) % 10 + 2
    a, b = model(src, tgt), model(src, tgt2)
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-5)
    assert not torch.allclose(a[:, 4:], b[:, 4:], atol=1e-5)


def test_weights_are_tied():
    model = Transformer(Config(vocab=10, d_model=16, n_heads=2))
    assert model.out.weight is model.embed.weight


def test_lr_schedule_warms_up_then_decays():
    lrs = [noam_lr(s, 128, 400) for s in (1, 200, 400, 1600)]
    assert lrs[0] < lrs[1] < lrs[2] and lrs[3] < lrs[2]
    assert math.isclose(lrs[3] / lrs[2], 0.5, rel_tol=1e-6)   # 1/sqrt(step) decay: 4x steps -> half lr


def test_tasks_produce_correct_targets():
    rng = random.Random(0)
    for _ in range(20):
        s, t = TASKS["reverse"].sample(rng)
        assert t == s[::-1]
        s, t = TASKS["sort"].sample(rng)
        assert t == sorted(s)
        s, t = TASKS["add"].sample(rng)
        a, b = "".join(s).split("+")
        assert int("".join(t)[::-1]) == int(a) + int(b)   # sum is written right-to-left


def test_model_learns_copy_quickly():
    """End-to-end: a few hundred steps of training should beat chance by a wide margin."""
    from atlas.train import evaluate
    import torch.nn.functional as F

    torch.manual_seed(0)
    task, rng = TASKS["copy"], random.Random(0)
    model = Transformer(Config(vocab=task.vocab, d_model=64, n_heads=4, n_layers=2, d_ff=128))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(300):
        src, tgt_in, tgt = task.batch(64, rng)
        loss = F.cross_entropy(model(src, tgt_in).reshape(-1, task.vocab), tgt.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    tok, _ = evaluate(model, task, random.Random(1), n=200)
    assert tok > 0.5, tok
