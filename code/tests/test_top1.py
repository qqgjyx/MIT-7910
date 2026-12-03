"""Top-1 damping of Muon (optim/top1.py, the `damp` option of optim.muon)."""

import io

import pytest
import torch

from optsplit.config import load_config
from optsplit.models import build_model
from optsplit.optim import build_optimizer, load_optimizer_state, set_lr, top1
from optsplit.optim.muon import SingleDeviceMuonWithAuxAdam

TINY = ['model.n_layer=2', 'model.n_embd=16', 'model.n_head=2', 'model.block_size=8']
SHAPES = [(16, 48), (48, 16), (32, 32)]


def build(*damp):
    cfg = load_config(None, [*TINY, 'optimizer=muon', *(f'optim.muon.damp.{o}' for o in damp)])
    torch.manual_seed(0)
    model = build_model(cfg, vocab_size=11)
    return model, build_optimizer('muon', model, cfg)


def train(model, opt, steps, first=0):
    """Steps first, ..., first + steps - 1 (the batch depends on the step only)."""
    for step in range(first, first + steps):
        x = torch.randint(0, 11, (4, 8), generator=torch.Generator().manual_seed(step))
        model.loss(x, x.roll(-1, 1)).backward()
        set_lr(opt, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    return model


def same(a, b):
    return all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def factors(shape, seed=0):
    """U, S, V of a matrix with singular values 2, 1, 0.9, 0.81, ..."""
    gen = torch.Generator().manual_seed(seed)
    n = min(shape)
    U = torch.linalg.qr(torch.randn(shape[0], n, generator=gen)).Q
    V = torch.linalg.qr(torch.randn(shape[1], n, generator=gen)).Q
    return U, torch.cat([torch.tensor([2.0]), 0.9 ** torch.arange(n - 1)]), V


def cosine(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return (torch.dot(a, b) / (a.norm() * b.norm())).item()


@pytest.mark.parametrize('batched', ['true', 'false'])
def test_alpha_one_is_muon(batched):
    assert same(train(*build(), 6), train(*build('alpha=1.0', f'batched={batched}'), 6))


@pytest.mark.parametrize('shape', SHAPES)
def test_norm_is_kept(shape):
    gen = torch.Generator().manual_seed(0)
    O, M = torch.randn(shape, generator=gen), torch.randn(shape, generator=gen)
    q = top1.init_q(O)
    outs = [top1.damp_exact(O, M, 0.5), top1.damp_tracked(O, M, q, 0.5)[0],
            *top1.damp_batched([O, 2 * O], [M, M], torch.stack([q, q]), 0.5)[0]]
    for out, scale in zip(outs, (1, 1, 1, 2)):
        assert not torch.allclose(out, scale * O, atol=1e-3)
        assert out.double().norm().item() == pytest.approx(scale * O.double().norm().item(), rel=1e-6)


@pytest.mark.parametrize('shape', SHAPES)
def test_exact_scales_the_top_direction_only(shape):
    U, S, V = factors(shape)
    n, alpha = min(shape), 0.25
    O = max(1, shape[0] / shape[1]) ** 0.5 * U @ V.T  # an exact Muon update, with its shape factor
    D = U.T @ top1.damp_exact(O, (U * S) @ V.T, alpha) @ V
    c = O.norm().item() / (n - 1 + alpha ** 2) ** 0.5
    assert torch.allclose(D, c * torch.diag(torch.tensor([alpha] + [1.0] * (n - 1))), atol=1e-5)


@pytest.mark.parametrize('batched', [True, False])
@pytest.mark.parametrize('shape', SHAPES)
def test_tracked_direction_converges(shape, batched):
    U, S, V = factors(shape)
    p = torch.nn.Parameter(torch.zeros(shape))
    opt = SingleDeviceMuonWithAuxAdam([dict(params=[p], use_muon=True, damp=dict(alpha=0.5, batched=batched))])
    for _ in range(10):
        p.grad = (U * S) @ V.T  # a constant gradient: the Nesterov momentum is a multiple of it
        opt.step()
    assert abs(cosine(opt.state[p]['q'], (U if shape[0] <= shape[1] else V)[:, 0])) >= 1 - 1e-6


def test_batched_is_per_matrix():
    shapes = [(32, 32)] * 3 + [(48, 16)] * 2 + [(16, 48)] * 2 + [(8, 4, 3, 3)] * 2  # the last: conv filters

    def updates(batched):
        torch.manual_seed(1)
        ps = [torch.nn.Parameter(torch.randn(s) * 0.05) for s in shapes]
        opt = SingleDeviceMuonWithAuxAdam([dict(params=ps, use_muon=True, lr=0.01,
                                                damp=dict(alpha=0.5, batched=batched))])
        gen, out = torch.Generator().manual_seed(2), []
        randn = lambda *size: torch.randn(*size, generator=gen)
        # a dominant direction in each matrix's gradients (rank one)
        tops = [0.02 * (randn(len(p), 1) @ randn(1, p[0].numel())).view(p.shape) for p in ps]
        for _ in range(30):
            for p, top in zip(ps, tops):
                p.grad = randn(p.shape) * 0.01 + top
            before = [p.detach().clone() for p in ps]
            opt.step()
            out += [b - p.detach() for b, p in zip(before, ps)]
        return out

    assert all(1 - cosine(a, b) <= 1e-6 for a, b in zip(updates(True), updates(False)))


@pytest.mark.parametrize('batched', ['true', 'false'])
def test_start(batched):
    (plain, opt0), (model, opt) = build(), build('alpha=0.5', 'start=4', f'batched={batched}')
    tracked = lambda: sum('q' in s for s in opt.state.values())
    train(plain, opt0, 4), train(model, opt, 4)
    assert same(plain, model) and tracked() == 0
    train(plain, opt0, 1, first=4), train(model, opt, 1, first=4)  # the fifth step is the first damped one
    assert not same(plain, model) and tracked() == len(opt.param_groups[0]['params'])


@pytest.mark.parametrize('batched', ['true', 'false'])
@pytest.mark.parametrize('saved', [1, 4])  # before and after the first damped step
def test_resume(batched, saved):
    damp = ['alpha=0.5', 'start=2', f'batched={batched}']
    whole = train(*build(*damp), 7)
    model, opt = build(*damp)
    train(model, opt, saved)
    f = io.BytesIO()
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict()), f)  # as train.py's latest.pt
    model, opt = build(*damp)
    ck = torch.load(io.BytesIO(f.getvalue()))
    model.load_state_dict(ck['model'])
    load_optimizer_state(opt, ck['optimizer'])
    assert same(whole, train(model, opt, 7 - saved, first=saved))
    assert not same(whole, train(*build(), 7))


def test_option_reaches_the_optimizer():
    assert build()[1].param_groups[0]['damp'] is None
    opt = build('alpha=0.5', 'start=2000')[1]
    assert opt.param_groups[0]['damp'] == dict(alpha=0.5, start=2000, iters=2, batched=True)
    assert not same(train(*build(), 6), train(*build('alpha=0.5'), 6))
    with pytest.raises(AssertionError):
        build('alhpa=0.5')
