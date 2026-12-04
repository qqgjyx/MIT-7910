"""The measurement behind Top-1 damping (measure/top1_diag.py) and its bundle (scripts/top1_bundle.py)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from optsplit import train
from optsplit.analysis.io import Run
from optsplit.config import load_config, save_config
from optsplit.measure import top1_diag
from optsplit.models import build_model

CODE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('top1_bundle', CODE / 'scripts' / 'top1_bundle.py')
top1_bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(top1_bundle)

TINY = ['model.n_layer=2', 'model.n_embd=16', 'model.n_head=2', 'model.block_size=8']


def tiny(seed=0):
    """A tiny GPT, a Nesterov momentum per hidden matrix and two batches."""
    torch.manual_seed(seed)
    model = build_model(load_config(None, TINY), vocab_size=11)
    names, mats = top1_diag.hidden_matrices(model)
    momentum = {n: torch.randn_like(W) for n, W in zip(names, mats)}
    tok = torch.randint(0, 11, (2, 4, 9))
    return model, momentum, [(t[:, :-1], t[:, 1:]) for t in tok]


class Quadratic(torch.nn.Module):
    """loss = 0.5 w^T A w - b^T w over two matrices (w: both, flattened), A positive definite."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        rand = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)
        self.fc0, self.fc1 = torch.nn.Parameter(rand(3, 4)), torch.nn.Parameter(rand(4, 2))
        R = rand(20, 20)
        self.A, self.b = R @ R.T / 20 + torch.eye(20, dtype=torch.float64), rand(20)

    def loss(self, x, y):
        w = torch.cat([self.fc0.reshape(-1), self.fc1.reshape(-1)])
        return 0.5 * w @ (self.A @ w) - self.b @ w


def test_parts_sum_to_the_step():
    model, momentum, _ = tiny()
    names, mats = top1_diag.hidden_matrices(model)
    v = top1_diag.directions(model, momentum, lr=0.01)
    assert len(names) == 12 and all(len(v[k]) == 12 for k in ('full', 'd1', 'd2', 'rest'))
    for l, n in enumerate(names):
        full, d1, d2, rest = (v[k][l] for k in ('full', 'd1', 'd2', 'rest'))
        assert full.shape == mats[l].shape and torch.allclose(d1 + rest, full, atol=1e-7)
        U, S, Vh = torch.linalg.svd(momentum[n])
        D1 = torch.outer(U[:, 0], Vh[0])
        assert torch.linalg.matrix_rank(d1, rtol=1e-4) == 1 and torch.allclose(d1, (full * D1).sum() * D1, atol=1e-6)
        assert abs((rest * D1).sum().item()) < 1e-6 and abs((d2 * d1).sum().item()) < 1e-8
        # Muon's step: singular values near lr (times the shape factor), singular vectors those of the momentum
        scale = 0.01 * max(1, full.size(0) / full.size(1)) ** 0.5
        s = torch.linalg.svdvals(full) / scale
        assert 0.3 < s.min() and s.max() < 1.3
        assert (full * momentum[n]).sum() < 0
    damp = top1_diag.damped(v['full'], v['d1'], 0.5)
    for w, full, d1 in zip(damp, v['full'], v['d1']):
        assert w.norm().item() == pytest.approx(full.norm().item(), rel=1e-6)
        c = full.norm() / (full - 0.5 * d1).norm()
        assert (w * d1).sum().item() == pytest.approx(0.5 * c.item() * (d1 * d1).sum().item(), rel=1e-4)


def test_tstar_on_a_quadratic_is_the_optimum():
    model = Quadratic()
    g = torch.Generator().manual_seed(1)
    d = [torch.randn(3, 4, generator=g, dtype=torch.float64), torch.randn(4, 2, generator=g, dtype=torch.float64)]
    r = top1_diag.joint_tstar(model, dict(d=d), [(None, None)] * 2, block=('d',))['d']
    w = torch.cat([model.fc0.detach().reshape(-1), model.fc1.detach().reshape(-1)])
    dv, grad = torch.cat([t.reshape(-1) for t in d]), model.A @ w - model.b
    best = (-(grad @ dv) / (dv @ model.A @ dv)).item()
    assert r['tstar'] == pytest.approx(best, rel=1e-10)
    assert r['G'] == pytest.approx(-(grad @ dv).item(), rel=1e-10)
    assert r['C'] == pytest.approx(0.5 * (dv @ model.A @ dv).item(), rel=1e-10)
    blocks = 0.5 * (dv[:12] @ model.A[:12, :12] @ dv[:12] + dv[12:] @ model.A[12:, 12:] @ dv[12:]).item()
    assert r['C_block'] == pytest.approx(blocks, rel=1e-10)
    assert top1_diag.cross_share(r) == pytest.approx(1 - blocks / r['C'], rel=1e-9)
    assert abs(top1_diag.cross_share(r)) > 1e-3
    # the measured loss is lowest at t*: the change there is -G^2 / (4 C), and one_step_change restores the weights
    steps = {t: [t * u for u in d] for t in (best, 0.9 * best, 1.1 * best)}
    L0, change = top1_diag.one_step_change(model, steps, [(None, None)])
    assert L0 == pytest.approx(model.loss(None, None).item(), rel=1e-12)
    assert change[best] == pytest.approx(-r['G'] ** 2 / (4 * r['C']), rel=1e-9)
    assert change[best] < min(change[0.9 * best], change[1.1 * best])
    assert torch.equal(torch.cat([model.fc0.detach().reshape(-1), model.fc1.detach().reshape(-1)]), w)


def test_one_matrix_has_no_cross_share():
    model, momentum, batches = tiny()
    v = top1_diag.directions(model, momentum, lr=0.01)
    one = [d if l == 5 else torch.zeros_like(d) for l, d in enumerate(v['d1'])]
    r = top1_diag.joint_tstar(model, dict(one=one, d1=v['d1']), batches, block=('one', 'd1'))
    assert r['one']['C_block'] == pytest.approx(r['one']['C'], rel=1e-4)
    assert abs(top1_diag.cross_share(r['one'])) < 1e-4
    assert r['one']['tstar'] == top1_diag.tstar(r['one']['G'], r['one']['C'])
    assert abs(top1_diag.cross_share(r['d1'])) > 1e-3  # all matrices together: the cross terms are there


def test_joint_tstar_matches_the_measured_loss():
    """For a small step the quadratic model -t G + t^2 C is the measured change of the loss."""
    model, momentum, batches = tiny()
    v = top1_diag.directions(model, momentum, lr=1e-3)
    r = top1_diag.joint_tstar(model, v, batches, block=())
    model.double()
    steps = {k: [d.double() for d in v[k]] for k in ('full', 'd1', 'rest')}
    _, change = top1_diag.one_step_change(model, steps, batches)
    for k in steps:
        assert change[k] == pytest.approx(-r[k]['G'] + r[k]['C'], rel=2e-2, abs=1e-9)


def test_pooled_tstar():
    records = [dict(G=dict(d1=1.0, rest=2.0), C=dict(d1=0.5, rest=4.0)),
               dict(G=dict(d1=3.0, rest=-1.0), C=dict(d1=2.0, rest=1.0))]
    assert top1_diag.pooled_tstar(records, 'd1') == pytest.approx(4.0 / (2 * 2.5))
    assert top1_diag.pooled_tstar(records, 'rest') == pytest.approx(1.0 / (2 * 5.0))
    assert top1_diag.pooled_tstar(records[:1], 'd1') == top1_diag.tstar(1.0, 0.5) == 1.0
    assert top1_diag.tstar(1.0, -1.0) == float('inf')


def test_curvature_along():
    model = Quadratic()
    M = {'fc0': torch.randn(3, 4, dtype=torch.float64), 'fc1': torch.randn(4, 2, dtype=torch.float64)}
    rows = top1_diag.curvature_along(model, M, (None, None), js=(1, 2, 50), n_random=2)
    assert [r['name'] for r in rows] == ['fc0', 'fc1'] and rows[0]['js'] == [1, 2, 1] and rows[1]['js'] == [1, 2, 1]
    U, S, Vh = torch.linalg.svd(M['fc1'].float(), full_matrices=False)
    for j, q in zip(rows[1]['js'], rows[1]['q']):
        D = torch.outer(U[:, j - 1], Vh[j - 1]).double().reshape(-1)
        D = D / D.norm()
        assert q == pytest.approx((D @ model.A[12:, 12:] @ D).item(), rel=1e-6)
    lo, hi = torch.linalg.eigvalsh(model.A[12:, 12:])[[0, -1]].tolist()
    assert lo <= rows[1]['q_rand'] <= hi and rows[1]['s1_share'] == pytest.approx((S[0] ** 2 / (S ** 2).sum()).item())
    only = top1_diag.curvature_along(model, M, (None, None), names=['fc1'], js=(1, 2, 50), n_random=2)
    assert only[0]['q'] == rows[1]['q'] and only[0]['q_rand'] != rows[1]['q_rand']  # other random draws
    model, momentum, batches = tiny()
    rows = top1_diag.curvature_along(model, momentum, batches[0], names=list(momentum)[3:5], js=(1, 2))
    assert [r['name'] for r in rows] == list(momentum)[3:5] and all(len(r['q']) == 3 for r in rows)


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """A tiny Muon run written by optsplit.train itself (ckpt/ and opt/ at every step), and its Run."""
    monkeypatch.setenv('OPTSPLIT_ROOT', str(tmp_path))
    d = tmp_path / 'data' / 'shakespeare_char'
    d.mkdir(parents=True)
    for split in ('train', 'val'):
        np.random.default_rng(0).integers(0, 11, 5000).astype(np.uint16).tofile(d / f'{split}.bin')
    (d / 'meta.json').write_text(json.dumps({'vocab_size': 11, 'itos': list('abcdefghijk')}))
    cfg = load_config(None, [*TINY, 'suite=t', 'name=muon_ce_d7', 'optimizer=muon', 'train.data_seed=7',
                             'train.max_steps=5', 'train.batch_size=4', 'probe.n_seqs=4', 'probe.train_seqs=4',
                             'log.ckpt_steps={every: 1}', 'log.ckpt_optimizer=true', 'measure.hessian=false',
                             'measure.delta_loss=false', 'measure.hessian_batch=4', 'schedule.warmup_steps=2'])
    save_config(cfg, tmp_path / 'cfg.yaml')
    assert train.main([str(tmp_path / 'cfg.yaml')]) == 0
    return Run(tmp_path / 'runs' / 't' / 'muon_ce_d7')


def legacy_json(rec):
    """A checkpoint_record in the schema of the recorded overshoot_joint_*.json files."""
    return dict(lr=rec['lr'], meas_loss=rec['meas_loss'], G=rec['G'], C=rec['C'], C_d1_blockdiag=rec['C_d1_block'],
                exact={k: {'0.5': 0.0, '1.0': rec[f'exact_{k}']} for k in ('full', 'damp')})


def test_bundle_round_trip(fake_run, tmp_path, capsys):
    step, device = 3, torch.device('cpu')
    model, momentum, batches, rec = top1_bundle.measure(fake_run, step, device)
    # the rebuilt momentum gives the step the run took: checkpoint 4 minus checkpoint 3
    ck = {s: torch.load(fake_run.path / 'ckpt' / f'{s:07d}.pt')['model'] for s in (step, step + 1)}
    full = top1_diag.directions(model, momentum, rec['lr'])['full']
    for n, v in zip(momentum, full):
        assert torch.allclose(ck[step + 1][n] - ck[step][n], v, atol=1e-7) and v.abs().max() > 1e-4
        assert torch.equal(dict(model.named_parameters())[n].detach(), ck[step][n])  # the measurement moved nothing

    records = tmp_path / 'records'
    records.mkdir()
    other = dict(legacy_json(rec), meas_loss=9.0)
    (records / 'overshoot_joint_muon_ce_d7_c0.json').write_text(json.dumps({str(step): legacy_json(rec), '1': other}))
    (records / 'overshoot_joint_muon_ce_d70.json').write_text(json.dumps({str(step): other}))  # another seed
    out = tmp_path / 'bundle.pt'
    top1_bundle.main([str(fake_run.path), str(step), str(out), '--records', str(records)])
    printed = capsys.readouterr().out
    assert 'sha256' in printed and 'cross-matrix share' in printed

    b = torch.load(out, map_location='cpu', weights_only=True)
    assert set(b) == {'model', 'model_config', 'loss', 'momentum', 'lr', 'meas_x', 'meas_y', 'records', 'measured',
                      'meta'}
    assert set(b['meta']) == {'run', 'step', 'seed', 'torch', 'device', 'date'} and b['meta']['run'] == 't/muon_ce_d7'
    assert str(tmp_path) not in printed and not out.with_suffix('.tmp').exists()
    assert [(r['seed'], r['step']) for r in b['records']] == [(7, 1), (7, 3), (70, 3)]
    assert b['records'][1]['G'] == rec['G'] and b['records'][1]['exact_damp'] == rec['exact_damp']
    assert b['measured']['step'] == step and b['measured']['C'] == pytest.approx(rec['C'], rel=1e-6)
    assert all(v.dtype == torch.float32 for v in [*b['model'].values(), *b['momentum'].values()])
    assert b['meas_x'].shape == b['meas_y'].shape == (4, 4, 8) and len(b['momentum']) == 12

    # the notebook's path: model and measurement rebuilt from the file alone
    rebuilt = top1_diag.load_model(b)
    again = top1_diag.checkpoint_record(rebuilt, b['momentum'], b['lr'], list(zip(b['meas_x'], b['meas_y'])))
    assert again['meas_loss'] == pytest.approx(rec['meas_loss'], rel=1e-6)
    for q in ('G', 'C'):
        assert again[q] == pytest.approx(rec[q], rel=1e-4)

    # a record that disagrees stops the build, and so does a missing one
    bad = legacy_json(rec)
    bad['C'] = dict(bad['C'], rest=1.01 * bad['C']['rest'])
    (records / 'overshoot_joint_muon_ce_d7_c0.json').write_text(json.dumps({str(step): bad}))
    with pytest.raises(AssertionError, match=r'C\[rest\]'):
        top1_bundle.main([str(fake_run.path), str(step), str(tmp_path / 'bad.pt'), '--records', str(records)])
    with pytest.raises(AssertionError, match='no record'):
        top1_bundle.main([str(fake_run.path), '2', str(tmp_path / 'bad.pt'), '--records', str(records)])
    assert not (tmp_path / 'bad.pt').exists()
