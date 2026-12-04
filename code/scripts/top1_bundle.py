"""One checkpoint of a Muon run as a single file for section 9 of the Colab notebook: weights, the Nesterov momentum
of the hidden matrices on the checkpoint's next training batch, the learning rate, the four measurement batches and
the recorded joint measurements of all checkpoints (overshoot_joint_muon_ce_*.json, one file per seed and chunk,
keyed by step). The joint measurement (optsplit/measure/top1_diag.py) is run here first and must agree with the
record of this seed and step, so the notebook starts from numbers that were reproduced on the cluster.

    python scripts/top1_bundle.py <run_dir> <step> <out.pt> [--records DIR] [--amp] [--rtol 1e-3]

<run_dir> is a path or a run id '<suite>/<name>' under $OPTSPLIT_ROOT/runs; the run needs log.ckpt_optimizer.
"""

import argparse
import dataclasses
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from optsplit.analysis.io import Run
from optsplit.data import build_data
from optsplit.measure import top1_diag
from optsplit.models import build_model
from optsplit.optim import build_optimizer, load_optimizer_state, lr_mult

RECORDS = '/n/netscratch/rongma_lab/Lab/juntang/optsplit/jobs/explore'
PARTS = ('d1', 'rest', 'd2', 'full', 'damp')
CHECKED = ('d1', 'rest', 'full')
RTOL = 1e-3


def load_records(directory):
    """The recorded checkpoints as plain dicts, sorted by (seed, step). The seed is the d<seed> of the file name;
    exact_full and exact_damp are the measured loss changes after the full step and after the step damped at 0.5."""
    out = {}
    for f in sorted(Path(directory).glob('overshoot_joint_muon_ce_*.json')):
        seed = int(re.search(r'_d(\d+)(?:_|$)', f.stem).group(1))
        for step, r in json.loads(f.read_text()).items():
            out[(seed, int(step))] = dict(
                seed=seed, step=int(step), lr=r['lr'], meas_loss=r['meas_loss'], G={k: r['G'][k] for k in PARTS},
                C={k: r['C'][k] for k in PARTS}, C_d1_block=r['C_d1_blockdiag'],
                exact_full=r['exact']['full']['1.0'], exact_damp=r['exact']['damp']['1.0'])
    return [out[k] for k in sorted(out)]


def measure(run, step, device, amp=False):
    """Model, Nesterov momentum {name: M}, measurement batches and the joint measurement at `step` of `run`."""
    cfg = run.cfg
    o = cfg.optim.muon
    assert cfg.optimizer == 'muon' and cfg.train.grad_clip <= 0 and o.weight_decay == 0
    assert o.get('orthogonalize', True) and o.get('sv_power') is None and o.get('damp') is None, 'not plain Muon'
    data = build_data(cfg, device)
    model = build_model(cfg, vocab_size=data.vocab_size, num_classes=None).to(device)
    model.load_state_dict(torch.load(run.path / 'ckpt' / f'{step:07d}.pt', map_location=device)['model'])
    opt = build_optimizer('muon', model, cfg)
    load_optimizer_state(opt, torch.load(run.path / 'opt' / f'{step:07d}.pt', map_location=device)['optimizer'])
    names, mats = top1_diag.hidden_matrices(model)
    batches = [data.fixed_batch('train', cfg.measure.hessian_batch, seed=s) for s in (1, 2, 3, 4)]

    x, y = data.get_batch(step)  # the training step from this checkpoint, as in train.py
    use_amp = (device.type == 'cuda' or amp) and cfg.train.dtype == 'bfloat16'  # train.py: on cuda only
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        model.loss(x, y).backward()
    momentum = {}
    for n, W in zip(names, mats):  # as in muon_update: the buffer after this step, then Nesterov
        buf = opt.state[W]['momentum_buffer'].lerp(W.grad, 1 - o.momentum)
        momentum[n] = W.grad.lerp(buf, o.momentum).float()
    opt.zero_grad(set_to_none=True)
    lr = o.lr * lr_mult(step, cfg)
    return model, momentum, batches, top1_diag.checkpoint_record(model, momentum, lr, batches)


def check(rec, record, rtol=RTOL):
    """G and C of D1, the rest and the full step against the record, relative `rtol`."""
    for k in CHECKED:
        for q in ('G', 'C'):
            a, b = rec[q][k], record[q][k]
            assert abs(a - b) <= rtol * abs(b), f'{q}[{k}]: measured {a:.8g}, recorded {b:.8g}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('run_dir')
    ap.add_argument('step', type=int)
    ap.add_argument('out')
    ap.add_argument('--records', default=RECORDS, help='directory with overshoot_joint_muon_ce_*.json')
    ap.add_argument('--amp', action='store_true', help='bfloat16 for the training gradient off cuda too: for a\n'
                    'run that trained on a GPU, built on a CPU')
    ap.add_argument('--rtol', type=float, default=RTOL, help='tolerance against the record (1e-3 holds on the\n'
                    'A100 the records were measured on; another device needs about 5e-3)')
    args = ap.parse_args(argv)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    p = Path(args.run_dir)
    run = Run(p.resolve() if p.exists() else args.run_dir)
    cfg, step = run.cfg, args.step
    seed = cfg.train.data_seed
    records = load_records(args.records)
    record = [r for r in records if (r['seed'], r['step']) == (seed, step)]
    assert record, f'no record for seed d{seed}, step {step} in {args.records}'
    model, momentum, batches, rec = measure(run, step, device, args.amp)
    check(rec, record[0], args.rtol)

    bundle = dict(
        model={k: (v.float() if v.is_floating_point() else v).cpu() for k, v in model.state_dict().items()},
        model_config=dataclasses.asdict(model.config), loss=model.loss_kind,
        momentum={n: M.cpu() for n, M in momentum.items()}, lr=rec['lr'],
        meas_x=torch.stack([x for x, _ in batches]).cpu(), meas_y=torch.stack([y for _, y in batches]).cpu(),
        records=records, measured=dict(seed=seed, step=step, **rec),
        meta=dict(run=f'{cfg.suite}/{cfg.name}', step=step, seed=seed, torch=str(torch.__version__),
                  device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
                  date=datetime.date.today().isoformat()))
    out = Path(args.out)
    tmp = out.with_suffix('.tmp')
    torch.save(bundle, tmp)
    torch.load(tmp, map_location='cpu', weights_only=True)  # the notebook loads it this way
    tmp.replace(out)

    t = {k: top1_diag.tstar(rec['G'][k], rec['C'][k]) for k in PARTS}
    print(f"{bundle['meta']['run']} step {step}: lr {rec['lr']:.6f}, measurement loss {rec['meas_loss']:.6f}, "
          f'G and C within {args.rtol:g} of the record')
    print(f'{"part":6s} {"G":>12s} {"C":>12s} {"t*":>7s}')
    for k in ('d1', 'rest', 'd2', 'full'):
        print(f"{k:6s} {rec['G'][k]:12.4e} {rec['C'][k]:12.4e} {t[k]:7.3f}")
    print(f"cross-matrix share of D1's curvature: {1 - rec['C_d1_block'] / rec['C']['d1']:.3f}")
    print(f"measured loss change: full step {rec['exact_full']:+.3e}, D1 halved (norm kept) {rec['exact_damp']:+.3e}")
    print(f'{out.name}: {out.stat().st_size / 1e6:.1f} MB, sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}')
    return bundle


if __name__ == '__main__':
    main()
