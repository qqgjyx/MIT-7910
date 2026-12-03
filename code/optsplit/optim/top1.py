"""Top-1 Damped Muon: the update O of a hidden matrix is scaled by alpha along the top singular direction of its
Nesterov momentum M, then rescaled to its own Frobenius norm,

    O~ = O - (1 - alpha) q q^T O  if M has rows <= cols (q ~ u_1),  else  O~ = O - (1 - alpha) O q q^T  (q ~ v_1),
    O^ = O~ |O|_F / (|O~|_F + 1e-7).

q lives on the smaller side of M and is tracked by `iters` steps of power iteration on M M^T (or M^T M) per update,
warm-started from the previous update: per matrix with a QR, or batched over the matrices of one shape with a
normalization (the same q up to sign). Optimizer steps t <= start are plain Muon, with no tracking.

Muon group option `damp` (config: `optim.muon.damp`): None for plain Muon, or {alpha, start: 0, iters: 2,
batched: true}. Names in the exploration code: tilt_alpha -> alpha, tilt_from -> start, tilt_iters -> iters,
tilt_batch + tilt_norm -> batched. The arithmetic is kept as it was there (float32 on the update, the grouping of the
products, QR against normalization): the reference losses in configs/suites/ts10m_top1.yaml depend on it.
"""

import torch

DEFAULTS = dict(start=0, iters=2, batched=True)


def options(damp):
    """The `damp` option with its defaults, as a plain dict: it is saved with the param group, and torch.load does
    not accept a Config in a checkpoint."""
    if damp is None:
        return None
    assert 'alpha' in damp and set(damp) <= {'alpha', *DEFAULTS}, f'damp: {dict(damp)}'
    damp = {**DEFAULTS, **damp}
    assert damp['iters'] >= 1, 'damp.iters: the warm start is not normalized'
    return damp


def damp_exact(update, M, alpha):
    """The rule with the exact top direction of M (eigendecomposition). For tests."""
    M = M.float().view(len(M), -1)
    O = update.float()
    n0 = O.norm()
    if M.size(0) <= M.size(1):
        q = torch.linalg.eigh(M @ M.mT)[1][:, -1:]
        O = O - (1 - alpha) * (q @ (q.mT @ O))
    else:
        q = torch.linalg.eigh(M.mT @ M)[1][:, -1:]
        O = O - (1 - alpha) * ((O @ q) @ q.mT)
    return (O * (n0 / (O.norm() + 1e-7))).to(update.dtype)


def damp_tracked(update, M, q, alpha, iters=2):
    """The rule for one matrix, from the warm start q (d, 1), d the smaller side of M. Returns the update and q."""
    M = M.float().view(len(M), -1)
    left = M.size(0) <= M.size(1)
    for _ in range(iters):
        q = M @ (M.mT @ q) if left else M.mT @ (M @ q)
        q = torch.linalg.qr(q).Q
    O = update.float()
    n0 = O.norm()
    O = O - (1 - alpha) * (q @ (q.mT @ O)) if left else O - (1 - alpha) * ((O @ q) @ q.mT)
    return (O * (n0 / (O.norm() + 1e-7))).to(update.dtype), q


def damp_batched(updates, Ms, Q, alpha, iters=2):
    """damp_tracked for a list of same-shape matrices at once (torch.bmm), with Q (B, d, 1) the stacked warm starts and
    each q scaled to unit length instead of the QR. Returns the updates (tuple) and Q."""
    M = torch.stack(Ms).float().flatten(2)
    left = M.size(1) <= M.size(2)
    for _ in range(iters):
        Q = torch.bmm(M, torch.bmm(M.mT, Q)) if left else torch.bmm(M.mT, torch.bmm(M, Q))
        Q = Q / Q.norm(dim=1, keepdim=True)
    O = torch.stack(updates).float()
    n0 = O.norm(dim=(1, 2), keepdim=True)
    O = O - (1 - alpha) * (torch.bmm(Q, torch.bmm(Q.mT, O)) if left else torch.bmm(torch.bmm(O, Q), Q.mT))
    O = O * (n0 / (O.norm(dim=(1, 2), keepdim=True) + 1e-7))
    return O.to(updates[0].dtype).unbind(0), Q


def init_q(p):
    """Warm start of q for the parameter p: one seeded Gaussian vector per shape, not normalized."""
    g = torch.Generator(device=p.device).manual_seed(12345)
    return torch.randn(min(p.view(len(p), -1).shape), 1, device=p.device, generator=g)


def active(group) -> bool:
    """Count one optimizer step of a Muon group that has `damp` set, and say whether this step is damped. The count
    `damp_t` is kept in the group, so it is saved and loaded with the optimizer state."""
    d = group.get('damp')
    if d is None:
        return False
    group['damp_t'] = group.get('damp_t', 0) + 1
    return group['damp_t'] > d['start']


def damp_group(opt, group, updates) -> list:
    """The damped updates of a Muon group from its Muon updates (one per parameter, in order), after muon_update has
    advanced the momentum buffers. q is kept in `opt.state[p]['q']`."""
    d, ps = group['damp'], group['params']
    state = [opt.state[p] for p in ps]
    for p, s in zip(ps, state):
        if 'q' not in s:
            s['q'] = init_q(p)
    nesterov = lambda i: ps[i].grad.lerp(state[i]['momentum_buffer'], group['momentum'])  # as in muon_update
    out = list(updates)
    if not d['batched']:
        for i, s in enumerate(state):
            out[i], s['q'] = damp_tracked(updates[i], nesterov(i), s['q'], d['alpha'], d['iters'])
        return out
    shapes = {}
    for i, p in enumerate(ps):
        shapes.setdefault(tuple(p.shape), []).append(i)
    for idx in shapes.values():
        Q = torch.stack([state[i]['q'] for i in idx])
        new, Q = damp_batched([updates[i] for i in idx], [nesterov(i) for i in idx], Q, d['alpha'], d['iters'])
        for j, i in enumerate(idx):
            out[i], state[i]['q'] = new[j], Q[j]
    return out
