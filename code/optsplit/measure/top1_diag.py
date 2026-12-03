"""The measurement behind Top-1 damping, at one checkpoint of a Muon run (used by scripts/top1_bundle.py and by
section 9 of the Colab notebook).

Muon's step of a hidden matrix is v = -lr NS(M), with M its Nesterov momentum on the next training batch. By an exact
SVD of M, v is split into its part along D_1 = u_1 v_1^T, its part along D_2, and the rest (v minus the D_1 part). A
direction d is one tensor per hidden matrix, all matrices moved together. On the mean loss L of the measurement
batches (float32, exact Hessian-vector products over the hidden matrices):

    G = -<grad L, d>,   C = 0.5 <d, Hess L d>,   t* = G / (2 C): the best multiple of d under the quadratic model.

C_block is the same sum with each matrix taken alone (the block-diagonal Hessian); 1 - C_block / C is the share of
the curvature that comes from pairs of different matrices. Directions are dicts {name: list of tensors}, the lists in
the order of `hidden_matrices`; momenta are dicts {parameter name: M}.
"""

import torch

from ..models import GPT, GPTConfig, double_backward_ok, muon_params
from ..optim.muon import zeropower_via_newtonschulz5
from .hessian import HVP, flat, split


def hidden_matrices(model):
    """(names, parameters) of the matrices Muon updates, in model order."""
    named = dict(model.named_parameters())
    names = muon_params(model)[0]
    return names, [named[n] for n in names]


def load_model(bundle, device='cpu'):
    """The GPT of a bundle written by scripts/top1_bundle.py, with its weights, on `device`."""
    model = GPT(GPTConfig(**bundle['model_config']))
    model.loss_kind = bundle['loss']
    model.load_state_dict(bundle['model'])
    return model.to(device)


def directions(model, momentum, lr):
    """Muon's step of every hidden matrix from its Nesterov momentum, and the parts of the step: `full`, `d1`, `d2`
    (its components along D_1 and D_2) and `rest` = full - d1. Newton-Schulz (bfloat16) and the SVD run on the CPU
    when the device is mps, which has neither."""
    names, mats = hidden_matrices(model)
    out = dict(full=[], d1=[], d2=[], rest=[])
    for n, W in zip(names, mats):
        M = momentum[n].float()
        M = M.cpu() if M.device.type == 'mps' else M
        O = zeropower_via_newtonschulz5(M, steps=5)
        O *= max(1, M.size(0) / M.size(1)) ** 0.5  # as in muon_update
        v = -lr * O.float()
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        D1, D2 = torch.outer(U[:, 0], Vh[0]), torch.outer(U[:, 1], Vh[1])
        p1, p2 = (v * D1).sum() * D1, (v * D2).sum() * D2
        for k, t in dict(full=v, d1=p1, d2=p2, rest=v - p1).items():
            out[k].append(t.to(W.device))
    return out


def damped(full, d1, alpha=0.5):
    """The step with its D_1 parts scaled by alpha and each matrix rescaled to the norm of its step."""
    out = []
    for v, p1 in zip(full, d1):
        w = v - (1 - alpha) * p1
        out.append(w * (v.norm() / w.norm()))
    return out


def tstar(G, C):
    return G / (2 * C) if C > 0 else float('inf')


def joint_tstar(model, vecs, batches, block=('d1',)):
    """{name: dict(G, C, tstar)} for the directions in `vecs` on the mean loss of `batches`, with the full Hessian
    over the hidden matrices. For the names in `block` also C_block, from one more product per matrix and batch."""
    mats = hidden_matrices(model)[1]
    G, C, B = {k: 0.0 for k in vecs}, {k: 0.0 for k in vecs}, {k: 0.0 for k in block}
    with double_backward_ok():
        for x, y in batches:
            hvp = HVP(model, x, y, mats)
            for k, v in vecs.items():
                G[k] += -sum((g.detach() * d).sum().item() for g, d in zip(hvp.grads, v)) / len(batches)
                Hv = split(hvp(flat(v)), mats)
                C[k] += 0.5 * sum((h * d).sum().item() for h, d in zip(Hv, v)) / len(batches)
            for k in block:
                for l, d in enumerate(vecs[k]):
                    e = [torch.zeros_like(m) for m in mats]
                    e[l] = d
                    B[k] += 0.5 * (split(hvp(flat(e)), mats)[l] * d).sum().item() / len(batches)
            del hvp
    out = {k: dict(G=G[k], C=C[k], tstar=tstar(G[k], C[k])) for k in vecs}
    for k in block:
        out[k]['C_block'] = B[k]
    return out


def cross_share(r):
    """Share of a direction's curvature that comes from pairs of different matrices (r: an entry of joint_tstar)."""
    return 1 - r['C_block'] / r['C']


def pooled_tstar(records, name):
    """t* of the summed quadratic models of `records` (dicts with G[name] and C[name]): sum G / (2 sum C)."""
    return tstar(sum(r['G'][name] for r in records), sum(r['C'][name] for r in records))


@torch.no_grad()
def one_step_change(model, steps, batches):
    """(L, {name: change}): the mean loss L of `batches` at the current weights and its measured change after each
    step in `steps` ({name: list of per-matrix tensors}), each taken from the current weights. Weights are restored."""
    mats = hidden_matrices(model)[1]
    W0 = [W.detach().clone() for W in mats]

    def loss():
        return sum(model.loss(x, y).item() for x, y in batches) / len(batches)

    def move(v):
        for W, w0, d in zip(mats, W0, v):
            W.copy_(w0 if d is None else w0 + d)

    L0, out = loss(), {}
    for k, v in steps.items():
        move(v)
        out[k] = loss() - L0
    move([None] * len(mats))
    return L0, out


def checkpoint_record(model, momentum, lr, batches, alpha=0.5):
    """The joint measurement at one checkpoint: G and C of the step (`full`), its `d1`, `d2` and `rest` parts and
    the step damped at `alpha` (`damp`); C_d1_block; the loss on `batches` and its measured change after the full and
    the damped step."""
    vecs = directions(model, momentum, lr)
    vecs['damp'] = damped(vecs['full'], vecs['d1'], alpha)
    r = joint_tstar(model, vecs, batches, block=('d1',))
    L0, exact = one_step_change(model, dict(full=vecs['full'], damp=vecs['damp']), batches)
    return dict(lr=lr, meas_loss=L0, G={k: r[k]['G'] for k in vecs}, C={k: r[k]['C'] for k in vecs},
                C_d1_block=r['d1']['C_block'], exact_full=exact['full'], exact_damp=exact['damp'])


def curvature_along(model, momentum, batch, names=None, js=(1, 2, 3, 5, 10, 50), n_random=3, seed=0):
    """Per hidden matrix (all of them, or `names`): the curvature <D, H D> of the loss on `batch` along the unit
    rank-one direction D = u_j v_j^T of its momentum, placed in that matrix only, for j in `js` and the middle
    index (`q`), and its mean over `n_random` random unit rank-one directions (`q_rand`). `s1_share` is
    s_1^2 / sum_j s_j^2. Costs len(js) + 1 + n_random products per matrix."""
    all_names, mats = hidden_matrices(model)
    gen = torch.Generator().manual_seed(seed)
    rows = []
    with double_backward_ok():
        hvp = HVP(model, *batch, mats)
        for n in all_names if names is None else names:
            l = all_names.index(n)
            M = momentum[n].float()
            U, S, Vh = torch.linalg.svd(M.cpu() if M.device.type == 'mps' else M, full_matrices=False)
            idx = [j for j in js if j <= len(S)] + [len(S) // 2]

            def q(D):
                D = (D / D.norm()).to(mats[l].device)
                v = [torch.zeros_like(m) for m in mats]
                v[l] = D
                return (split(hvp(flat(v)), mats)[l] * D).sum().item()
            qs = [q(torch.outer(U[:, j - 1], Vh[j - 1])) for j in idx]
            qr = sum(q(torch.outer(torch.randn(M.shape[0], generator=gen), torch.randn(M.shape[1], generator=gen)))
                     for _ in range(n_random)) / n_random
            rows.append(dict(name=n, js=idx, q=qs, q_rand=qr, s1_share=(S[0] ** 2 / (S ** 2).sum()).item()))
        del hvp
    return rows
