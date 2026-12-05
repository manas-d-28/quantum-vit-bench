"""Fast simulation of the circuits in qvb/circuits.py in plain PyTorch (complex64,
autograd gradients). Same gate lists as the TensorCircuit reference in
qvb/quantum.py; tools/test_circuits.py checks values and gradients against it.

How it is fast. Every circuit we train has the same two-part shape:
  1. a prefix of single-qubit gates only (data loading, then the first trainable
     rotations): the state stays a product of n one-qubit states, so each qubit is a
     2-vector and the gates of all qubits are applied at once;
  2. a suffix that starts at the first CNOT and uses only trainable angles: it is the
     same 2^n x 2^n unitary U for every token, so it is built once per call.
The output state of a token is (product state) x U, one small matrix multiply.
Each builder is traced once into such a "plan"; one call then evaluates G circuits of
the same type at once (e.g. the query AND key circuits of all heads of a layer: G = 8),
which removes most of the per-call overhead. A circuit that does not fit this shape
raises an error when it is traced (none of ours do).
"""
import math

import torch
import torch.nn as nn

from . import circuits as C

_PERM = {}


def _cnot_perm(n, a, b):
    """Basis permutation of CNOT(control a, target b); qubit 0 is the most significant bit."""
    key = (n, a, b)
    if key not in _PERM:
        idx = torch.arange(2 ** n)
        ca, tb = 1 << (n - 1 - a), 1 << (n - 1 - b)
        _PERM[key] = torch.where(idx & ca != 0, idx ^ tb, idx)
    return _PERM[key]


def _rot(theta, kind):
    """Rx or Ry matrices for angles of any shape (...) -> (..., 2, 2) complex."""
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    z = torch.zeros_like(c)
    if kind == "rx":       # [[c, -i s], [-i s, c]]
        re = torch.stack([torch.stack([c, z], -1), torch.stack([z, c], -1)], -2)
        im = torch.stack([torch.stack([z, -s], -1), torch.stack([-s, z], -1)], -2)
    else:                  # ry: [[c, -s], [s, c]]
        re = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
        im = torch.zeros_like(re)
    return torch.complex(re, im)


_H = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64) / 2 ** 0.5


# ----------------------------------------------------------------------------
# Tracing: run a builder once with symbolic inputs to get its gate list.
# ----------------------------------------------------------------------------
class _Sym:
    def __init__(self, kind, size):
        self.kind, self.shape = kind, (size,)

    def __getitem__(self, i):
        return (self.kind, int(i))


class _Tracer:
    def __init__(self, n):
        self.n, self.gates = n, []

    def H(self, i):
        self.gates.append(("h", i, None))

    def rx(self, i, theta):
        self.gates.append(("rx", i, theta))

    def ry(self, i, theta):
        self.gates.append(("ry", i, theta))

    def cnot(self, a, b):
        self.gates.append(("cnot", (a, b), None))

    def expectation_ps(self, x=(), y=(), z=()):
        (kind, q), = [(k, v[0]) for k, v in (("x", x), ("y", y), ("z", z)) if v]
        return (kind, q)


class Plan:
    """A traced circuit: per-qubit prefix columns, shared-angle suffix, observables."""

    def __init__(self, name, n, d):
        self.name, self.n, self.d = name, n, d
        self.n_params = C.N_PARAMS[name](n)
        t = _Tracer(n)
        self.obs = getattr(C, name)(t, _Sym("x", d), _Sym("w", self.n_params), n)
        first_cnot = next((k for k, g in enumerate(t.gates) if g[0] == "cnot"), len(t.gates))
        prefix, self.suffix = t.gates[:first_cnot], t.gates[first_cnot:]
        if any(g[2] is not None and g[2][0] == "x" for g in self.suffix):
            raise ValueError(f"{name}: data-dependent gate after an entangling gate")
        per_q = [[g for g in prefix if g[1] == q] for q in range(n)]
        if len({len(p) for p in per_q}) != 1:
            raise ValueError(f"{name}: qubits have different numbers of prefix gates")
        # column k = the k-th gate of every qubit; all qubits must use the same gate type
        # and the same angle source (data x / weights w / none) in a column
        self.columns = []
        for k in range(len(per_q[0])):
            col = [p[k] for p in per_q]
            ops = {g[0] for g in col}
            srcs = {None if g[2] is None else g[2][0] for g in col}
            if len(ops) != 1 or len(srcs) != 1:
                raise ValueError(f"{name}: prefix column {k} mixes gate types")
            src = srcs.pop()
            idx = None if src is None else torch.tensor([g[2][1] for g in col])
            self.columns.append((ops.pop(), src, idx))

    def __call__(self, x, w):
        """x: (Gx, B, d) with Gx = 1 or G; w: (G, n_params) -> (G, B, n_obs) real."""
        n, D = self.n, 2 ** self.n
        G, dev = w.shape[0], w.device
        # 1. prefix: one 2-vector per qubit, shape (G or 1, B or 1, n, 2)
        v = torch.zeros(1, 1, n, 2, dtype=torch.complex64, device=dev)
        v[..., 0] = 1
        for op, src, idx in self.columns:
            if src is None:
                U = _H.to(dev)                                    # (2, 2)
            elif src == "x":
                U = _rot(x[..., idx.to(dev)], op)                 # (Gx, B, n, 2, 2)
            else:
                U = _rot(w[:, idx.to(dev)], op).unsqueeze(1)      # (G, 1, n, 2, 2)
            v = (U @ v.unsqueeze(-1)).squeeze(-1)
        psi = v[..., 0, :]
        for q in range(1, n):                                     # Kronecker product, qubit 0 first
            psi = (psi.unsqueeze(-1) * v[..., q, :].unsqueeze(-2)).flatten(-2)
        # 2. suffix: rows of S are U^T, built once for all tokens; psi_out = psi_in @ U^T
        if self.suffix:
            S = torch.eye(D, dtype=torch.complex64, device=dev).expand(G, D, D)
            for op, q, src in self.suffix:
                if op == "cnot":
                    S = S[..., _cnot_perm(n, *q).to(dev)]
                    continue
                s = S.reshape(G, D, 2 ** q, 2, 2 ** (n - 1 - q))
                if src is None:
                    S = torch.einsum("kj,gdljr->gdlkr", _H.to(dev), s).reshape(G, D, D)
                else:
                    U = _rot(w[:, src[1]], op)                    # (G, 2, 2)
                    S = torch.einsum("gkj,gdljr->gdlkr", U, s).reshape(G, D, D)
            psi = psi @ S                                         # (G, B, D)
        if psi.shape[0] == 1 and G > 1:
            psi = psi.expand(G, -1, -1)
        # 3. observables
        outs = []
        for kind, q in self.obs:
            s = psi.reshape(G, psi.shape[1], 2 ** q, 2, 2 ** (n - 1 - q))
            a0, a1 = s[..., 0, :], s[..., 1, :]
            if kind == "z":
                outs.append((a0.abs() ** 2 - a1.abs() ** 2).sum(dim=(-2, -1)))
            else:
                prod = (a0.conj() * a1).sum(dim=(-2, -1))         # <X> = 2Re(a0* a1), <Y> = 2Im
                outs.append(2 * (prod.real if kind == "x" else prod.imag))
        return torch.stack(outs, dim=-1)


_PLANS = {}


def plan(name, n, d):
    if (name, n, d) not in _PLANS:
        _PLANS[(name, n, d)] = Plan(name, n, d)
    return _PLANS[(name, n, d)]


def run(name, x, w, n):
    """One circuit on every row of x (B, d) with angles w (P,) -> (B, n_obs)."""
    return plan(name, n, x.shape[-1])(x.float().unsqueeze(0), w.unsqueeze(0))[0]


class FastQLayer(nn.Module):
    """Drop-in replacement for qvb.quantum.QLayer (same parameters, same init)."""

    def __init__(self, name, n_qubits):
        super().__init__()
        self.name, self.n = name, n_qubits
        self.w = nn.Parameter(torch.randn(C.N_PARAMS[name](n_qubits)) * C.init_std(name, n_qubits))

    def forward(self, x):
        return run(self.name, x, self.w, self.n)


class QuantumMultiHead(nn.Module):
    """All heads of one quantum attention layer (Unlu, Unlu-Ry or QSANN) in two circuit
    calls: one for the 2H query/key circuits, one for the H value circuits.
    Mathematically identical to attention._MultiHead with the per-head modules
    (checked in tools/test_circuits.py); wq, wk, wv hold one row of angles per head.

        score_ij = -(q_i - k_j)^2, divided by sqrt(d) if `scaled` (Unlu) and not (QSANN)
    """

    def __init__(self, qk_name, v_name, embed_dim, n_heads, n_qubits, scaled):
        super().__init__()
        self.H, self.d = n_heads, embed_dim // n_heads
        self.qk, self.v_name, self.n, self.scaled = qk_name, v_name, n_qubits, scaled
        p_qk, p_v = C.N_PARAMS[qk_name](n_qubits), C.N_PARAMS[v_name](n_qubits)
        s_qk, s_v = C.init_std(qk_name, n_qubits), C.init_std(v_name, n_qubits)
        self.wq = nn.Parameter(torch.randn(n_heads, p_qk) * s_qk)
        self.wk = nn.Parameter(torch.randn(n_heads, p_qk) * s_qk)
        self.wv = nn.Parameter(torch.randn(n_heads, p_v) * s_v)

    def forward(self, x):                                       # (B, T, E)
        b, t, _ = x.shape
        xh = x.reshape(b * t, self.H, self.d).permute(1, 0, 2).float()     # (H, B*T, d)
        qk = plan(self.qk, self.n, self.d)(xh.repeat(2, 1, 1), torch.cat([self.wq, self.wk]))
        q, k = qk[: self.H, :, 0], qk[self.H:, :, 0]                     # (H, B*T)
        v = plan(self.v_name, self.n, self.d)(xh, self.wv)                # (H, B*T, d)
        q = q.reshape(self.H, b, t, 1)
        k = k.reshape(self.H, b, t, 1)
        v = v.reshape(self.H, b, t, self.d).to(x.dtype)
        scores = -(q - k.transpose(-1, -2)) ** 2                          # (H, B, T, T)
        if self.scaled:
            scores = scores / math.sqrt(self.d)
        out = torch.softmax(scores, dim=-1) @ v                           # (H, B, T, d)
        return out.permute(1, 2, 0, 3).reshape(b, t, self.H * self.d)
