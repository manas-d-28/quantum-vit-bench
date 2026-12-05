"""Fast batched statevector simulation of the circuits in qvb/circuits.py, in plain
PyTorch (complex64, autograd for the gradients). Same gate lists as the TensorCircuit
reference in qvb/quantum.py; tools/test_circuits.py checks that the two agree.

Why it is faster: the circuits are tiny (2-4 qubits, 16 amplitudes), so the cost of
the TensorCircuit path is mostly the round trip PyTorch -> JAX -> PyTorch on every
call. Here a whole batch of B rows is one (B, 2^n) tensor and each gate is one small
einsum, with no framework hop.
"""
import torch
import torch.nn as nn

from . import circuits as C

_H = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64) / 2 ** 0.5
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
    """Rx or Ry matrix for a scalar angle (2, 2) or a batch of angles (B, 2, 2)."""
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    z = torch.zeros_like(c)
    if kind == "rx":       # [[c, -i s], [-i s, c]]
        re = torch.stack([torch.stack([c, z], -1), torch.stack([z, c], -1)], -2)
        im = torch.stack([torch.stack([z, -s], -1), torch.stack([-s, z], -1)], -2)
    else:                  # ry: [[c, -s], [s, c]]
        re = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
        im = torch.zeros_like(re)
    return torch.complex(re, im)


class TorchCircuit:
    """Batched statevector with the subset of the tc.Circuit API that the builders use."""

    def __init__(self, n, batch, device=None):
        self.n, self.B = n, batch
        self.psi = torch.zeros(batch, 2 ** n, dtype=torch.complex64, device=device)
        self.psi[:, 0] = 1

    def _view(self, q):                       # (B, left, 2, right) view with qubit q in the middle
        return self.psi.reshape(self.B, 2 ** q, 2, 2 ** (self.n - 1 - q))

    def _apply(self, U, q):
        s = self._view(q)
        out = (torch.einsum("bkj,bljr->blkr", U, s) if U.dim() == 3
               else torch.einsum("kj,bljr->blkr", U, s))
        self.psi = out.reshape(self.B, -1)

    def H(self, i):
        self._apply(_H.to(self.psi.device), i)

    def rx(self, i, theta):
        self._apply(_rot(theta, "rx"), i)

    def ry(self, i, theta):
        self._apply(_rot(theta, "ry"), i)

    def cnot(self, a, b):
        self.psi = self.psi[:, _cnot_perm(self.n, a, b).to(self.psi.device)]

    def expectation_ps(self, x=(), y=(), z=()):
        (kind, q), = [(k, v[0]) for k, v in (("x", x), ("y", y), ("z", z)) if v]
        s = self._view(q)
        a0, a1 = s[:, :, 0, :], s[:, :, 1, :]
        if kind == "z":
            return (a0.abs() ** 2 - a1.abs() ** 2).sum(dim=(1, 2))
        prod = (a0.conj() * a1).sum(dim=(1, 2))    # <X> = 2 Re(a0* a1), <Y> = 2 Im(a0* a1)
        return 2 * (prod.real if kind == "x" else prod.imag)


def run(name, x, w, n):
    """Run circuit `name` on every row of x (B, d) with shared angles w; returns (B, outputs)."""
    c = TorchCircuit(n, x.shape[0], x.device)
    outs = getattr(C, name)(c, x.float().T, w, n)    # x.T[i] is feature i for the whole batch
    return torch.stack(outs, dim=-1)


class FastQLayer(nn.Module):
    """Drop-in replacement for qvb.quantum.QLayer (same parameters, same init)."""

    def __init__(self, name, n_qubits):
        super().__init__()
        self.name, self.n = name, n_qubits
        self.w = nn.Parameter(torch.randn(C.N_PARAMS[name](n_qubits)) * C.init_std(name, n_qubits))

    def forward(self, x):
        return run(self.name, x, self.w, self.n)
