"""Fast batched statevector simulation of the circuits in qvb/circuits.py, in plain
PyTorch (complex64, autograd for the gradients). Same gate lists as the TensorCircuit
reference in qvb/quantum.py; tools/test_circuits.py checks that the two agree.

Why it is faster: the trainable part of each circuit has the same angles for every
row, so it is built once per batch as a 2^n x 2^n matrix; each row then only needs
its data-loading gates (single-qubit, so a product state) and one small matrix
multiply. See TorchCircuit.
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


class _States:
    """A batch of statevectors (B, 2^n) with single-qubit gates and CNOTs applied in place."""

    def __init__(self, psi, n):
        self.psi, self.n = psi, n

    def view(self, q):                        # (B, left, 2, right) with qubit q in the middle
        return self.psi.reshape(self.psi.shape[0], 2 ** q, 2, 2 ** (self.n - 1 - q))

    def apply(self, U, q):
        s = self.view(q)
        out = (torch.einsum("bkj,bljr->blkr", U, s) if U.dim() == 3
               else torch.einsum("kj,bljr->blkr", U, s))
        self.psi = out.reshape(self.psi.shape[0], -1)

    def cnot(self, a, b):
        self.psi = self.psi[:, _cnot_perm(self.n, a, b).to(self.psi.device)]


class TorchCircuit:
    """Batched simulator with the subset of the tc.Circuit API that the builders use.

    It exploits the shape shared by the Unlu and QSANN circuits: data-dependent
    single-qubit gates first, then gates whose angles are the same for every row.
      1. product phase: while only single-qubit gates have been applied, each qubit
         is a (B, 2) vector, so a gate costs a 2x2 multiply per row;
      2. unitary phase: from the first CNOT on, gates with shared angles are
         accumulated into ONE 2^n x 2^n matrix (computed once per batch, not per row);
      3. the final state is the product state times that matrix: one (B, 2^n) x
         (2^n, 2^n) multiply. If a row-dependent gate ever follows a CNOT (QSANN with
         an entangling encoder), it falls back to plain batched statevectors.
    """

    def __init__(self, n, batch, device=None):
        self.n, self.B, self.dev = n, batch, device
        e0 = torch.tensor([1, 0], dtype=torch.complex64, device=device)
        self.qubits = [e0.expand(1, 2) for _ in range(n)]     # product phase
        self.acc = None                                       # unitary phase: _States of 2^n basis rows
        self.state = None                                     # fallback / final: _States (B, 2^n)

    # -- helpers ---------------------------------------------------------------
    def _product_state(self):
        psi = self.qubits[0]
        for v in self.qubits[1:]:
            psi = (psi.unsqueeze(-1) * v.unsqueeze(-2)).flatten(1)    # qubit 0 = most significant
        return psi.expand(self.B, -1) if psi.shape[0] == 1 else psi

    def _materialise(self):
        """Switch to explicit (B, 2^n) states; returns them."""
        if self.state is None:
            psi = self._product_state()
            if self.acc is not None:          # rows of acc.psi are U^T: psi_out = psi_in @ U^T
                psi = psi @ self.acc.psi
            self.state, self.qubits, self.acc = _States(psi, self.n), None, None
        return self.state

    def _gate(self, U, q):
        if self.state is not None:
            self.state.apply(U, q)
        elif self.acc is None:                                # product phase
            v = self.qubits[q]
            self.qubits[q] = (torch.einsum("bkj,bj->bk", U, v.expand(U.shape[0], 2)) if U.dim() == 3
                              else v @ U.T)
        elif U.dim() == 2:                                    # unitary phase, shared angle
            self.acc.apply(U, q)
        else:                                                 # row-dependent gate after a CNOT
            self._materialise().apply(U, q)

    # -- tc.Circuit API ----------------------------------------------------------
    def H(self, i):
        self._gate(_H.to(self.dev), i)

    def rx(self, i, theta):
        self._gate(_rot(theta, "rx"), i)

    def ry(self, i, theta):
        self._gate(_rot(theta, "ry"), i)

    def cnot(self, a, b):
        if self.state is not None:
            self.state.cnot(a, b)
            return
        if self.acc is None:
            self.acc = _States(torch.eye(2 ** self.n, dtype=torch.complex64, device=self.dev), self.n)
        self.acc.cnot(a, b)

    def expectation_ps(self, x=(), y=(), z=()):
        (kind, q), = [(k, v[0]) for k, v in (("x", x), ("y", y), ("z", z)) if v]
        s = self._materialise().view(q)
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
