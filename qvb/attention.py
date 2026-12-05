"""Attention modules. Each maps (B, T, E) -> (B, T, E) and is plugged into the
same backbone. Every module splits the embedding into `n_heads` slices of
d = E / n_heads features. Each head only sees its own slice, as in the quantum
papers, where one d-qubit circuit handles one slice.

    classic   standard scaled dot-product attention (per-head linear Q, K, V)
    gaussian  classical mimic of QSANN / Unlu: scalar q, k per token,
              score_ij = -(q_i - k_j)^2 / sqrt(d)
    unlu      Unlu et al. (2024): q, k, v produced by d-qubit circuits,
              same Gaussian-style score as `gaussian`
    uniform   control: fixed 1/T attention weights (mean of values), no Q or K
    unlu_ry   Unlu's circuits with the data loaded by Ry instead of Rx (their H + Rx
              loader leaves the state unchanged up to a phase; see qvb/circuits.py)
    qsann     Li et al. (2022): entangling encoder on d/2 qubits, q, k = <Z_1>,
              v = d Pauli expectations; unscaled Gaussian score

Circuits are simulated by qvb/fastsim.py (PyTorch) unless QVB_SIM=tc, which uses the
TensorCircuit reference in qvb/quantum.py.
"""
import math
import os
import torch
import torch.nn as nn


def _qlayer(name, n_qubits):
    if os.environ.get("QVB_SIM", "torch") == "tc":
        from .quantum import QLayer
    else:
        from .fastsim import FastQLayer as QLayer
    return QLayer(name, n_qubits)


class _MultiHead(nn.Module):
    """Splits (B, T, E) into heads, runs `head` on each, concatenates."""

    def __init__(self, embed_dim, n_heads, make_head):
        super().__init__()
        assert embed_dim % n_heads == 0
        self.d = embed_dim // n_heads
        self.heads = nn.ModuleList([make_head(self.d) for _ in range(n_heads)])

    def forward(self, x):
        return torch.cat([h(x[..., i * self.d:(i + 1) * self.d])
                          for i, h in enumerate(self.heads)], dim=-1)


def _attend(scores, v, d):
    return torch.softmax(scores / math.sqrt(d), dim=-1) @ v


class ClassicHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))

    def forward(self, x):                               # x: (B, T, d)
        q, k, v = self.q(x), self.k(x), self.v(x)
        return _attend(q @ k.transpose(1, 2), v, self.d)


class GaussianHead(nn.Module):
    """Classical mimic: same scoring rule as the quantum head, linear maps instead of circuits."""

    def __init__(self, d):
        super().__init__()
        self.d = d
        self.q = nn.Linear(d, 1, bias=False)
        self.k = nn.Linear(d, 1, bias=False)
        self.v = nn.Linear(d, d, bias=False)

    def forward(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)        # (B,T,1), (B,T,1), (B,T,d)
        scores = -(q - k.transpose(1, 2)) ** 2           # (B, T, T)
        return _attend(scores, v, self.d)


class UnluHead(nn.Module):
    prefix = "unlu"

    def __init__(self, d):
        super().__init__()
        self.d = d
        self.q = _qlayer(f"{self.prefix}_query_key", d)
        self.k = _qlayer(f"{self.prefix}_query_key", d)
        self.v = _qlayer(f"{self.prefix}_value", d)

    def forward(self, x):
        b, t, d = x.shape
        flat = x.reshape(b * t, d)                        # one circuit run per token
        q = self.q(flat).reshape(b, t, 1)
        k = self.k(flat).reshape(b, t, 1)
        v = self.v(flat).reshape(b, t, d)
        scores = -(q - k.transpose(1, 2)) ** 2
        return _attend(scores, v.to(x.dtype), d)


class UnluRyHead(UnluHead):
    prefix = "unlu_ry"


class UniformHead(nn.Module):
    """Control, not a paper: every token receives the plain average of all tokens'
    values (attention weights fixed at 1/T, no queries or keys). If this scores as well
    as the real attention modules, the task can't tell attention mechanisms apart."""

    def __init__(self, d):
        super().__init__()
        self.v = nn.Linear(d, d, bias=False)

    def forward(self, x):
        return self.v(x).mean(dim=1, keepdim=True).expand_as(x)


class QsannHead(nn.Module):
    """QSANN (Li et al. 2022): a d-feature token is encoded on n = d/2 qubits,
    q and k are <Z_1> after U_q / U_k, and v is d Pauli expectation values after U_v.
    Score exp(-(q_i - k_j)^2) normalised over j, with no 1/sqrt(d) scaling (Eq. 5)."""

    def __init__(self, d):
        super().__init__()
        assert d % 2 == 0, "QSANN head needs an even number of features (d = 2n)"
        self.d, n = d, d // 2
        self.q = _qlayer("qsann_query_key", n)
        self.k = _qlayer("qsann_query_key", n)
        self.v = _qlayer("qsann_value", n)

    def forward(self, x):
        b, t, d = x.shape
        flat = x.reshape(b * t, d)
        q = self.q(flat).reshape(b, t, 1)
        k = self.k(flat).reshape(b, t, 1)
        v = self.v(flat).reshape(b, t, d).to(x.dtype)
        return torch.softmax(-(q - k.transpose(1, 2)) ** 2, dim=-1) @ v


HEADS = {"classic": ClassicHead, "gaussian": GaussianHead, "unlu": UnluHead, "unlu_ry": UnluRyHead,
         "qsann": QsannHead, "uniform": UniformHead}
# per quantum model: circuits per token per head (q, k, v) and qubits for a d-feature head
QUANTUM = {"unlu": {"circuits_per_token_per_head": 3, "qubits": lambda d: d},
           "unlu_ry": {"circuits_per_token_per_head": 3, "qubits": lambda d: d},
           "qsann": {"circuits_per_token_per_head": 3, "qubits": lambda d: d // 2}}


# quantum heads evaluated all at once by the fast simulator: (q/k circuit, v circuit,
# qubits for a d-feature head, divide scores by sqrt(d)?)
FAST = {"unlu": ("unlu_query_key", "unlu_value", lambda d: d, True),
        "unlu_ry": ("unlu_ry_query_key", "unlu_ry_value", lambda d: d, True),
        "qsann": ("qsann_query_key", "qsann_value", lambda d: d // 2, False)}


def make_attention(name, embed_dim, n_heads):
    """Factory for one layer's attention. Quantum models use qvb.fastsim.QuantumMultiHead
    (all heads in two circuit calls) unless QVB_SIM=tc, which builds the per-head
    modules on the TensorCircuit reference simulator."""
    if name in FAST and os.environ.get("QVB_SIM", "torch") != "tc":
        from .fastsim import QuantumMultiHead
        qk, v, nq, scaled = FAST[name]
        d = embed_dim // n_heads
        return lambda: QuantumMultiHead(qk, v, embed_dim, n_heads, nq(d), scaled)
    head = HEADS[name]
    return lambda: _MultiHead(embed_dim, n_heads, head)
