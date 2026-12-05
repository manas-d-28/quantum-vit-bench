"""TensorCircuit-NG (JAX) simulation of the circuits in qvb/circuits.py, wrapped as
PyTorch layers. This is the reference simulator; qvb/fastsim.py is the fast one used
for training and is checked against this file by tools/test_circuits.py.

Only imported by the quantum attention modules, so classical runs don't need
tensorcircuit or jax installed.
"""
import torch
import torch.nn as nn
import tensorcircuit as tc

from . import circuits as C

K = tc.set_backend("jax")
tc.set_dtype("complex64")


def _tc(builder):
    """f(x, w, n) -> stacked real expectations, running `builder` on a fresh tc.Circuit.
    tc.Circuit and K are looked up at call time (tools/test_circuits.py swaps them)."""
    def f(x, w, n):
        return K.stack([K.real(e) for e in builder(tc.Circuit(n), x, w, n)])
    f.__name__ = builder.__name__
    return f


unlu_query_key = _tc(C.unlu_query_key)
unlu_value = _tc(C.unlu_value)
unlu_ry_query_key = _tc(C.unlu_ry_query_key)
unlu_ry_value = _tc(C.unlu_ry_value)
qsann_query_key = _tc(C.qsann_query_key)
qsann_value = _tc(C.qsann_value)
comajoan_layer = _tc(C.comajoan_layer)

ALL = [unlu_query_key, unlu_value, unlu_ry_query_key, unlu_ry_value,
       qsann_query_key, qsann_value, comajoan_layer]
N_PARAMS = {f: C.N_PARAMS[f.__name__] for f in ALL}

_COMPILED = {}


def _batched(circuit, n_qubits):
    """One jit-compiled, batch-vectorised, PyTorch-callable function per
    (circuit, n_qubits). The parameters are an argument, so every layer that
    uses the same circuit shares one compiled function and compiles only once."""
    key = (circuit.__name__, n_qubits)
    if key not in _COMPILED:
        f = lambda x, w: circuit(x, w, n_qubits)
        _COMPILED[key] = tc.interfaces.torch_interface(K.vmap(f, vectorized_argnums=0), jit=True)
    return _COMPILED[key]


class QLayer(nn.Module):
    """Runs one circuit on every row of a (batch, d) input; returns (batch, outputs).
    Vectorised with JAX vmap, jit-compiled, and exposed to PyTorch so gradients
    flow into the circuit parameters `w`."""

    def __init__(self, name, n_qubits):
        super().__init__()
        self.w = nn.Parameter(torch.randn(C.N_PARAMS[name](n_qubits)) * C.init_std(name, n_qubits))
        self.f = _batched(globals()[name], n_qubits)

    def forward(self, x):
        return self.f(x, self.w)
