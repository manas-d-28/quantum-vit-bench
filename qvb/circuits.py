"""Gate sequences of every simulated circuit, written once and shared by both simulators.

Each builder takes a circuit object `c`, the input features `x`, the trainable angles
`w` and the number of qubits `n`. It applies gates with c.H / c.rx / c.ry / c.cnot
and returns a list of expectation values from c.expectation_ps(x=[i] | y=[i] | z=[i]).

    qvb/quantum.py   runs them in TensorCircuit-NG (JAX), one row at a time under vmap
    qvb/fastsim.py   runs them in a batched PyTorch statevector simulator

`x[i]` is feature i: a scalar in TensorCircuit, a (batch,) tensor in fastsim.
Qubit 0 is the most significant bit in both.
"""


def _cnot_ring(c, n):
    for i in range(n - 1):
        c.cnot(i, i + 1)
    c.cnot(n - 1, 0)


# ----------------------------------------------------------------------------
# Unlu et al. (2024), arXiv:2402.00776. Faithful to their official repo
# (github.com/EyupBunlu/QViT_HEP_ML4Sci, QViT/circuits.py) and to the paper
# ("H is the Hadamard gate and R_x the rotation around the x-axis").
#
# NOTE: H|0> = |+> is an eigenstate of X, so Rx(x)|+> = exp(-ix/2)|+>: the data only
# adds a global phase, and so does the first trainable Rx layer. The outputs of
# unlu_query_key / unlu_value therefore do not depend on the input at all
# (checked numerically in tools/test_circuits.py). `unlu_ry` is the same circuit with
# the data loaded by Ry instead, so that the input reaches the measurement.
# ----------------------------------------------------------------------------
def _unlu_encode(c, x, n, gate):
    for i in range(n):
        c.H(i)
        getattr(c, gate)(i, theta=x[i])


def _unlu_body(c, w, n, last_ring):
    for i in range(n):
        c.rx(i, theta=w[i])
    for i in range(n):
        c.ry(i, theta=w[n + i])
    _cnot_ring(c, n)
    for i in range(n):
        c.ry(i, theta=w[2 * n + i])
    if last_ring:
        _cnot_ring(c, n)
        c.ry(0, theta=w[3 * n])


def unlu_query_key(c, x, w, n, gate="rx"):
    """3n+1 parameters. <Z_0>."""
    _unlu_encode(c, x, n, gate)
    _unlu_body(c, w, n, last_ring=True)
    return [c.expectation_ps(z=[0])]


def unlu_value(c, x, w, n, gate="rx"):
    """3n parameters. (<Z_0>, ..., <Z_{n-1}>)."""
    _unlu_encode(c, x, n, gate)
    _unlu_body(c, w, n, last_ring=False)
    return [c.expectation_ps(z=[i]) for i in range(n)]


def unlu_ry_query_key(c, x, w, n):
    return unlu_query_key(c, x, w, n, gate="ry")


def unlu_ry_value(c, x, w, n):
    return unlu_value(c, x, w, n, gate="ry")


# ----------------------------------------------------------------------------
# QSANN: Li, Zhao & Wang (2022), arXiv:2205.05625. No official code; built from
# the paper (Eqs. 3-4, Fig. 2, Table I).
#   * The encoder takes d = n(D_enc + 2) features on n qubits: Hadamards, then the
#     features are the angles of an Rx layer and an Ry layer, followed by D_enc
#     blocks of (CNOT ring, Ry layer). For our 4-feature heads: n = 2, D_enc = 0.
#   * U_q, U_k, U_v use the same ansatz with trainable angles and depth D = 1
#     (Table I uses D = 1 for most datasets): n(D + 2) = 3n parameters each.
#   * Query and key measure <Z_1>. The value measures d Pauli observables taken
#     in the paper's order Z_1..Z_n, X_1..X_n, Y_1..Y_n (first d of them).
# ----------------------------------------------------------------------------
QSANN_DEPTH = 1


def _qsann_ansatz(c, angles, n, depth):
    """Rx layer, Ry layer, then `depth` blocks of (CNOT ring, Ry layer)."""
    for i in range(n):
        c.rx(i, theta=angles[i])
    for i in range(n):
        c.ry(i, theta=angles[n + i])
    for b in range(depth):
        if n > 1:
            _cnot_ring(c, n)
        for i in range(n):
            c.ry(i, theta=angles[(b + 2) * n + i])


def _qsann_state(c, x, w, n):
    for i in range(n):
        c.H(i)
    _qsann_ansatz(c, x, n, depth=x.shape[0] // n - 2)      # encoder, D_enc from d = n(D_enc+2)
    _qsann_ansatz(c, w, n, depth=QSANN_DEPTH)              # trainable U_q / U_k / U_v


def qsann_query_key(c, x, w, n):
    _qsann_state(c, x, w, n)
    return [c.expectation_ps(z=[0])]


def qsann_value(c, x, w, n):
    _qsann_state(c, x, w, n)
    obs = ([{"z": [i]} for i in range(n)] + [{"x": [i]} for i in range(n)]
           + [{"y": [i]} for i in range(n)])[: x.shape[0]]
    return [c.expectation_ps(**o) for o in obs]


# ----------------------------------------------------------------------------
# Comajoan Cara et al. (2024): reference simulation of their quantum layer, copied
# from their quantum_layer.py (angle_embedding + one basic_vqc layer, <Z_i> on all
# qubits). Training uses the exact cosine-product formula in qvb/comajoan.py; this
# version only exists so tools/test_circuits.py can check that formula.
# ----------------------------------------------------------------------------
def comajoan_layer(c, x, w, n):
    for j in range(n):
        c.rx(j, theta=x[j])
    for j in range(n):
        c.rx(j, theta=w[j])
    if n == 2:
        c.cnot(0, 1)
    elif n > 2:
        for j in range(n):
            c.cnot(j, (j + 1) % n)
    return [c.expectation_ps(z=[i]) for i in range(n)]


N_PARAMS = {"unlu_query_key": lambda n: 3 * n + 1, "unlu_value": lambda n: 3 * n,
            "unlu_ry_query_key": lambda n: 3 * n + 1, "unlu_ry_value": lambda n: 3 * n,
            "qsann_query_key": lambda n: n * (QSANN_DEPTH + 2),
            "qsann_value": lambda n: n * (QSANN_DEPTH + 2),
            "comajoan_layer": lambda n: n}
INIT_STD = {"qsann_query_key": 0.1, "qsann_value": 0.1}   # paper: N(0, 0.01) i.e. std 0.1


def init_std(name, n):
    """Unlu's init (std 1/sqrt(#params)) unless the paper says otherwise."""
    return INIT_STD.get(name, 1 / N_PARAMS[name](n) ** 0.5)
