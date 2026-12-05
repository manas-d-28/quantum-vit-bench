"""Check every circuit in qvb/quantum.py against an independent NumPy statevector
simulation of the same gate list, on random inputs and parameters.

    python -m tools.test_circuits          (needs tensorcircuit-ng + jax)

The circuit functions are run three ways: with a recording fake Circuit (the gate
list is then simulated with NumPy below), in TensorCircuit (qvb/quantum.py), and in
the fast PyTorch simulator used for training (qvb/fastsim.py). Values and gradients
of the fast simulator are compared with TensorCircuit.
"""
import numpy as np

from qvb import quantum as Q

I2 = np.eye(2)
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
PX = np.array([[0, 1], [1, 0]])
PY = np.array([[0, -1j], [1j, 0]])
PZ = np.diag([1, -1])


def rx(t): return np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * PX
def ry(t): return np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * PY


def apply1(psi, U, q, n):
    psi = psi.reshape([2] * n)
    psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [q])), 0, q)
    return psi.reshape(-1)


def cnot(psi, a, b, n):
    psi = psi.reshape([2] * n).copy()
    idx = [slice(None)] * n
    idx[a] = 1
    sub = psi[tuple(idx)]
    bb = b if b < a else b - 1
    psi[tuple(idx)] = np.flip(sub, axis=bb)
    return psi.reshape(-1)


def expval(psi, P, q, n):
    return float(np.real(np.vdot(psi, apply1(psi, P, q, n))))


class Recorder:
    """Stands in for tc.Circuit and records gates; qubit 0 is the most significant bit,
    as in TensorCircuit."""
    def __init__(self, n): self.n, self.g = n, []
    def H(self, i): self.g.append(("H", i))
    def rx(self, i, theta): self.g.append(("rx", i, float(theta)))
    def ry(self, i, theta): self.g.append(("ry", i, float(theta)))
    def cnot(self, a, b): self.g.append(("cnot", a, b))
    def expectation_ps(self, x=(), y=(), z=()):
        psi = np.zeros(2 ** self.n, complex); psi[0] = 1
        for g in self.g:
            if g[0] == "H": psi = apply1(psi, H, g[1], self.n)
            elif g[0] == "rx": psi = apply1(psi, rx(g[2]), g[1], self.n)
            elif g[0] == "ry": psi = apply1(psi, ry(g[2]), g[1], self.n)
            else: psi = cnot(psi, g[1], g[2], self.n)
        (P, q), = [(P, q[0]) for P, q in ((PX, x), (PY, y), (PZ, z)) if q]
        return expval(psi, P, q, self.n)


def numpy_run(fn, x, w, n):
    real_circuit, real_K = Q.tc.Circuit, Q.K
    Q.tc.Circuit = Recorder
    Q.K = type("K", (), {"real": staticmethod(lambda v: v), "stack": staticmethod(np.array)})
    try:
        return np.atleast_1d(fn(x, w, n))
    finally:
        Q.tc.Circuit, Q.K = real_circuit, real_K


def main():
    rng = np.random.default_rng(0)
    cases = [(Q.unlu_query_key, 4, 4), (Q.unlu_value, 4, 4), (Q.unlu_query_key, 2, 2),
             (Q.unlu_ry_query_key, 4, 4), (Q.unlu_ry_value, 4, 4),
             (Q.qsann_query_key, 2, 4), (Q.qsann_value, 2, 4), (Q.qsann_value, 3, 6)]
    ok = True
    for fn, n, d in cases:
        for _ in range(3):
            x = rng.uniform(-np.pi, np.pi, d).astype(np.float32)
            w = rng.uniform(-np.pi, np.pi, Q.N_PARAMS[fn](n)).astype(np.float32)
            ref = numpy_run(fn, x, w, n)
            got = np.atleast_1d(np.asarray(fn(x, w, n)))
            err = np.max(np.abs(ref - got))
            ok &= err < 1e-4
        print(f"{fn.__name__:16s} n={n} d={d}: max |tc - numpy| = {err:.2e}")
    # Comajoan Cara: exact cosine-product formula vs TensorCircuit vs NumPy
    import torch
    from qvb.comajoan import CosineProductLayer
    for n in [2, 3, 4, 6, 8]:
        x = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
        layer = CosineProductLayer(n)
        w = layer.w.detach().numpy()
        formula = layer(torch.tensor(x)).detach().numpy()
        got = np.asarray(Q.comajoan_layer(x, w, n))
        ref = numpy_run(Q.comajoan_layer, x, w, n)
        err = max(np.max(np.abs(formula - got)), np.max(np.abs(formula - ref)))
        ok &= err < 1e-4
        print(f"comajoan_layer   n={n}: max |formula - tc/numpy| = {err:.2e}")
    # HQViT: the PyTorch-built 16x16 PQC unitary vs TensorCircuit applying the same gates
    from qvb import hqvit as HQ
    for n in [2, 3, 4]:
        w = torch.tensor(rng.uniform(-np.pi, np.pi, HQ.n_params(n)), dtype=torch.float32)
        u = HQ.pqc_unitary(w, n).numpy()
        cols = []
        for b in range(2 ** n):
            e = np.zeros(2 ** n, np.complex64); e[b] = 1
            c = Q.tc.Circuit(n, inputs=e)
            k = 0
            for _ in range(HQ.HQVIT_DEPTH):
                for i in range(n): c.ry(i, theta=float(w[k + i]))
                k += n
                for i in range(n): c.rz(i, theta=float(w[k + i]))
                k += n
                for a, t in HQ.ring_cnots(n): c.cnot(a, t)
            for i in range(n): c.ry(i, theta=float(w[k + i]))
            cols.append(np.asarray(c.state()))
        err = np.max(np.abs(u - np.stack(cols, axis=1)))
        unit = np.max(np.abs(u.conj().T @ u - np.eye(2 ** n)))
        ok &= err < 1e-4 and unit < 1e-4
        print(f"hqvit_unitary    n={n}: max |torch - tc| = {err:.2e}, max |U^dag U - I| = {unit:.2e}")
    # analytic check: QSANN with all-zero inputs and weights gives |++>, so <Z>=0 and <X>=1
    v = np.asarray(Q.qsann_value(np.zeros(4, np.float32), np.zeros(6, np.float32), 2))
    print("qsann_value(0, 0) =", np.round(v, 4), "(expected [0, 0, 1, 1])")
    ok &= np.allclose(v, [0, 0, 1, 1], atol=1e-5)
    ok &= check_fastsim(rng)
    print("ALL CIRCUIT CHECKS PASSED" if ok else "CIRCUIT CHECK FAILED")


def check_fastsim(rng, rows=16):
    """Fast PyTorch simulator vs TensorCircuit: outputs, gradients w.r.t. the angles w
    and w.r.t. the inputs x, on a batch of random rows. Also reports whether each
    circuit's output depends on its input at all."""
    import torch
    from qvb import fastsim as F
    ok = True
    for fn, n, d in [(Q.unlu_query_key, 4, 4), (Q.unlu_value, 4, 4), (Q.unlu_ry_query_key, 4, 4),
                     (Q.unlu_ry_value, 4, 4), (Q.qsann_query_key, 2, 4), (Q.qsann_value, 2, 4),
                     (Q.qsann_value, 3, 6), (Q.comajoan_layer, 4, 4), (Q.comajoan_layer, 6, 6)]:
        x = rng.uniform(-np.pi, np.pi, (rows, d)).astype(np.float32)
        w = rng.uniform(-np.pi, np.pi, Q.N_PARAMS[fn](n)).astype(np.float32)
        grads = []
        for sim in ("tc", "fast"):
            xt = torch.tensor(x, requires_grad=True)
            wt = torch.tensor(w, requires_grad=True)
            out = (Q._batched(fn, n)(xt, wt) if sim == "tc" else F.run(fn.__name__, xt, wt, n))
            out = out.reshape(rows, -1).float()
            torch.manual_seed(0)
            (out * torch.randn_like(out)).sum().backward()
            grads.append((out.detach().numpy(), wt.grad.numpy(), xt.grad.numpy()))
        (o1, gw1, gx1), (o2, gw2, gx2) = grads
        e_out, e_gw, e_gx = (np.max(np.abs(a - b)) for a, b in ((o1, o2), (gw1, gw2), (gx1, gx2)))
        good = max(e_out, e_gw, e_gx) < 1e-4
        ok &= good
        spread = np.max(np.ptp(o2, axis=0))
        print(f"fastsim {fn.__name__:18s} n={n} d={d}: |out| {e_out:.1e}  |dL/dw| {e_gw:.1e}  "
              f"|dL/dx| {e_gx:.1e}  {'ok' if good else 'MISMATCH'};  output spread over inputs = {spread:.2e}")
    # the Unlu loader (H then Rx) makes the output independent of the input; Ry does not
    x = torch.tensor(rng.uniform(-np.pi, np.pi, (64, 4)).astype(np.float32))
    w = torch.tensor(rng.uniform(-np.pi, np.pi, 13).astype(np.float32))
    flat = float(F.run("unlu_query_key", x, w, 4).std())
    live = float(F.run("unlu_ry_query_key", x, w, 4).std())
    print(f"input dependence: std over 64 inputs  unlu {flat:.1e}   unlu_ry {live:.1e}")
    ok &= flat < 1e-5 and live > 1e-2
    ok &= check_multihead()
    return ok


def check_multihead(E=16, H=4, B=8, T=17):
    """fastsim.QuantumMultiHead (all heads at once) vs the per-head modules on the
    TensorCircuit simulator, with the same angles: outputs and all gradients."""
    import os
    import torch
    from qvb import attention as A
    from qvb.fastsim import QuantumMultiHead
    ok = True
    for name in ("unlu", "unlu_ry", "qsann"):
        os.environ["QVB_SIM"] = "tc"
        ref = A.make_attention(name, E, H)()
        os.environ["QVB_SIM"] = "torch"
        fast = A.make_attention(name, E, H)()
        assert isinstance(fast, QuantumMultiHead)
        with torch.no_grad():
            for h, head in enumerate(ref.heads):
                fast.wq[h].copy_(head.q.w)
                fast.wk[h].copy_(head.k.w)
                fast.wv[h].copy_(head.v.w)
        torch.manual_seed(1)
        x = torch.randn(B, T, E)
        res = []
        for m in (ref, fast):
            xi = x.clone().requires_grad_(True)
            out = m(xi)
            torch.manual_seed(2)
            (out * torch.randn_like(out)).sum().backward()
            if m is ref:
                gw = torch.cat([torch.stack([hd.q.w.grad for hd in m.heads]).flatten(),
                                torch.stack([hd.k.w.grad for hd in m.heads]).flatten(),
                                torch.stack([hd.v.w.grad for hd in m.heads]).flatten()])
            else:
                gw = torch.cat([m.wq.grad.flatten(), m.wk.grad.flatten(), m.wv.grad.flatten()])
            res.append((out.detach(), xi.grad, gw))
        e = [float((a - b).abs().max()) for a, b in zip(*res)]
        good = max(e) < 1e-4
        ok &= good
        print(f"multihead {name:8s}: |out| {e[0]:.1e}  |dL/dx| {e[1]:.1e}  |dL/dw| {e[2]:.1e}  "
              f"{'ok' if good else 'MISMATCH'}")
    return ok


if __name__ == "__main__":
    main()
