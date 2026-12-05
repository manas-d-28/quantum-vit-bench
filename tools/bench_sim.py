"""Speed of one quantum attention LAYER (4 heads; q, k and v circuits), forward +
backward, on a training-sized batch: the TensorCircuit per-head modules vs the fast
all-heads module (qvb.fastsim.QuantumMultiHead).

    python -m tools.bench_sim [batch] [tokens]      (needs tensorcircuit-ng + jax)
"""
import os
import sys
import time
import torch

from qvb import attention as A


def bench(name, B, T, E=16, H=4, reps=10):
    times = {}
    x = torch.randn(B, T, E, requires_grad=True)
    for sim in ("tc", "torch"):
        os.environ["QVB_SIM"] = sim
        layer = A.make_attention(name, E, H)()
        for r in range(reps + 2):                      # 2 warm-up reps (JIT compile)
            if r == 2:
                t0 = time.perf_counter()
            layer(x).sum().backward()
        times[sim] = (time.perf_counter() - t0) / reps
    print(f"{name:8s} batch={B} tokens={T}: tc {times['tc'] * 1e3:7.1f} ms   "
          f"fast {times['torch'] * 1e3:7.1f} ms   speed-up x{times['tc'] / times['torch']:.1f}")


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 17
    for m in ("unlu", "unlu_ry", "qsann"):
        bench(m, B, T)
