"""Speed of the two circuit simulators on one training-sized batch: forward + backward
of one attention head's q, k, v circuits for B tokens.

    python -m tools.bench_sim [rows]      (needs tensorcircuit-ng + jax for the tc column)
"""
import sys
import time
import torch

from qvb import quantum as Q, fastsim as F


def bench(model, rows, reps=10):
    torch.manual_seed(0)
    if model == "unlu":
        n, d, names = 4, 4, ["unlu_query_key", "unlu_query_key", "unlu_value"]
    else:
        n, d, names = 2, 4, ["qsann_query_key", "qsann_query_key", "qsann_value"]
    x = torch.randn(rows, d, requires_grad=True)
    times = {}
    for sim in ("tc", "fast"):
        layers = [(Q.QLayer if sim == "tc" else F.FastQLayer)(nm, n) for nm in names]
        for r in range(reps + 2):                      # 2 warm-up reps (JIT compile)
            if r == 2:
                t0 = time.perf_counter()
            sum(l(x).float().sum() for l in layers).backward()
        times[sim] = (time.perf_counter() - t0) / reps
    print(f"{model:6s} rows={rows}: tc {times['tc']*1e3:7.1f} ms   fast {times['fast']*1e3:7.1f} ms   "
          f"speed-up x{times['tc'] / times['fast']:.1f}")


if __name__ == "__main__":
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 32 * 16
    torch.set_num_threads(torch.get_num_threads())
    for m in ("unlu", "qsann"):
        bench(m, rows)
