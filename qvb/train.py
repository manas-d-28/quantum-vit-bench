"""Train one model and append a row to a results CSV.

    python -m qvb.train --model unlu --seed 0 --epochs 60
    python -m qvb.train --model classic --quick      # 2 epochs on 640 images, smoke test
    python -m qvb.train --model classic --task clevr --layers 4 --ff 16 --epochs 30
"""
import argparse
import copy
import math
import csv
import json
import os
import time

import torch
import torch.nn as nn

from .attention import QUANTUM, make_attention
from .backbone import TinyViT
from .data import load_mnist, load_pairs


def predict(model, loader, device):
    """Predicted class and true label for every example, in loader order.
    A batch is (inputs..., label): (tokens, label) or (tokens, question, label)."""
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for *xs, y in loader:
            preds.append(model(*[t.to(device) for t in xs]).argmax(-1).cpu())
            labels.append(y)
    model.train()
    return torch.cat(preds), torch.cat(labels)


def evaluate(model, loader, device):
    p, y = predict(model, loader, device)
    return (p == y).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["classic", "gaussian", "unlu", "unlu_ry", "qsann", "comajoan", "hqvit", "overlap", "overlap_small", "uniform"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--embed", type=int, default=16)
    p.add_argument("--heads", type=int, default=4)       # 4 heads x 4 features -> 4-qubit circuits
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--ff", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--opt", default="adam", choices=["adam", "comajoan"],
                   help="adam: Adam at a constant lr (the shared recipe). comajoan: the training recipe "
                        "of Comajoan Cara et al. (their training.py): AdamW (weight decay 1e-4, optax "
                        "default), gradient clipping at global norm 1, linear warmup from 0 to --lr, then "
                        "cosine decay to 0. Their 5,000 warmup / 50,000 decay steps are scaled to this "
                        "run: warmup = 10%% of all steps, decay ends at the last step.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results")
    p.add_argument("--task", default="digits", choices=["digits", "pair_same", "pair_larger", "clevr"],
                   help="digits: 10-class classification; pair_*: two digits side by side, 2 classes; "
                        "clevr: Sort-of-CLEVR question answering (qvb/clevr.py)")
    p.add_argument("--batch", type=int, default=None, help="batch size (default 32; 64 for clevr)")
    p.add_argument("--sim", default="torch", choices=["torch", "tc"],
                   help="circuit simulator: fast PyTorch (default) or the TensorCircuit reference")
    p.add_argument("--dataset", default="mnist", choices=["mnist", "fashion"])
    p.add_argument("--img", type=int, default=14, help="image side after resizing")
    p.add_argument("--patch", default="2x14", help="patch height x width, e.g. 2x14 or 4x4")
    p.add_argument("--quick", action="store_true", help="smoke test: 2 epochs, 640/160/160 images")
    a = p.parse_args()

    if a.quick:
        a.epochs = 2
    os.environ["QVB_SIM"] = a.sim
    if a.task == "clevr":         # fixed by the generator: 32x32 RGB, 8x8 patches
        a.dataset, a.img, a.patch = "clevr", 32, "8x8"
    a.batch = a.batch or (64 if a.task == "clevr" else 32)
    torch.manual_seed(a.seed)
    split = (640, 160, 160) if a.quick else None
    data_kw = dict(dataset=a.dataset, img=a.img, patch=tuple(int(v) for v in a.patch.split("x")))
    query_dim, test_rel = None, None
    if a.task == "digits":
        tr, va, te, n_tokens, token_dim = (load_mnist(batch_size=a.batch, n_images=sum(split), split=split, **data_kw)
                                           if a.quick else load_mnist(batch_size=a.batch, **data_kw))
        n_classes = 10
    elif a.task == "clevr":
        from .clevr import load_clevr, N_CLASSES, Q_DIM
        sizes = {"train": (200, 6), "val": (50, 6), "test": (50, 10)} if a.quick else None
        tr, va, te, test_rel, n_tokens, token_dim = load_clevr(batch_size=a.batch, sizes=sizes)
        n_classes, query_dim = N_CLASSES, Q_DIM
    else:
        sizes = {"train": 640, "val": 160, "test": 160} if a.quick else None
        tr, va, te, n_tokens, token_dim = load_pairs(a.task, batch_size=a.batch, img=a.img,
                                                     patch=data_kw["patch"], sizes=sizes)
        n_classes = 2
    seq_len = n_tokens + bool(query_dim)          # tokens the attention sees

    if a.model == "comajoan":     # quantum Q/K/V, quantum W_O and a quantum layer in the FFN
        from .comajoan import ComajoanAttention, ComajoanFFN, CosineProductLayer
        parts = dict(make_attention=lambda: ComajoanAttention(a.embed, a.heads),
                     make_proj=lambda: CosineProductLayer(a.embed),
                     make_ffn=lambda: ComajoanFFN(a.embed, a.ff))
    elif a.model in ("hqvit", "overlap", "overlap_small"):   # single full-width head, as in HQViT
        from .hqvit import HQViTAttention, OverlapMimic, OverlapMimicSmall
        cls = {"hqvit": HQViTAttention, "overlap": OverlapMimic,
               "overlap_small": OverlapMimicSmall}[a.model]
        parts = dict(make_attention=lambda: cls(a.embed))
    else:
        parts = dict(make_attention=make_attention(a.model, a.embed, a.heads))
    model = TinyViT(n_tokens, token_dim, embed_dim=a.embed, n_layers=a.layers, ff_dim=a.ff,
                    n_classes=n_classes, query_dim=query_dim, **parts).to(a.device)
    n_params = sum(p.numel() for p in model.parameters())
    sched, clip = None, None
    if a.opt == "comajoan":
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        total = a.epochs * len(tr)
        warm = max(1, total // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        clip = 1.0
    else:
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    loss_fn = nn.CrossEntropyLoss()

    d = a.embed // a.heads
    q = QUANTUM.get(a.model)
    if a.model == "hqvit":        # 2 registers of ceil(log2(T*E)) qubits + 1 swap-test ancilla;
        import math               # per layer: one swap-test circuit (Q,K) and one V circuit
        nq = math.ceil(math.log2(seq_len * a.embed))
        meta = {"qubits_per_circuit": f"{2 * nq + 1}", "circuits_per_image": 2 * a.layers}
    elif a.model == "comajoan":     # per layer and token: Q, K, V, W_O (embed qubits) + FFN (ff qubits)
        meta = {"qubits_per_circuit": f"{a.embed}/{a.ff}", "circuits_per_image": 5 * seq_len * a.layers}
    else:
        meta = {"qubits_per_circuit": q["qubits"](d) if q else 0,
                "circuits_per_image": q["circuits_per_token_per_head"] * seq_len * a.heads * a.layers if q else 0}
    print(f"model={a.model} seed={a.seed} params={n_params} {meta}", flush=True)

    best_val, best_epoch, best_state, curve = -1.0, -1, None, []
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        te0 = time.time()
        for *xs, y in tr:
            loss = loss_fn(model(*[t.to(a.device) for t in xs]), y.to(a.device))
            opt.zero_grad()
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            if sched:
                sched.step()
        val = evaluate(model, va, a.device)
        curve.append(round(val, 4))
        if val > best_val:
            best_val, best_epoch, best_state = val, epoch, copy.deepcopy(model.state_dict())
        print(f"epoch {epoch:3d}  loss {loss.item():.3f}  val {val:.4f}  ({time.time() - te0:.1f}s)",
              flush=True)
    wall = time.time() - t0

    model.load_state_dict(best_state)
    test_pred, test_y = predict(model, te, a.device)
    tag = f"{a.model}_{a.task}_{a.dataset}{a.img}_{a.patch}_lr{a.lr:g}_s{a.seed}"
    if a.opt != "adam":
        tag += f"_{a.opt}"
    row = {"model": a.model, "seed": a.seed, "task": a.task, "lr": a.lr, "opt": a.opt, "dataset": a.dataset, "img": a.img, "patch": a.patch,
           "tokens": seq_len, "epochs": a.epochs, "batch": a.batch, "params": n_params,
           "embed": a.embed, "heads": a.heads, "layers": a.layers, "ff": a.ff, "sim": a.sim, **meta,
           "best_val": round(best_val, 4), "best_epoch": best_epoch,
           "test_acc": round((test_pred == test_y).float().mean().item(), 4),
           "sec_per_epoch": round(wall / a.epochs, 1), "wall_min": round(wall / 60, 1),
           "quick": a.quick}
    if test_rel is not None:      # Sort-of-CLEVR: accuracy on relational / non-relational questions
        rel = torch.tensor(test_rel).bool()
        correct = (test_pred == test_y).float()
        row["test_acc_rel"] = round(correct[rel].mean().item(), 4)
        row["test_acc_nonrel"] = round(correct[~rel].mean().item(), 4)
    print("RESULT " + json.dumps(row), flush=True)

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    # per-example test predictions, for paired statistics across models (tools/stats.py)
    import numpy as np
    extra = {"rel": np.asarray(test_rel, np.int8)} if test_rel is not None else {}
    np.savez_compressed(os.path.join(a.out, f"preds_{tag}.npz"),
                        pred=test_pred.numpy().astype(np.int8), label=test_y.numpy().astype(np.int8), **extra)
    with open(os.path.join(a.out, f"curve_{tag}.json"), "w") as f:
        json.dump(curve, f)


if __name__ == "__main__":
    main()
