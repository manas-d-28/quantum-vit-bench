"""Sort-of-CLEVR (Santoro et al. 2017, "A simple neural network module for relational
reasoning"), in the widely used form of kimhc6028/relational-networks, rendered small
enough for simulated quantum attention.

Image: 32x32 RGB, white background, 6 objects (one per colour: red, green, blue,
orange, grey, yellow), each a 6x6 square or a circle of radius 3, placed so that no
two objects touch. Cut into 8x8 patches -> 16 tokens of 192 features.

Question (11 numbers): colour one-hot (6) + [non-relational, relational] (2) + subtype (3).
    non-relational  0  shape of the <colour> object?          -> square / circle
                    1  is the <colour> object on the left?     -> yes / no
                    2  is the <colour> object at the top?      -> yes / no
    relational      0  shape of the object closest to it?      -> square / circle
                    1  shape of the object furthest from it?   -> square / circle
                    2  how many objects have its shape?        -> 1 .. 6
Answer classes (10): yes, no, square, circle, 1, 2, 3, 4, 5, 6.

Non-relational questions are about one object; relational ones need the positions or
shapes of the other objects too. A model that only averages over patches should do
much worse on relational questions; that split is a built-in control.

Every split is generated from its own fixed seed, so every model and training seed
sees exactly the same images and questions.
"""
import numpy as np

IMG, OBJ, N_OBJ = 32, 6, 6
COLOURS = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 156, 0],
                    [128, 128, 128], [255, 255, 0]], dtype=np.float32) / 255
COLOUR_NAMES = ["red", "green", "blue", "orange", "grey", "yellow"]
YES, NO, SQUARE, CIRCLE = 0, 1, 2, 3          # counts 1..6 are classes 4..9
N_CLASSES, Q_DIM = 10, 11
SIZES = {"train": (10000, 6), "val": (1000, 6), "test": (2000, 10)}   # (images, questions per image)
SEEDS = {"train": 1, "val": 2, "test": 3}


def _place(rng):
    """Centres of N_OBJ objects, inside the image and at least OBJ+1 px apart (no touching)."""
    lo, hi = OBJ // 2, IMG - OBJ // 2
    while True:
        c = rng.integers(lo, hi, size=(N_OBJ, 2))
        d = np.abs(c[:, None] - c[None]).max(-1) + np.eye(N_OBJ, dtype=int) * IMG
        if d.min() >= OBJ + 1:
            return c


def render(centres, shapes):
    """centres (6, 2) as (row, col); shapes (6,) with 0 = square, 1 = circle -> (32, 32, 3)."""
    im = np.ones((IMG, IMG, 3), np.float32)
    rr, cc = np.mgrid[0:IMG, 0:IMG]
    for k, ((r, c), s) in enumerate(zip(centres, shapes)):
        # square: pixels r-3..r+2, c-3..c+2; circle: pixels whose centre is within 3 px
        if s == 0:
            mask = (rr >= r - 3) & (rr < r + 3) & (cc >= c - 3) & (cc < c + 3)
        else:
            mask = (rr + 0.5 - r) ** 2 + (cc + 0.5 - c) ** 2 <= 9
        im[mask] = COLOURS[k]
    return im


def questions(centres, shapes, rng, n_q):
    """n_q questions, half non-relational and half relational, about random colours."""
    pos = centres.astype(np.float32) + 0.5
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    qs, ans = [], []
    for j in range(n_q):
        rel = j >= n_q // 2
        k, sub = rng.integers(N_OBJ), rng.integers(3)
        q = np.zeros(Q_DIM, np.float32)
        q[k], q[6 + rel], q[8 + sub] = 1, 1, 1
        if not rel:
            if sub == 0:
                a = SQUARE if shapes[k] == 0 else CIRCLE
            elif sub == 1:
                a = YES if pos[k, 1] < IMG / 2 else NO
            else:
                a = YES if pos[k, 0] < IMG / 2 else NO
        else:
            d = dist[k].copy()
            if sub == 0:
                d[k] = np.inf
                a = SQUARE if shapes[d.argmin()] == 0 else CIRCLE
            elif sub == 1:
                d[k] = -np.inf
                a = SQUARE if shapes[d.argmax()] == 0 else CIRCLE
            else:
                a = 3 + int((shapes == shapes[k]).sum())        # count n -> class 3 + n
        qs.append(q)
        ans.append(a)
    return np.stack(qs), np.array(ans, np.int64)


def generate(split, n_images=None, n_q=None):
    """Returns images (N, 32, 32, 3) float32 in [0, 1], and for every question:
    image index, question vector, answer class, relational flag."""
    ni, nq = SIZES[split]
    ni, nq = n_images or ni, n_q or nq
    rng = np.random.default_rng(SEEDS[split])
    imgs, idx, qs, ans = [], [], [], []
    for i in range(ni):
        centres = _place(rng)
        shapes = rng.integers(0, 2, N_OBJ)
        imgs.append(render(centres, shapes))
        q, a = questions(centres, shapes, rng, nq)
        idx += [i] * nq
        qs.append(q)
        ans.append(a)
    q = np.concatenate(qs)
    return (np.stack(imgs), np.array(idx), q, np.concatenate(ans), q[:, 7].astype(np.int8))


def load_clevr(batch_size=64, patch=8, sizes=None):
    """DataLoaders yielding (tokens, question, answer). Also returns the relational flag of
    every test question (for per-group accuracy), n_tokens and token_dim."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    split_data = {s: generate(s, *(sizes or {}).get(s, (None, None))) for s in SIZES}
    imgs = split_data["train"][0]
    mean, std = imgs.reshape(-1, 3).mean(0), imgs.reshape(-1, 3).std(0)

    def tokens(im):                       # (N, 32, 32, 3) -> (N, 16, 192), channel-major patches
        x = torch.tensor((im - mean) / std).permute(0, 3, 1, 2)          # (N, 3, 32, 32)
        n, c, h, w = x.shape
        x = x.reshape(n, c, h // patch, patch, w // patch, patch).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(n, (h // patch) * (w // patch), c * patch * patch).contiguous()

    class QA(Dataset):
        def __init__(self, im, idx, q, a, rel):
            self.t, self.idx = tokens(im), torch.tensor(idx)
            self.q, self.a = torch.tensor(q), torch.tensor(a)

        def __len__(self):
            return len(self.a)

        def __getitem__(self, i):
            return self.t[self.idx[i]], self.q[i], self.a[i]

    ds = {s: QA(*split_data[s]) for s in SIZES}
    t = ds["train"].t
    return (DataLoader(ds["train"], batch_size=batch_size, shuffle=True),
            DataLoader(ds["val"], batch_size=256), DataLoader(ds["test"], batch_size=256),
            split_data["test"][4], t.shape[1], t.shape[2])
