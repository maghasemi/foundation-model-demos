"""Experiment 1: does a head start help?

    python flows.py                 make the flows first
    python holes.py pretrain        the guessing game: hide 60% of each picture, guess it. No labels.
    python holes.py jobs            two new jobs from a few examples: with the head start, and from zero

Both sides get the same network and the same examples, and each gets its own best learning rate,
picked on 100 flows kept apart. The 200 test flows are never used for training or choosing.
Add --seed 1 or --seed 2 for the other two runs. Add --bad-addresses to pretrain to see our first, broken version.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flows import load

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
TILE, SIDE = 8, 8  # each 64 x 64 picture is 8 x 8 tiles of 8 x 8 points
WIDTH, LAYERS = 128, 4
HIDE = 0.6
OUT = Path(__file__).parent / "out"


def cut(x):
    """(batch, 64, 64) -> (batch, 64 tiles, 64 numbers)"""
    return F.unfold(x[:, None], TILE, stride=TILE).transpose(1, 2)


def glue(t):
    return F.fold(t.transpose(1, 2), (SIDE * TILE, SIDE * TILE), TILE, stride=TILE)[:, 0]


def addresses(bad=False):
    """Where each tile sits, written as waves across the picture.

    Our first version (bad=True) used small random numbers. It learned nothing for a long time.
    """
    gen = torch.Generator().manual_seed(5)
    if bad:
        return torch.randn(1, SIDE * SIDE, WIDTH, generator=gen) * 0.02
    y, x = np.meshgrid(np.arange(SIDE) / SIDE, np.arange(SIDE) / SIDE, indexing="ij")
    waves = [
        fn(2 * np.pi * (a * x + b * y)).ravel()
        for a in range(4)
        for b in range(-3, 4)
        if a or b > 0
        for fn in (np.sin, np.cos)
    ]
    waves = torch.tensor(np.array(waves).T, dtype=torch.float32)
    return (waves @ torch.randn(waves.shape[1], WIDTH, generator=gen) / waves.shape[1] ** 0.5)[None]


class Base(nn.Module):
    """A small transformer that reads a picture as 64 tiles."""

    def __init__(self, bad_addresses=False):
        super().__init__()
        self.inp = nn.Linear(TILE * TILE, WIDTH)
        self.pos = nn.Parameter(addresses(bad_addresses))
        self.hole = nn.Parameter(torch.zeros(1, 1, WIDTH))  # what the network sees in place of a hidden tile
        layer = nn.TransformerEncoderLayer(WIDTH, WIDTH // 32, WIDTH * 4, 0.0, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(WIDTH)
        self.out = nn.Linear(WIDTH, TILE * TILE)

    def forward(self, x, hidden=None):
        t = self.inp(cut(x))
        if hidden is not None:
            t = torch.where(hidden[..., None], self.hole.expand_as(t), t)
        return self.norm(self.body(t + self.pos))


class Job(nn.Module):
    """The base plus a new last layer. "thick": one number. "next": the flow half a second later."""

    def __init__(self, base, kind):
        super().__init__()
        self.base, self.kind = base, kind
        self.head = nn.Linear(WIDTH, 1 if kind == "thick" else TILE * TILE)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.base(x)
        return self.head(h.mean(1))[:, 0] if self.kind == "thick" else x + glue(self.head(h))


def shift(*fields):
    """The box has no edges, so sliding a flow sideways gives another valid flow."""
    a, b = np.random.randint(0, 64, 2).tolist()
    return [torch.roll(f, (a, b), (-2, -1)) if f.ndim == 3 else f for f in fields]


def trainer(model, lr, steps, warmup=0.1):
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=warmup)

    def step(loss):
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()

    return step


def pretrain(seed, steps, bad_addresses):
    torch.manual_seed(seed)
    np.random.seed(seed)
    w, _ = load(range(8))
    scale = float(w.std())
    flows = torch.tensor(w.reshape(-1, 64, 64) / scale, device=DEVICE)
    check = torch.tensor(load([99])[0][:100, 1] / scale, device=DEVICE)
    order = torch.rand(100, SIDE * SIDE, generator=torch.Generator().manual_seed(7)).argsort(1)
    check_hidden = (order < int(HIDE * SIDE * SIDE)).to(DEVICE)
    model = Base(bad_addresses).to(DEVICE)
    step = trainer(model, 2e-3, steps)

    def hole_error():
        """1 = no better than leaving the holes blank, 0 = perfect"""
        with torch.no_grad():
            guess, truth = model.out(model(check, check_hidden)), cut(check)
            return float(((guess - truth)[check_hidden] ** 2).mean().sqrt() / truth[check_hidden].std())

    for s in range(steps):
        if s % 500 == 0:
            print(f"step {s:5d}  error in the holes {hole_error():.3f}", flush=True)
        (x,) = shift(flows[torch.randint(0, len(flows), (64,), device=DEVICE)])
        hidden = torch.rand(len(x), SIDE * SIDE, device=DEVICE).argsort(1) < int(HIDE * SIDE * SIDE)
        step(F.mse_loss(model.out(model(x, hidden))[hidden], cut(x)[hidden]))
    print(f"step {steps:5d}  error in the holes {hole_error():.3f}")
    name = f"base{seed}_bad.pt" if bad_addresses else f"base{seed}.pt"
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "scale": scale}, OUT / name)


def jobs(seed, shots, steps, rates=(1e-4, 3e-4, 1e-3)):
    saved = torch.load(OUT / f"base{seed}.pt")
    scale = saved["scale"]
    (train_w, train_nu), (val_w, val_nu), (test_w, test_nu) = load([90]), load([91]), load([99])
    middle, spread = np.log(train_nu).mean(), np.log(train_nu).std()
    order = np.random.default_rng(seed).permutation(len(train_w))
    tensor = lambda a: torch.tensor(a, device=DEVICE, dtype=torch.float32)

    def data(w, nu, kind):  # one snapshot (or one before/after pair) from each flow
        return tensor(w[:, 1] / scale), tensor((np.log(nu) - middle) / spread if kind == "thick" else w[:, 2] / scale)

    def error(guess, truth, kind):
        if kind == "thick":  # mean miss in the logarithm of the thickness
            return float((guess - truth).abs().mean() * spread)
        return float(((guess - truth).flatten(1).norm(dim=1) / truth.flatten(1).norm(dim=1)).mean())

    results = []
    for kind in ("thick", "next"):
        x, y = data(train_w[order], train_nu[order], kind)
        x_val, y_val = data(val_w[:100], val_nu[:100], kind)
        x_test, y_test = data(test_w, test_nu, kind)
        # the lazy answer: always say the middle thickness, or say nothing will change
        floor = error(torch.zeros_like(y_test) if kind == "thick" else x_test, y_test, kind)
        for n in shots:
            for arm in ("base", "zero"):
                best = None
                for lr in rates:
                    torch.manual_seed(seed * 100 + n)
                    np.random.seed(seed * 100 + n)
                    base = Base()
                    if arm == "base":
                        base.load_state_dict(saved["model"])
                    model = Job(base, kind).to(DEVICE)
                    step = trainer(model, lr, steps)
                    for _ in range(steps):
                        i = torch.randint(0, n, (min(n, 32),), device=DEVICE)
                        a, b = shift(x[i], y[i])
                        step(F.mse_loss(model(a), b))
                    with torch.no_grad():
                        val, test = error(model(x_val), y_val, kind), error(model(x_test), y_test, kind)
                    if best is None or val < best["val"]:
                        best = dict(job=kind, n=n, arm=arm, test=test, val=val, lr=lr, floor=floor)
                results.append(best)
                print(f"{kind:5s}  {n:3d} examples  {'head start' if arm == 'base' else 'from zero '}  error {best['test']:.3f}", flush=True)
    (OUT / f"jobs{seed}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pretrain", "jobs"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, help="default: 8000 for pretrain, 600 for jobs")
    ap.add_argument("--shots", type=int, nargs="+", default=[10, 30, 100, 300])
    ap.add_argument("--bad-addresses", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.what == "pretrain":
        pretrain(a.seed, a.steps or 8000, a.bad_addresses)
    else:
        jobs(a.seed, a.shots, a.steps or 600)
