"""Experiment 2: a model that knows orbits. Does it know gravity?

    python orbits.py pretrain       reads a planet's path and predicts the next position
    python orbits.py pull           then it must give the star's pull, after 10, 100 and 1000 examples

The idea comes from Vafa et al. (ICML 2025). This is a tiny version, not a repeat: one planet, one star at the centre.
The star's mass and the orbit's shape are random and never told to the model.
We ask for the pull (acceleration), because the planet's own mass does not show in its path.
Add --seed 1 or --seed 2 for the other two runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
LENGTH, DT, WIDTH = 64, 0.05, 128  # 64 points per path, one every 0.05 years
SKIP = 8  # the first points are not scored: too little path to work out the star's mass
CENTRE, SPREAD = 2.7, 1.2  # used to rescale the logarithm of the pull
OUT = Path(__file__).parent / "out"


def systems(count, seed):
    """Exact Kepler orbits: paths (count, 65, 2) in AU and star masses (count,) in Suns."""
    rng = np.random.default_rng(seed)
    mass = rng.uniform(0.5, 2, count)
    size = rng.uniform(0.8, 3, count)
    ecc = rng.uniform(0, 0.6, count)
    turn = rng.uniform(0, 2 * np.pi, count)
    way = rng.choice([-1, 1], count)
    start = rng.uniform(0, 2 * np.pi, count)
    m = start[:, None] + 2 * np.pi * np.sqrt(mass / size**3)[:, None] * DT * np.arange(LENGTH + 1)
    E = m + ecc[:, None] * np.sin(m)
    for _ in range(30):  # Kepler's equation, solved with Newton's method
        E = E - (E - ecc[:, None] * np.sin(E) - m) / (1 - ecc[:, None] * np.cos(E))
    x = size[:, None] * (np.cos(E) - ecc[:, None])
    y = (size * np.sqrt(1 - ecc * ecc) * way)[:, None] * np.sin(E)
    c, s = np.cos(turn)[:, None], np.sin(turn)[:, None]
    return np.stack([c * x - s * y, s * x + c * y], -1).astype(np.float32), mass.astype(np.float32)


def pull_size(path, mass):
    """Newton's law, in AU per year squared"""
    return 4 * np.pi**2 * mass[:, None] / np.linalg.norm(path, axis=-1) ** 2


class Net(nn.Module):
    """A small transformer that only looks back along the path."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(2 + 32, WIDTH)
        self.pos = nn.Parameter(torch.randn(1, LENGTH, WIDTH) * 0.1)
        self.register_buffer("fr", torch.randn(16, 2, generator=torch.Generator().manual_seed(3)) * 1.5)
        layer = nn.TransformerEncoderLayer(WIDTH, 4, WIDTH * 4, 0.0, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(WIDTH)
        self.step = nn.Linear(WIDTH, 2)
        self.force = nn.Linear(WIDTH, 3)

    def features(self, p):
        n = p.shape[1]
        waves = p @ self.fr.T
        h = self.inp(torch.cat([p, waves.sin(), waves.cos()], -1)) + self.pos[:, :n]
        no_peeking = torch.triu(torch.full((n, n), float("-inf"), device=p.device), 1)
        return self.norm(self.body(h, mask=no_peeking))

    def forward(self, p):
        """the next position"""
        return p + self.step(self.features(p)) * 0.5

    def pull(self, p):
        """logarithm of the pull (rescaled), and its direction"""
        return self.force(self.features(p))


def pretrain(seed, steps):
    torch.manual_seed(seed)
    model = Net().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.05)
    paths = torch.tensor(systems(200000, 100 + seed)[0], device=DEVICE)
    check = torch.tensor(systems(500, 9)[0], device=DEVICE)

    def report(s):
        with torch.no_grad():
            miss = (model(check[:, :-1]) - check[:, 1:]).norm(dim=-1)[:, SKIP:].mean()
        move = (check[:, 1:] - check[:, :-1]).norm(dim=-1)[:, SKIP:].mean()
        print(f"step {s:5d}  next position is off by {miss:.4f} AU (a typical move is {move:.2f} AU)", flush=True)

    for s in range(steps):
        if s % 500 == 0:
            report(s)
        x = paths[torch.randint(0, len(paths), (256,), device=DEVICE)]
        loss = ((model(x[:, :-1]) - x[:, 1:]) ** 2).mean() * 1000
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
    report(steps)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, OUT / f"orbit{seed}.pt")


def law_behind(pred, distance, mass):
    """The best rule of the form  pull = C * mass^a * distance^b.  Newton: a = 1, b = -2."""
    columns = [np.ones(distance.size), np.log(np.repeat(mass, distance.shape[1])), np.log(distance.ravel())]
    fit, *_ = np.linalg.lstsq(np.stack(columns, 1), pred.ravel(), rcond=None)
    return float(fit[1]), float(fit[2])


def learn_pull(seed, shots, steps, rates=(1e-4, 3e-4, 1e-3)):
    saved = torch.load(OUT / f"orbit{seed}.pt")

    def examples(path, mass):
        p = path[:, :-1]
        to_star = -p / np.linalg.norm(p, axis=-1, keepdims=True)
        size = (np.log(pull_size(p, mass))[..., None] - CENTRE) / SPREAD
        target = np.concatenate([size, to_star], -1)
        return [torch.tensor(a, device=DEVICE, dtype=torch.float32) for a in (p, target)]

    def typical_miss(guess, truth):  # 0.10 = off by about 10%
        return float(np.exp((guess[:, SKIP:, 0] - truth[:, SKIP:, 0]).abs().mean().item() * SPREAD) - 1)

    x_val, y_val = examples(*systems(200, 21))
    test_path, test_mass = systems(500, 22)
    x_test, y_test = examples(test_path, test_mass)
    distance = np.linalg.norm(test_path[:, SKIP:-1], axis=-1)
    results = []
    for n in shots:
        x, y = examples(*systems(n, 5000 + 10 * seed + n))
        for arm in ("base", "zero"):
            best = None
            for lr in rates:
                torch.manual_seed(seed + 50)
                model = Net()
                if arm == "base":
                    model.load_state_dict(saved)
                model.to(DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
                plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
                for _ in range(steps):
                    i = torch.randint(0, n, (min(n, 64),), device=DEVICE)
                    loss = F.mse_loss(model.pull(x[i])[:, SKIP:], y[i][:, SKIP:])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    plan.step()
                with torch.no_grad():
                    val = typical_miss(model.pull(x_val), y_val)
                if best is None or val < best[0]:
                    best = (val, lr, model)
            with torch.no_grad():
                guess = best[2].pull(x_test)
            a, b = law_behind(guess[:, SKIP:, 0].cpu().numpy() * SPREAD + CENTRE, distance, test_mass)
            results.append(dict(n=n, arm=arm, miss=typical_miss(guess, y_test), lr=best[1], mass_power=a, dist_power=b))
            name = "knows orbits" if arm == "base" else "from zero   "
            print(f"{n:4d} examples  {name}  off by {results[-1]['miss']:.1%}  law: mass^{a:.2f} * distance^{b:.2f}", flush=True)
    print("Newton:                                     mass^1.00 * distance^-2.00")
    (OUT / f"force{seed}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pretrain", "pull"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, help="default: 8000 for pretrain, 500 for pull")
    ap.add_argument("--shots", type=int, nargs="+", default=[10, 100, 1000])
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.what == "pretrain":
        pretrain(a.seed, a.steps or 8000)
    else:
        learn_pull(a.seed, a.shots, a.steps or 500)
