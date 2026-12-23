"""Makes the training pictures: swirling 2D flows, each with its own random thickness (viscosity).

    python flows.py            6,600 flows, saved in out/flows (uses several processor cores)

A classic solver in plain numpy: 2D Navier-Stokes in a periodic box, solved with Fourier transforms.
The forcing follows the FNO paper (Li et al. 2021).
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np

THIN, THICK = 2e-4, 5e-3  # from runny to syrupy, spread evenly on a log scale
OUT = Path(__file__).parent / "out" / "flows"
# part number -> how many flows. 0-7: the guessing game. 90: examples for the new jobs. 91: choosing the learning rate. 99: test.
PARTS = {**{p: 750 for p in range(8)}, 90: 300, 91: 100, 99: 200}


def wavenumbers(n):
    k = np.fft.fftfreq(n, d=1.0 / n)
    return np.meshgrid(k, k, indexing="xy")


def random_start(n, seed, alpha=2.5, tau=12.0):
    """A random smooth field, scaled so its largest value is 1."""
    rng = np.random.default_rng(seed)
    kx, ky = wavenumbers(n)
    size = (4 * np.pi**2 * (kx**2 + ky**2) + tau**2) ** (-alpha / 2)
    size[0, 0] = 0
    waves = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * size
    f = np.real(np.fft.ifft2(waves)) * n * n
    return (f / (np.abs(f).max() + 1e-12)).astype(np.float32)


def simulate(start, times, nu):
    """Run the solver from `start` (n x n) and return the flow at each of `times`."""
    n = start.shape[-1]
    kx, ky = wavenumbers(n)
    k2 = 4 * np.pi**2 * (kx**2 + ky**2)
    k2_safe = k2.copy()
    k2_safe[0, 0] = 1.0
    # Products of waves create waves too fine for the grid. These two masks remove them.
    dealias = (np.abs(kx) <= n / 3) & (np.abs(ky) <= n / 3)
    smooth = np.exp(-36 * ((np.abs(kx) / (n / 2)) ** 36 + (np.abs(ky) / (n / 2)) ** 36))
    x = np.arange(n) / n
    X, Y = np.meshgrid(x, x, indexing="xy")
    force = np.fft.fft2(0.1 * (np.sin(2 * np.pi * (X + Y)) + np.cos(2 * np.pi * (X + Y))))

    def push(wh):
        """Forcing minus transport, and the top speed (used to pick a safe time step)."""
        psi = wh / k2_safe
        psi[0, 0] = 0
        u = np.real(np.fft.ifft2(2j * np.pi * ky * psi))
        v = np.real(np.fft.ifft2(-2j * np.pi * kx * psi))
        wx = np.real(np.fft.ifft2(2j * np.pi * kx * wh))
        wy = np.real(np.fft.ifft2(2j * np.pi * ky * wh))
        return force - np.fft.fft2(u * wx + v * wy) * dealias, max(np.abs(u).max(), np.abs(v).max())

    wh, t, out = np.fft.fft2(start.astype(np.float64)), 0.0, []
    for stop in times:
        while t < stop - 1e-12:
            a, speed = push(wh)
            h = min(1e-2, 0.5 / (n * speed + 1e-9), stop - t)
            E = np.exp(-nu * k2 * h / 2)  # viscosity is solved exactly
            a = h * a
            b = h * push(E * (wh + a / 2))[0]
            c = h * push(E * wh + b / 2)[0]
            d = h * push(E * E * wh + E * c)[0]
            wh = (E * E * wh + (E * E * a + 2 * E * (b + c) + d) / 6) * smooth
            t += h
        out.append(np.real(np.fft.ifft2(wh)))
    return np.array(out, dtype=np.float32)


def make_part(part, count=None):
    """Save one file: w = (flows, 5 moments, 64, 64) at 0.5, 1, 1.5, 2 and 2.5 seconds, nu = the thickness of each flow."""
    file = OUT / f"p{part:02d}.npz"
    if file.exists():
        return
    total = PARTS[part]
    nu = np.exp(np.random.default_rng(90000 + part).uniform(np.log(THIN), np.log(THICK), total))[:count]
    w = [simulate(5.0 * random_start(64, 500000 + 1000 * part + i), np.linspace(0, 2.5, 6)[1:], nu[i]) for i in range(len(nu))]
    np.savez(file, w=np.array(w, np.float32), nu=nu.astype(np.float32))
    print(f"part {part}: {len(nu)} flows", flush=True)


def load(parts):
    files = [np.load(OUT / f"p{p:02d}.npz") for p in parts]
    return np.concatenate([f["w"] for f in files]), np.concatenate([f["nu"] for f in files])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=4)
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(ap.parse_args().cores) as pool:
        pool.map(make_part, PARTS, chunksize=1)
