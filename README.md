<p align="center"><img src="assets/banner.png" alt="A flow with 60 percent of its tiles hidden, and the same flow with the holes filled in by the model" width="100%"></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-b7f34a">
</p>

A foundation model first learns from a simple game on lots of data, with no labels. Then the same model learns new jobs from a few examples. These two small experiments try that idea on a laptop.

They are the experiments from the video *Foundation Models Explained*.

1. **Holes.** A small transformer sees pictures of swirling flows with 60% of the tiles hidden, and learns to fill the holes. Then it gets two new jobs: say how thick the fluid is, and draw the flow half a second later.
2. **Orbits.** A small transformer reads a planet's path and learns to predict the next position. Then we ask it for something it was never told: how strongly the star pulls.

Each time we compare it with the same network, on the same examples, starting from zero.

## Results

<p align="center"><img src="assets/result.png" alt="Error against number of examples for three jobs, with a head start and from zero" width="100%"></p>

Averages of 3 separate runs. Lower is better.

**Holes.** Thickness: average miss on a logarithmic scale (always guessing the middle gives 0.83). Next half second: error as a share of the answer (saying "nothing changes" gives 38.6%).

| Examples | Thickness, head start | Thickness, from zero | Next, head start | Next, from zero |
|---|---|---|---|---|
| 10 | 0.459 | 0.538 | 27.2% | 32.8% |
| 30 | 0.354 | 0.373 | 20.1% | 23.3% |
| 100 | 0.232 | 0.296 | 16.3% | 18.1% |
| 300 | 0.215 | 0.264 | 15.3% | 17.2% |

On average, the head start with 100 examples did at least as well as from zero with 300. But look at the dots: one of our three bases (seed 1) was weaker at filling holes, and it lost the drawing job at 30, 100 and 300 examples. A head start is only as good as the base.

**Orbits.** We also fit the best rule of the form *pull = C · mass^a · distance^b* to the model's answers. Newton's law has a = 1 and b = −2.

| Examples | Typical miss, knows orbits | Rule | Typical miss, from zero | Rule |
|---|---|---|---|---|
| 10 | 42% | a = 0.25, b = −1.60 | 66% | a = −0.03, b = −1.40 |
| 100 | 12% | a = 0.81, b = −1.98 | 44% | a = 0.12, b = −1.92 |
| 1,000 | 4.6% | a = 0.95, b = −2.00 | 22% | a = 0.53, b = −2.00 |

The raw numbers of every run are in `results/`.

## Try it

```bash
git clone https://github.com/maghasemi/foundation-model-demos.git
cd foundation-model-demos
pip install -r requirements.txt

# orbits: needs no data
python orbits.py pretrain
python orbits.py pull

# holes: make the flows first
python flows.py
python holes.py pretrain
python holes.py jobs
```

`--seed 1` and `--seed 2` give the other two runs. On our Mac (using its graphics chip) each pretraining took between 5 and 11 minutes, and the solver needs about a quarter of a second per flow for 6,600 flows, shared between 4 processor cores. For a quick look, make it shorter:

```bash
python orbits.py pretrain --steps 500
python orbits.py pull --shots 10 100
```

| File | What it does |
|---|---|
| `flows.py` | the classic solver that makes the flows, in plain numpy |
| `holes.py` | experiment 1: hide and guess, then two new jobs |
| `orbits.py` | experiment 2: predict the path, then give the pull |
| `plot_results.py` | draws the picture above; `python plot_results.py out` draws your own runs |

Your numbers can differ a little from ours, because graphics chips round differently.

## The bug that taught us something

In our first version the network got a small random number pattern as the address of each tile. For more than 2,000 steps it learned nothing. We then wrote each address as waves across the picture, so nearby tiles have similar addresses, and it started learning at once. See the old version with `python holes.py pretrain --bad-addresses`. In the end it does catch up.

## What this does not show

- **These are tiny models.** Real foundation models are vastly bigger. Three runs show a tendency, not a proof.
- **The orbit test is not a repeat of the 2025 study** by Vafa et al. (below), and does not contradict it. They found that a model with near-perfect orbits had not found Newton's law. We have one planet and one star, and we ask for the acceleration, not the force. The distance is part of the input, so that half of the law is easy. The star's mass is the hard part.
- **Close to the law is not the same as understanding it.** We only tested orbits like the ones it trained on.
- **The new jobs are close to the old game.** The flows in both steps come from the same solver.

## Further reading

- Bommasani et al. (2021). [On the Opportunities and Risks of Foundation Models](https://arxiv.org/abs/2108.07258).
- He et al. (2021). [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377). The hide-and-guess game for pictures.
- Vafa et al. (2025). [What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models](https://arxiv.org/abs/2507.06952).
- Li et al. (2021). [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895). The forcing of our flows comes from here.

## License

[MIT](LICENSE)
