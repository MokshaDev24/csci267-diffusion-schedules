"""Four-step robustness check with an independently trained PyTorch denoiser."""
import argparse
import csv
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from experiment import TASKS, TRAIN_SIZE, EVAL_SIZE, best_warp, angle_grid

CHECK_SEEDS = (101, 113, 127, 139, 151)
UPDATES = 800
BATCH = 256
RATE = 0.002
HIDDEN = 32


class VelocityNet(nn.Module):
    """Predict both velocity coordinates from the noisy point and noise angle."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4, HIDDEN), nn.SiLU(),
                                    nn.Linear(HIDDEN, HIDDEN), nn.SiLU(),
                                    nn.Linear(HIDDEN, 2))

    def forward(self, x, theta):
        inputs = torch.cat((x, theta.sin(), theta.cos()), dim=1)
        return (2 * theta).sin() * self.layers(inputs)


def stream(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def noisy_examples(clean, generator):
    eps = torch.randn(clean.shape, generator=generator)
    angle = torch.rand((len(clean), 1), generator=generator) * (math.pi / 2)
    noisy = angle.cos() * clean + angle.sin() * eps
    velocity = angle.cos() * eps - angle.sin() * clean
    return noisy, angle, velocity


def covariance(x):
    centered = x.double() - x.double().mean(0)
    return centered.T @ centered / len(x)


def symmetric_sqrt(matrix):
    values, vectors = torch.linalg.eigh(matrix)
    return (vectors * values.clamp_min(0).sqrt()) @ vectors.T


def moment_w2(x, y):
    """Compute fitted-Gaussian W2 with symmetric matrix square roots."""
    a, b = covariance(x), covariance(y)
    root = symmetric_sqrt(a)
    cross = symmetric_sqrt(root @ b @ root)
    offset = (x.double().mean(0) - y.double().mean(0)).square().sum()
    return float((offset + (a+b-2*cross).trace()).clamp_min(0).sqrt())


@torch.no_grad()
def sample(model, initial, steps, warp):
    state = initial.clone()
    grid = angle_grid(steps, warp)
    for start, end in zip(grid, grid[1:]):
        angle = torch.full((len(state), 1), start, dtype=state.dtype)
        delta = start-end
        state = math.cos(delta)*state - math.sin(delta)*model(state, angle)
    return state


def neural_run(seed, name, deviations):
    torch.manual_seed(seed)
    scale = torch.tensor(deviations)
    train = torch.randn((TRAIN_SIZE, 2), generator=stream(seed*10+1))*scale
    valid = torch.randn((EVAL_SIZE, 2), generator=stream(seed*10+2))*scale
    test = torch.randn((EVAL_SIZE, 2), generator=stream(seed*10+3))*scale
    initial = torch.randn((EVAL_SIZE, 2), generator=stream(seed*10+4))
    generator = stream(seed*10+5)
    vx, va, target = noisy_examples(valid, stream(seed*10+6))
    model = VelocityNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    val_losses = {}
    start = time.perf_counter()
    for update in range(UPDATES+1):
        if update in (0, 200, 400, UPDATES):
            with torch.no_grad():
                val_losses[update] = (model(vx,va)-target).square().mean().item()
        if update == UPDATES:
            break
        batch = train[torch.randint(len(train),(BATCH,),generator=generator)]
        x, angle, v = noisy_examples(batch, generator)
        loss = (model(x, angle)-v).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    fit_seconds = time.perf_counter()-start
    chosen = best_warp(4, train.var(dim=0,unbiased=False).tolist())
    rows = []
    for method, k in [('uniform',1.0),('spectral',chosen)]:
        generated = sample(model,initial,4,k)
        axis_err = (generated.std(0,unbiased=False)-test.std(0,unbiased=False)).abs()
        rows.append(dict(task=name,seed=seed,method=method,warp=k,
                         test_w2=moment_w2(generated,test),x_error=axis_err[0].item(),
                         y_error=axis_err[1].item(),fit_seconds=fit_seconds,
                         **{f'validation_mse_{step}':v for step,v in val_losses.items()}))
    return rows


def neural_comparison():
    torch.set_num_threads(1)
    return [r for name, dev in TASKS.items() for seed in CHECK_SEEDS
            for r in neural_run(seed,name,dev)]


def neural_summary(rows):
    for name in TASKS:
        for method in ('uniform','spectral'):
            subset = [r for r in rows if r['task']==name and r['method']==method]
            w2 = [r['test_w2'] for r in subset]
            print(f"{name:7} {method:8}  W2 {statistics.mean(w2):.4f} +/- {statistics.stdev(w2):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'))
    dest = parser.parse_args().out
    dest.mkdir(parents=True,exist_ok=True)
    start = time.perf_counter()
    rows = neural_comparison()
    elapsed = time.perf_counter()-start
    with (dest/'neural_runs.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    env = dict(torch=torch.__version__, python=platform.python_version(), platform=platform.machine(),
               device='cpu', threads=1, total_seconds=elapsed, steps=4, updates=UPDATES, batch=BATCH,
               learning_rate=RATE, seed_list=CHECK_SEEDS, parameters=sum(p.numel() for p in VelocityNet().parameters()))
    (dest/'neural_environment.json').write_text(json.dumps(env,indent=2)+'\n')
    neural_summary(rows)


if __name__=='__main__':
    main()
