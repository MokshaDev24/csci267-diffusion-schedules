"""A reproducible, CPU-only experiment in scheduling a Gaussian diffusion sampler."""
import argparse
import csv
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path

HALF_PI = math.pi / 2
CENTERS = [i / 10 for i in range(11)]
WIDTH = 0.105
TRAIN_SIZE = 8192
EVAL_SIZE = 8192
BUDGETS = (4, 8, 16)
SEEDS = (11, 23, 37, 53, 71)
WARPS = (0.33, 0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
TASKS = {"ellipse": (3.0, 0.35), "circle": (1.0, 1.0)}

def dataset(seed, deviations, size):
    rng = random.Random(seed)
    return [tuple(rng.gauss(0, s) for s in deviations) for _ in range(size)]

def moments(data):
    n = len(data)
    mx, my = (sum(a) / n for a in zip(*data))
    vx = sum((x - mx)**2 for x, y in data) / n
    vy = sum((y - my)**2 for x, y in data) / n
    c = sum((x - mx)*(y - my) for x, y in data) / n
    return (mx, my), (vx, vy, c)

def features(angle):
    u = angle / HALF_PI
    envelope = math.sin(2 * angle)
    return [envelope * math.exp(-0.5*((u-center)/WIDTH)**2) for center in CENTERS]

def solve(matrix, rhs):
    """Solve a small ridge system with partial pivoting."""
    n = len(rhs)
    aug = [row[:] + [y] for row, y in zip(matrix, rhs)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(aug[i][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        if abs(scale) < 1e-12:
            raise ArithmeticError("Singular ridge system")
        aug[col] = [v/scale for v in aug[col]]
        for row in range(n):
            if row != col:
                factor = aug[row][col]
                aug[row] = [v - factor*w for v, w in zip(aug[row], aug[col])]
    return [row[-1] for row in aug]

def fit_denoiser(train, seed):
    """Fit the output layer of a radial-basis network by velocity MSE."""
    rng = random.Random(seed)
    count = len(CENTERS)
    gram = [[[0.0]*count for _ in range(count)] for _ in range(2)]
    rhs = [[0.0]*count for _ in range(2)]
    for i in range(65):
        angle = HALF_PI * i / 64
        cs, sn = math.cos(angle), math.sin(angle)
        phi = features(angle)
        xx, xv = [0.0, 0.0], [0.0, 0.0]
        for _ in range(1024):
            sample = rng.choice(train)
            for j, clean in enumerate(sample):
                noise = rng.gauss(0, 1)
                noisy = cs * clean + sn * noise
                velocity = cs * noise - sn * clean
                xx[j] += noisy**2
                xv[j] += noisy * velocity
        for j in range(2):
            for a in range(count):
                rhs[j][a] += phi[a] * xv[j]
                for b in range(count):
                    gram[j][a][b] += phi[a]*phi[b]*xx[j]
    for j in range(2):
        for k in range(count):
            gram[j][k][k] += 0.01
    return [solve(g, b) for g, b in zip(gram, rhs)]

def angle_grid(steps, warp):
    return [math.atan2(warp*math.sin(HALF_PI*i/steps), math.cos(HALF_PI*i/steps))
            for i in range(steps, -1, -1)]

def scales_on_grid(grid, predict_slopes):
    """Each axis has a linear velocity predictor, so a step scales that axis."""
    result = [1.0, 1.0]
    for start, end in zip(grid, grid[1:]):
        delta = start - end
        for j, slope in enumerate(predict_slopes(start)):
            result[j] *= math.cos(delta) - math.sin(delta) * slope
    return result

def best_warp(steps, variances):
    """Score prespecified grids under a Gaussian proxy fitted to training data."""
    def proxy(angle):
        cs, sn = math.cos(angle), math.sin(angle)
        return [cs*sn*(1-v)/(cs*cs*v + sn*sn) for v in variances]
    def loss(warp):
        scales = scales_on_grid(angle_grid(steps, warp), proxy)
        return sum((abs(s)-math.sqrt(v))**2 for s, v in zip(scales, variances))
    return min(WARPS, key=loss)

def gaussian_w2(a, b):
    """Exact W2 for two fitted 2D Gaussians with full covariance matrices."""
    am, (ax, ay, ac) = a
    bm, (bx, by, bc) = b
    detprod = max(0.0, (ax*ay-ac*ac)*(bx*by-bc*bc))
    root_trace = math.sqrt(max(0.0, ax*bx+ay*by+2*ac*bc+2*math.sqrt(detprod)))
    return math.sqrt(max(0.0, math.dist(am, bm)**2+ax+ay+bx+by-2*root_trace))

def run_case(seed, name, deviations):
    data = dataset(seed*100+1, deviations, TRAIN_SIZE)
    val = dataset(seed*100+2, deviations, EVAL_SIZE)
    test = dataset(seed*100+3, deviations, EVAL_SIZE)
    noise = dataset(seed*100+4, (1.0, 1.0), EVAL_SIZE)
    _, (vx, vy, _) = moments(data)
    fit_start = time.perf_counter()
    weights = fit_denoiser(data, seed*100+5)
    fit_time = time.perf_counter() - fit_start
    def slopes(angle):
        phi = features(angle)
        return [sum(w*h for w, h in zip(row, phi)) for row in weights]
    rows = []
    val_mom, test_mom = moments(val), moments(test)
    for steps in BUDGETS:
        chosen = best_warp(steps, [vx, vy])
        for method, warp in (("uniform", 1.0), ("spectral", chosen)):
            scales = scales_on_grid(angle_grid(steps, warp), slopes)
            samples = [(x*scales[0], y*scales[1]) for x,y in noise]
            generated = moments(samples)
            rows.append(dict(task=name, seed=seed, steps=steps, method=method, warp=warp,
                             validation_w2=gaussian_w2(generated,val_mom),
                             test_w2=gaussian_w2(generated,test_mom),
                             test_sd_x_error=abs(math.sqrt(generated[1][0])-math.sqrt(test_mom[1][0])),
                             test_sd_y_error=abs(math.sqrt(generated[1][1])-math.sqrt(test_mom[1][1])),
                             scale_x=scales[0], scale_y=scales[1], fit_seconds=fit_time))
    return rows

def run_all():
    return [row for name, sd in TASKS.items() for seed in SEEDS for row in run_case(seed,name,sd)]

def summary(rows):
    result = []
    for name in TASKS:
        for steps in BUDGETS:
            for method in ('uniform', 'spectral'):
                group = [r for r in rows if (r['task'], r['steps'], r['method'])==(name,steps,method)]
                vals = [r['test_w2'] for r in group]
                result.append(dict(task=name, steps=steps, method=method, mean=statistics.mean(vals),
                                   sd=statistics.stdev(vals), warps=[r['warp'] for r in group],
                                   x_err=statistics.mean(r['test_sd_x_error'] for r in group),
                                   y_err=statistics.mean(r['test_sd_y_error'] for r in group)))
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = run_all()
    with (out/'runs.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    data = dict(summary=summary(rows), python=platform.python_version(), machine=platform.machine(),
                system=platform.system(), elapsed_seconds=time.perf_counter()-start)
    (out/'summary.json').write_text(json.dumps(data,indent=2)+'\n')
    for r in data['summary']:
        print(f"{r['task']:7} {r['steps']:2} {r['method']:8} {r['mean']:.4f} +/- {r['sd']:.4f}")

if __name__ == '__main__':
    main()
