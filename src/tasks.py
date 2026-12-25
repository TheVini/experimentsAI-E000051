"""Four synthetic sequence tasks, generated deterministically. Each returns (inputs (T, d), targets (T,)) with the split
train = [0, 5000), val = [5000, 7000), test = [7000, 10000) of one continuous sequence (state carried across splits)."""
import functools

import numpy as np

N, TRAIN, VAL = 10000, 5000, 7000
WASHOUT = 200


def rossler(horizon=10, seed=5):
    """Rossler (a 0.2, b 0.2, c 5.7), RK4 dt 0.02, sampled every 10 steps (0.2 time units); input x, y, z; predict x(t + horizon samples)."""
    rng = np.random.default_rng(seed)
    f = lambda v: np.array([-v[1] - v[2], v[0] + 0.2 * v[1], 0.2 + v[2] * (v[0] - 5.7)])
    v = np.array([1.0, 1.0, 0.0]) + 0.1 * rng.standard_normal(3)
    out = np.zeros((N + horizon + 1000, 3))
    dt = 0.02
    for i in range(len(out)):
        for _ in range(10):
            k1 = f(v); k2 = f(v + dt / 2 * k1); k3 = f(v + dt / 2 * k2); k4 = f(v + dt * k3)
            v = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i] = v
    s = out[1000:]
    return s[:N], s[horizon:horizon + N, 0]


def henon(horizon=2, seed=6):
    """Henon map x_{n+1} = 1 - 1.4 x_n^2 + 0.3 x_{n-1}; the input is x_n only; predict x_{n + horizon} (a polynomial function of x_n and x_{n-1})."""
    rng = np.random.default_rng(seed)
    x = np.zeros(N + horizon + 1100)
    x[0], x[1] = 0.1 * rng.standard_normal(2)
    for n in range(1, len(x) - 1):
        x[n + 1] = 1 - 1.4 * x[n] ** 2 + 0.3 * x[n - 1]
    s = x[1000:]
    return s[:N, None], s[horizon:horizon + N]


def mso8(horizon=20, seed=7):
    """Eight superimposed sinusoids (frequencies 0.2, 0.311, 0.42, 0.51, 0.63, 0.74, 0.85, 0.97 rad per step) with random phases; predict s(t + horizon)."""
    rng = np.random.default_rng(seed)
    fr = np.array([0.2, 0.311, 0.42, 0.51, 0.63, 0.74, 0.85, 0.97])
    ph = rng.uniform(0, 2 * np.pi, 8)
    t = np.arange(N + horizon)
    s = np.sin(t[:, None] * fr[None, :] + ph[None, :]).sum(1)
    return s[:N, None], s[horizon:horizon + N]


TASKS = {"rossler": rossler, "henon": henon, "mso8": mso8}


@functools.lru_cache(maxsize=None)
def load(task, data_seed=None):
    """data_seed None: the fixed tuning sequence of version 1 (seeds 1-4); otherwise a newly generated sequence."""
    u, y = TASKS[task]() if data_seed is None else TASKS[task](seed=data_seed)
    mu, sd = u[:TRAIN].mean(0), u[:TRAIN].std(0) + 1e-9
    ym, ys = y[:TRAIN].mean(), y[:TRAIN].std() + 1e-9
    return ((u - mu) / sd).astype(np.float64), ((y - ym) / ys).astype(np.float64)


def nrmse(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2) / np.var(y)))
