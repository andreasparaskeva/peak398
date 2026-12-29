"""Learn 32 pixel pairs and 320 votes from the MNIST training split."""

import sys
from base64 import b85encode

import numpy as np
from scipy.optimize import minimize

from mnist import PEAK, mnist, saved_camera

center = np.arange(784).reshape(28, 28)[6:22, 6:22].ravel()
pairs = np.arange(136, 648, 2)


def start(x, y):
    """Add the pixel that most reduces ridge regression error, then swap to convergence."""
    z = x[:, center].astype("f") / 255
    z -= z.mean(0)
    gram = z.T @ z / len(y) + .005 * np.eye(len(center))
    cross = (z.T @ np.eye(10, dtype="f")[y] / len(y)).astype(float)

    def choose(idx):
        u = gram[:, idx]
        proj = u @ np.linalg.inv(u[idx])
        residual = cross - proj @ cross[idx]
        variance = gram.diagonal() - (proj * u).sum(1)
        return np.argmax((residual**2).sum(1) / variance.clip(min=1e-8))

    sites = []
    for _ in range(32):
        sites.append(choose(sites))
    while True:
        old = sites.copy()
        for j in range(32):
            sites[j] = choose(sites[:j] + sites[j + 1:])
        if old == sites:
            return center[sites]


def scan(x, sites, active, bit=0):
    """Simulate a batch of images. Fixed masks ignore the previous reading."""
    v = np.empty((len(x), len(sites)), "B")
    rows = np.arange(len(x))
    for j, site in enumerate(sites):
        v[:, j] = x[rows, site + active * bit]
        bit = v[:, j] >> 7  # 0 below 128, 1 otherwise.
    return v


def votes(values, y, scale, limit):
    """Fit softmax regression. A common shift of all ten votes leaves the winner unchanged."""
    x = np.ascontiguousarray(values, dtype="f") / 255
    target = np.eye(10, dtype="f")[y]

    def objective(w):
        p = x @ w.astype("f").reshape(32, 10)
        p -= p.max(1, keepdims=True)
        s = p[np.arange(len(y)), y].sum(dtype=float)
        p = np.exp(p)
        z = p.sum(1, keepdims=True)
        loss = (np.log(z).sum(dtype=float) - s) / len(y) + 1e-5 * (w @ w)
        return loss, (x.T @ (p / z - target)).ravel() / len(y) + 2e-5 * w

    fit = minimize(objective, np.zeros(320), jac=True, method="L-BFGS-B",
                   options={"maxiter": 90, "ftol": 1e-8})
    raw = fit.x.reshape(32, 1, 10) / scale
    grid = np.rint(raw + np.linspace(-limit, limit, 42)[:, None]).clip(0, limit)
    return grid[np.arange(32), (grid - raw).var(2).argmin(1)].astype(int)


def move_sites(x, y, sites, w, active, rng):
    """Try replacing one pixel or pair at a time while keeping the weights fixed."""
    pool = pairs if active else center
    rows = np.arange(len(y))
    for j in rng.permutation(32):
        left = scan(x, sites[:j], active)
        prior = (left[:, -1:] >> 7) * active if j else 0
        values = x[rows[:, None], pool + prior]
        loss = []
        # Only the high bit affects later reads. Simulate both paths once per image.
        for bit in (0, 1):
            right = scan(x, sites[j + 1:], active, bit)
            scores = left @ w[:j] + right @ w[j + 1:]
            base = np.exp((scores - scores[rows, y, None]) * (.86 / 255))
            v = (128 * bit + np.arange(128)) * (.86 / 255)
            z = base @ np.exp(w[j, :, None] * v)
            loss.append(np.log(z) - w[j, y, None] * v)
        cost = np.hstack(loss)[rows[:, None], values].sum(0)
        cost[np.isin(pool, np.delete(sites, j))] = np.inf
        sites[j] = pool[cost.argmin()]


def refine(values, y, w, rng, scale, limit):
    """Change one vote or a pair of votes to reduce cross-entropy."""
    x = values.T.astype("f") * (scale / 255)
    scores = x.T @ w.astype("f")
    edits = np.stack([-x, x], 1).reshape(64, -1)

    def cost(d, p, c):
        return (np.log1p(p * np.expm1(d)) - (y == c) * d).sum(1)

    for c in rng.permutation(10):
        for _ in range(4):
            p = 1 / np.exp(scores - scores[:, c, None]).sum(1)
            new = w[:, c, None] + [-1, 1]
            single = cost(edits, p, c)
            single[((new < 0) | (new > limit)).ravel()] = np.inf
            top = single.argsort(kind="stable")[:10]
            # Try pairing the ten best single edits at distinct steps.
            a, b = top[np.array(np.tril_indices(10, -1))]
            double = cost(edits[a] + edits[b], p, c)
            double[a // 2 == b // 2] = np.inf
            k = double.argmin()
            if min(double[k], single[top[0]]) >= -.01:
                break
            best = [a[k], b[k]] if double[k] < single[top[0]] else [top[0]]
            for i in best:
                w[i // 2, c] += 2 * (i % 2) - 1
                scores[:, c] += edits[i]


def fit(x, y, active=True):
    rng = np.random.default_rng(17)
    sites = start(x, y)
    rng.shuffle(sites)
    if active:
        # Distinct even bases make repeat requests impossible on every path.
        sites = sites // 2 * 2
        for j, site in enumerate(sites):
            if site in sites[:j]:
                sites[j] = min(set(pairs) - set(sites), key=lambda p: abs(p - site))
    w = votes(scan(x, sites, active), y, .86, 4)
    sizes = [6144] + [4096] * 3 + [8192] * 3 + [16384] * 3 + [32768]
    for step, n in enumerate(sizes):
        batch = rng.choice(len(y), n, replace=False)
        a, b = x[batch], y[batch]
        if 1 <= step <= 8:
            move_sites(a, b, sites, w, active, rng)
        values = scan(a, sites, active)
        for _ in range(2 if step == 0 else 1):
            refine(values, b, w, rng, .86, 4)
    return sites, w


def baselines(x, y):
    """Fit all 21 fixed masks before loading any test images or labels."""
    optimized = fit(x, y, active=False)
    random_masks = []
    for seed in range(10):
        draw = np.random.default_rng(42 + seed)
        masks = [draw.choice(pool, 32, replace=False) for pool in (784, center)]
        for j, sites in enumerate(masks):
            rng = np.random.default_rng(202 + 2 * seed + j)
            values = x[:, sites]
            w = votes(values, y, 1.25, 2)
            for n in (6144, 6144, 8192, 16384, 16384, 32768):
                batch = rng.choice(len(y), n, replace=False)
                refine(values[batch], y[batch], w, rng, 1.25, 2)
            random_masks.append((sites, w))

    test, labels = mnist("test")

    def accuracy(sites, w):
        return ((test[:, sites] @ w).argmax(1) == labels).mean()

    scores = np.array([accuracy(*mask) for mask in random_masks]).reshape(10, 2)
    print(f"Optimized fixed   {accuracy(*optimized):.2%}")
    print(f"Random full       {scores[:, 0].mean():.2%}")
    print(f"Random center     {scores[:, 1].mean():.2%}")


if __name__ == "__main__":
    x, y = mnist("train")
    if "--baselines" in sys.argv:
        baselines(x, y)
    else:
        sites, w = fit(x, y)
        # Pack each pair index and its ten base-5 weights into one 32-bit word.
        words = (sites // 2 * 5**10 + w @ (5**np.arange(10))).astype("<u4")
        learned = b85encode(words.tobytes())
        print(learned.decode())
        if PEAK.exists():
            _, payload = saved_camera()
            print("Matches peak.py" if learned == payload else "Fit differs. peak.py is unchanged.")
