"""Simulated data : one disk per image, with radius r and intensity a. The law of (r, a) is known."""

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

IMG = 32
TRUE = dict(mu_r=7.0, sd_r=1.5, mu_a=0.6, sd_a=0.12, rho=0.6)
STATS = ["mean_r", "sd_r", "mean_a", "sd_a", "rho"]
_YY, _XX = np.meshgrid(np.arange(IMG), np.arange(IMG), indexing="ij")


def sample_params(n, rng):
    """(r, a) ~ bivariate normal (truncated to r in [3, 12], a in [0.2, 1]). The center is uniform,
    it's a nuisance parameter."""
    sr, sa, rho = TRUE["sd_r"], TRUE["sd_a"], TRUE["rho"]
    cov = [[sr ** 2, rho * sr * sa], [rho * sr * sa, sa ** 2]]
    p = rng.multivariate_normal([TRUE["mu_r"], TRUE["mu_a"]], cov, size=n)
    r, a = np.clip(p[:, 0], 3, 12), np.clip(p[:, 1], 0.2, 1.0)
    cx, cy = rng.uniform(r + 1, IMG - 1 - r), rng.uniform(r + 1, IMG - 1 - r)
    return dict(r=r, a=a, cx=cx, cy=cy)


def render(p):
    """Disk with a soft border of 1 pixel, values are in [0, a]."""
    d = np.sqrt((_XX[None] - p["cx"][:, None, None]) ** 2 + (_YY[None] - p["cy"][:, None, None]) ** 2)
    return (p["a"][:, None, None] * np.clip(p["r"][:, None, None] + 0.5 - d, 0, 1)).astype(np.float32)


def make_disks(n, seed):
    """Return (images (n, 1, 32, 32) in [-1, 1], parameters)."""
    p = sample_params(n, np.random.default_rng(seed))
    return torch.tensor(render(p)).unsqueeze(1) * 2 - 1, p


def to01(x):
    """Tensor (n, 1, H, W) in [-1, 1] -> numpy array (n, H, W) in [0, 1]."""
    return ((x + 1) / 2).squeeze(1).detach().cpu().numpy()


def estimate(imgs01):
    """Simple estimator. a_hat is the median of the brightest pixels, r_hat = sqrt(area / pi) where
    area is the number of pixels above a_hat / 2. The image is valid if we find exactly one disk."""
    n = len(imgs01)
    r_hat, a_hat, valid = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
    for i, im in enumerate(imgs01):
        m = im.max()
        if m < 0.1:
            continue
        a = np.median(im[im > 0.8 * m])
        mask = im > a / 2
        _, k = ndimage.label(mask)
        if k != 1 or mask.sum() < 9:
            continue
        a_hat[i], r_hat[i], valid[i] = a, np.sqrt(mask.sum() / np.pi), True
    return r_hat, a_hat, valid


def summary(r, a):
    if len(r) < 3:
        return {k: np.nan for k in STATS}
    return dict(mean_r=r.mean(), sd_r=r.std(ddof=1), mean_a=a.mean(), sd_a=a.std(ddof=1),
                rho=np.corrcoef(r, a)[0, 1])


def bootstrap(r, a, B=1000, seed=0):
    """95 % confidence interval (percentile bootstrap) for each statistic."""
    if len(r) < 3:
        nan = pd.Series(summary(r, a))
        return nan, nan
    rng = np.random.default_rng(seed)
    stats = pd.DataFrame([summary(r[idx], a[idx]) for idx in rng.integers(0, len(r), (B, len(r)))])
    return stats.quantile(0.025), stats.quantile(0.975)
