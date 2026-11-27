"""The four parts of the experiment : reference level, MNIST baseline, effect of N, SDEdit."""

import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .diffusion import Diffusion
from .disks import STATS, bootstrap, estimate, make_disks, summary, to01
from .train import train


def _sync(cfg):
    if cfg.device == "cuda":
        torch.cuda.synchronize()


def make_diffusion(cfg):
    return Diffusion(cfg.T, device=cfg.device, img=cfg.img)


# ---------------------------------------------------------------- B. reference level of the estimator
def reference(cfg):
    """Estimator applied on true images : this is what a perfect generator would give."""
    x, p = make_disks(cfg.ref_n, seed=123)
    r, a, ok = estimate(to01(x))
    err_r, err_a = r[ok] - p["r"][ok], a[ok] - p["a"][ok]
    stats = summary(r[ok], a[ok])
    table = pd.DataFrame({"true parameters": summary(p["r"], p["a"]),
                          "reference (estimator on true images)": stats})
    est_err = dict(valid=ok.mean(), bias_r=err_r.mean(), sd_err_r=err_r.std(),
                   bias_a=err_a.mean(), sd_err_a=err_a.std())
    return dict(x=x, p=p, r=r, a=a, ok=ok, stats=stats, table=table, est_err=est_err)


# ---------------------------------------------------------------- A. baseline (MNIST)
def load_baseline(name, root="data"):
    import torchvision
    if name == "mnist":
        ds = torchvision.datasets.MNIST(root, train=True, download=True)
        x = F.pad(ds.data.float().div(255).unsqueeze(1), (2, 2, 2, 2))          # 28 x 28 -> 32 x 32
        return x * 2 - 1
    if name == "cifar_auto":
        ds = torchvision.datasets.CIFAR10(root, train=True, download=True)
        keep = np.array(ds.targets) == 1                                        # class 1 = automobile
        return torch.tensor(ds.data[keep]).permute(0, 3, 1, 2).float().div(255) * 2 - 1
    if name == "disks":                                                          # no internet needed
        return make_disks(5000, seed=7)[0]
    raise ValueError(name)


def baseline(cfg, diffusion):
    x = load_baseline(cfg.baseline_data)
    if cfg.base_steps < 100:                 # quick mode
        x = x[:2000]
    x = x.to(cfg.device)
    print(f"Baseline : {cfg.baseline_data}, {tuple(x.shape)}")
    model, losses, t_train = train(diffusion, x, cfg.base_ch, cfg.base_steps, cfg.batch, seed=0, lr=cfg.lr)
    os.makedirs(f"{cfg.out}/ckpt", exist_ok=True)
    torch.save(model.state_dict(), f"{cfg.out}/ckpt/base_{cfg.baseline_data}.pt")

    _sync(cfg); t1 = time.time()
    g_ddpm = diffusion.ddpm_sample(model, 25, x.shape[1], seed=0)
    _sync(cfg); t_ddpm = time.time() - t1
    g_ddim = diffusion.ddim_sample(model, 25, x.shape[1], steps=50, seed=0)
    _sync(cfg); t_ddim = time.time() - t1 - t_ddpm
    return dict(model=model, losses=losses, t_train=t_train, g_ddpm=g_ddpm.cpu(), g_ddim=g_ddim.cpu(),
                t_ddpm=t_ddpm, t_ddim=t_ddim)


# ---------------------------------------------------------------- C. effect of the amount of data
@torch.no_grad()
def nn_dist(a, b, chunk=500):
    a, b = a.flatten(1), b.flatten(1)
    return torch.cat([torch.cdist(a[i:i + chunk], b).min(dim=1).values for i in range(0, len(a), chunk)])


def memorization(x, x_train, x_val):
    """Ratio (distance to the nearest training image) / (distance to the nearest validation image).
    Around 1 : the model makes new images. Much smaller than 1 : it copy the training set.
    Return the median ratio and the part of ratios < 0.5."""
    ratio = (nn_dist(x, x_train) / nn_dist(x, x_val)).cpu().numpy()
    return float(np.median(ratio)), float((ratio < 0.5).mean())


def sweep(cfg, diffusion, ref):
    results, examples, models = [], {}, {}
    os.makedirs(f"{cfg.out}/ckpt", exist_ok=True)
    for N in cfg.n_list:
        for rep in cfg.reps:
            print(f"N = {N}, repetition {rep}")
            x_train = make_disks(N, seed=1000 * rep + N)[0].to(cfg.device)
            x_val = make_disks(N, seed=10 ** 6 + 1000 * rep + N)[0].to(cfg.device)     # same law, never seen

            ema, losses, t_train = train(diffusion, x_train, cfg.exp_ch, cfg.exp_steps, cfg.batch, seed=rep, lr=cfg.lr)
            torch.save(ema.state_dict(), f"{cfg.out}/ckpt/disks_N{N}_rep{rep}.pt")
            models[(N, rep)] = ema

            _sync(cfg); t1 = time.time()
            gen = diffusion.ddim_sample(ema, cfg.n_gen, 1, steps=cfg.ddim_steps, seed=rep)
            _sync(cfg); t_gen = time.time() - t1

            r_g, a_g, ok = estimate(to01(gen))
            s = summary(r_g[ok], a_g[ok])
            lo, hi = bootstrap(r_g[ok], a_g[ok], B=cfg.n_boot, seed=rep)
            fresh = make_disks(cfg.n_gen, seed=10 ** 7 + rep)[0].to(cfg.device)     # new true images
            mem_med, mem_copies = memorization(gen, x_train, x_val)
            mem_ref, _ = memorization(fresh, x_train, x_val)

            results.append(dict(N=N, rep=rep, valid=ok.mean(), t_train_s=t_train, t_gen_s=t_gen,
                                final_loss=float(np.mean(losses[-200:])), mem_ratio=mem_med,
                                mem_copies=mem_copies, mem_ratio_ref=mem_ref, **s,
                                **{k + "_lo": lo[k] for k in STATS}, **{k + "_hi": hi[k] for k in STATS}))
            if rep == cfg.reps[0]:
                examples[N] = dict(images=gen[:8].cpu(), r=r_g[ok], a=a_g[ok])

    res = pd.DataFrame(results)
    bias = res.assign(**{k: res[k] - ref["stats"][k] for k in STATS}).groupby("N")[STATS].agg(["mean", "std"])
    return dict(res=res, bias=bias, examples=examples, models=models)


# ---------------------------------------------------------------- D. SDEdit as an inverse problem
def t_star_for(diffusion, sigma):
    """Step t* with (1 - abar)/abar = sigma^2. Then sqrt(abar) * y has the law of x_t* given x0."""
    return int(torch.argmin(((1 - diffusion.abar) / diffusion.abar - sigma ** 2).abs()))


def sdedit(diffusion, model, y, t0, K, sigma, seed=0):
    """K reconstructions for each observation y = x0 + sigma * noise, starting at step t0."""
    g = torch.Generator(device=diffusion.device).manual_seed(seed)
    yk = y.repeat_interleave(K, dim=0)
    ab = diffusion.abar[t0]
    extra = (1 - ab - ab * sigma ** 2).clamp(min=0).sqrt()      # noise to add to reach the level t0
    x_t0 = ab.sqrt() * yk + extra * torch.randn(yk.shape, device=diffusion.device, generator=g)
    return diffusion.ddpm_sample(model, len(yk), y.shape[1], t_start=t0 + 1, x_start=x_t0, seed=seed + 1)


def sdedit_study(cfg, diffusion, models):
    sigma, T = cfg.sigma_obs, cfg.T
    t_star = t_star_for(diffusion, sigma)
    x_test = make_disks(cfg.d_m, seed=999)[0].to(cfg.device)
    noise = torch.randn(x_test.shape, generator=torch.Generator().manual_seed(5)).to(cfg.device)
    y = x_test + sigma * noise
    r_clean, _, ok_clean = estimate(to01(x_test))

    # D1 : one observation, several t0, with the model trained on the most data
    best = models[(cfg.n_list[-1], cfg.reps[0])]
    t0_list = sorted({max(1, t_star // 2), t_star, min(T - 1, 3 * t_star), min(T - 1, 6 * t_star)})
    d1 = {}
    for t0 in t0_list:
        rec = to01(sdedit(diffusion, best, y[:1], t0, cfg.d_k, sigma, seed=t0))
        r_k, _, ok_k = estimate(rec)
        d1[t0] = dict(images=rec, r=r_k[ok_k])

    # D2 : coverage of the 90 % credible intervals (t0 = t*), prior learned with small or large N
    rows = []
    for N in [cfg.n_list[0], cfg.n_list[-1]]:
        rec = sdedit(diffusion, models[(N, cfg.reps[0])], y, t_star, cfg.d_k, sigma, seed=0)
        r_k, _, ok_k = estimate(to01(rec))
        r_k, ok_k = r_k.reshape(cfg.d_m, cfg.d_k), ok_k.reshape(cfg.d_m, cfg.d_k)
        inside, widths = [], []
        for m in range(cfg.d_m):
            s = r_k[m][ok_k[m]]
            if not ok_clean[m] or len(s) < 5:
                continue
            lo, hi = np.quantile(s, [0.05, 0.95])
            inside.append(lo <= r_clean[m] <= hi)
            widths.append(hi - lo)
        rows.append(dict(N=N, coverage_90=np.mean(inside) if inside else np.nan,
                         mean_width=np.mean(widths) if widths else np.nan, n_images=len(inside)))
    return dict(t_star=t_star, t0_list=t0_list, y0=to01(y[:1])[0], x0=to01(x_test[:1])[0],
                r_clean0=r_clean[0], d1=d1, coverage=pd.DataFrame(rows))
