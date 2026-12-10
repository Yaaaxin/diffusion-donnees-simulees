"""Choice of two hyperparameters on a validation set, then a final check on a test set.

The two hyperparameters are the training length (number of steps) and the sampler (DDIM with 50, 100
or 250 steps, or DDPM with 1000 steps). We train only one model and keep a copy of it at each length.
Each setting generates images, and we compare the law of (r_hat, a_hat) to a validation reference made
of new true images. The best setting is then checked with new generations and a test reference that
was never used for the choice.
"""

import time

import numpy as np
import pandas as pd
import torch

from .disks import STATS, TRUE, bootstrap, estimate, make_disks, summary, to01
from .train import train

# scale used to put the 5 gaps on the same footing
SCALE = {"mean_r": TRUE["sd_r"], "sd_r": TRUE["sd_r"], "mean_a": TRUE["sd_a"], "sd_a": TRUE["sd_a"], "rho": 1.0}


def score(stats, ref):
    """Sum of the 5 absolute gaps to the reference, divided by sigma_r, sigma_a or 1 (for rho). Smaller is better."""
    return float(sum(abs(stats[k] - ref[k]) / SCALE[k] for k in STATS))


def ref_stats(n, seed):
    x, _ = make_disks(n, seed=seed)
    r, a, ok = estimate(to01(x))
    return summary(r[ok], a[ok])


def generate(diffusion, model, sampler, n, seed):
    if sampler == "ddpm":
        return diffusion.ddpm_sample(model, n, 1, seed=seed)
    return diffusion.ddim_sample(model, n, 1, steps=int(sampler.split("_")[1]), seed=seed)


def _sync(cfg):
    if cfg.device == "cuda":
        torch.cuda.synchronize()


def validation_study(cfg, diffusion):
    N = cfg.val_n
    x_train = make_disks(N, seed=N)[0].to(cfg.device)            # same training set as repetition 0 of part C
    snaps = {}
    print(f"Validation study : N = {N}, training lengths {cfg.val_steps}, samplers {cfg.val_samplers}")
    _, losses, t_train = train(diffusion, x_train, cfg.exp_ch, max(cfg.val_steps), cfg.batch, seed=0, lr=cfg.lr,
                               snapshot_steps=cfg.val_steps, snapshots=snaps)
    ref_val = ref_stats(cfg.ref_n, seed=2024)       # validation reference : new true images
    ref_test = ref_stats(cfg.ref_n, seed=2025)      # test reference : other new true images, used only at the end

    rows = []
    for steps in cfg.val_steps:
        for s in cfg.val_samplers:
            _sync(cfg); t1 = time.time()
            gen = generate(diffusion, snaps[steps], s, cfg.n_gen, seed=100)
            _sync(cfg); dt = time.time() - t1
            r, a, ok = estimate(to01(gen))
            st = summary(r[ok], a[ok])
            rows.append(dict(steps=steps, sampler=s, valid=ok.mean(), t_gen_s=dt, score_val=score(st, ref_val), **st))
            print(f"  {steps} steps, {s:9s} : score {rows[-1]['score_val']:.3f}  mean_r {st['mean_r']:.3f}  ({dt:.1f} s)")
    val = pd.DataFrame(rows)
    best = val.loc[val.score_val.fillna(np.inf).idxmin()]      # NaN only in quick mode (no valid image)

    # test : the chosen setting and the default setting of part C, new generations (other seed), test reference
    test_rows = []
    for name, steps, s in [("chosen", int(best.steps), best.sampler), ("default", 4000, "ddim_100")]:
        if steps not in snaps or s not in cfg.val_samplers:
            continue
        gen = generate(diffusion, snaps[steps], s, cfg.n_gen, seed=200)
        r, a, ok = estimate(to01(gen))
        st = summary(r[ok], a[ok])
        lo, hi = bootstrap(r[ok], a[ok], B=cfg.n_boot, seed=1)
        test_rows.append(dict(setting=name, steps=steps, sampler=s, valid=ok.mean(), score_test=score(st, ref_test), **st,
                              **{k + "_lo": lo[k] for k in STATS}, **{k + "_hi": hi[k] for k in STATS}))
    test = pd.DataFrame(test_rows)
    return dict(val=val, test=test, ref_val=ref_val, ref_test=ref_test, t_train=t_train, losses=losses)
