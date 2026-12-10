import numpy as np
import matplotlib.pyplot as plt
import torch

from .disks import STATS, TRUE, to01

NAMES = {"mean_r": "mean of r", "sd_r": "std of r", "mean_a": "mean of a",
         "sd_a": "std of a", "rho": "correlation ρ"}
TRUTH = {"mean_r": TRUE["mu_r"], "sd_r": TRUE["sd_r"], "mean_a": TRUE["mu_a"], "sd_a": TRUE["sd_a"], "rho": TRUE["rho"]}


def _save(fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def show_grid(x, nrow, title=None, ax=None):
    """x : tensor (n, C, H, W) in [-1, 1]."""
    x = ((x[: nrow * nrow].detach().cpu() + 1) / 2).clamp(0, 1)
    n, c, h, w = x.shape
    grid = torch.ones(c, nrow * (h + 2), nrow * (w + 2))
    for k in range(n):
        i, j = divmod(k, nrow)
        grid[:, i * (h + 2) + 1: i * (h + 2) + 1 + h, j * (w + 2) + 1: j * (w + 2) + 1 + w] = x[k]
    ax = ax or plt.gca()
    ax.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray" if c == 1 else None, vmin=0, vmax=1)
    ax.axis("off")
    if title:
        ax.set_title(title)


def plot_reference(ref, path=None):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    show_grid(ref["x"], 6, "Simulated images", axes[0])
    ok = ref["ok"]
    axes[1].scatter(ref["p"]["r"][ok], ref["r"][ok], s=3)
    axes[1].plot([3, 12], [3, 12], "k--")
    axes[1].set(xlabel="true r", ylabel="estimated r", title="Estimator of r")
    axes[2].scatter(ref["p"]["a"][ok], ref["a"][ok], s=3)
    axes[2].plot([0.2, 1], [0.2, 1], "k--")
    axes[2].set(xlabel="true a", ylabel="estimated a", title="Estimator of a")
    return _save(fig, path)


def plot_baseline(base, path=None):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].plot(base["losses"], lw=0.5)
    axes[0].set(yscale="log", xlabel="step", title=f"Denoising loss ({base['t_train']:.0f} s)")
    show_grid(base["g_ddpm"], 5, f"DDPM, 1000 steps ({base['t_ddpm']:.1f} s)", axes[1])
    show_grid(base["g_ddim"], 5, f"DDIM, 50 steps ({base['t_ddim']:.1f} s)", axes[2])
    return _save(fig, path)


def plot_examples(ref, sw, cfg, path=None):
    rows = [("true", to01(ref["x"][:8]))] + [(f"generated, N = {N}", to01(sw["examples"][N]["images"])) for N in cfg.n_list]
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, 1.4 * len(rows)))
    for ax, (name, ims) in zip(np.atleast_1d(axes), rows):
        ax.imshow(np.concatenate(list(ims), axis=1), cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
        ax.set_title(name, loc="left")
    return _save(fig, path)


def plot_bias(sw, ref, cfg, path=None):
    res = sw["res"]
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
    for ax, k in zip(axes, STATS):
        for rep in cfg.reps:
            d = res[res.rep == rep]
            ax.errorbar(d.N * (1 + 0.06 * rep), d[k], yerr=[d[k] - d[k + "_lo"], d[k + "_hi"] - d[k]],
                        fmt="o", capsize=3, label=f"repetition {rep}")
        ax.axhline(ref["stats"][k], color="k", lw=1, label="reference")
        ax.axhline(TRUTH[k], color="gray", ls=":", label="true parameter")
        ax.set_xlim(min(cfg.n_list) / 1.5, max(cfg.n_list) * 1.5)
        ax.set(xscale="log", xlabel="N (training images)", title=NAMES[k])
    axes[0].legend(fontsize=8)
    return _save(fig, path)


def plot_memorization(sw, ref, cfg, path=None):
    res = sw["res"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for rep in cfg.reps:
        d = res[res.rep == rep]
        axes[0].plot(d.N, d.mem_ratio, "o-", label=f"generated, rep. {rep}")
    axes[0].plot(res.groupby("N").mem_ratio_ref.mean(), "k--", label="new true images")
    axes[0].set(xscale="log", xlabel="N", ylabel="d(train) / d(validation), median", title="Memorization")
    axes[0].legend(fontsize=8)
    ok = ref["ok"]
    for ax, N in zip(axes[1:], [cfg.n_list[0], cfg.n_list[-1]]):
        ax.scatter(ref["r"][ok], ref["a"][ok], s=2, alpha=0.3, color="gray", label="reference")
        ax.scatter(sw["examples"][N]["r"], sw["examples"][N]["a"], s=3, alpha=0.6, label="generated")
        ax.set(xlabel="estimated r", ylabel="estimated a", title=f"Joint law, N = {N}")
        ax.legend(fontsize=8)
    return _save(fig, path)


def plot_sdedit(sd, path_prefix=None):
    t0s = sd["t0_list"]
    fig1, axes = plt.subplots(len(t0s), 5, figsize=(11, 2.3 * len(t0s)))
    for row, t0 in zip(np.atleast_2d(axes), t0s):
        ims = sd["d1"][t0]["images"]
        panels = [(sd["x0"], "clean image", "gray"), (sd["y0"], "observation y", "gray"),
                  (ims[0], f"t0 = {t0} : one sample", "gray"), (ims.mean(0), "mean", "gray"),
                  (ims.std(0), "std", "magma")]
        for ax, (im, title, cmap) in zip(row, panels):
            ax.imshow(im, cmap=cmap, **({"vmin": 0, "vmax": 1} if cmap == "gray" else {}))
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    _save(fig1, f"{path_prefix}_t0.png" if path_prefix else None)

    fig2, ax = plt.subplots(figsize=(6, 3.5))
    data = [sd["d1"][t0]["r"] if len(sd["d1"][t0]["r"]) else [np.nan] for t0 in t0s]
    ax.boxplot(data)
    ax.set_xticks(range(1, len(t0s) + 1), [f"{t0}" + (" (t*)" if t0 == sd["t_star"] else "") for t0 in t0s])
    ax.axhline(sd["r_clean0"], color="r", ls="--", label="estimated r on the clean image")
    ax.set(xlabel="t0", ylabel="estimated r of the reconstructions")
    ax.legend()
    _save(fig2, f"{path_prefix}_r.png" if path_prefix else None)
    return fig1, fig2


SAMPLER_NAMES = {"ddim_50": "DDIM 50", "ddim_100": "DDIM 100", "ddim_250": "DDIM 250", "ddpm": "DDPM 1000"}


def plot_validation(val, ref_val, path=None):
    """Validation study : score, mean of r and std of r for each training length and each sampler."""
    samplers = list(dict.fromkeys(val.sampler))
    xs = np.arange(len(samplers))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for steps in sorted(val.steps.unique()):
        d = val[val.steps == steps].set_index("sampler").loc[samplers]
        for ax, k in zip(axes, ["score_val", "mean_r", "sd_r"]):
            ax.plot(xs, d[k], "o-", label=f"{steps} training steps")
    axes[0].set(yscale="log", title="validation score (smaller is better)")
    for ax, k in zip(axes[1:], ["mean_r", "sd_r"]):
        ax.axhline(ref_val[k], color="k", lw=1, label="validation reference")
        ax.set_title(NAMES[k])
    for ax in axes:
        ax.set_xticks(xs, [SAMPLER_NAMES.get(s, s) for s in samplers])
    axes[0].legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.88))
    axes[1].legend(fontsize=8, loc="center right")
    return _save(fig, path)
