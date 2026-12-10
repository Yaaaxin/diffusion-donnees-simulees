from dataclasses import dataclass, replace

import torch


@dataclass
class Config:
    """All the settings of the experiment in one place."""

    img: int = 32                       # image size (32 x 32)
    T: int = 1000                       # number of diffusion steps
    baseline_data: str = "mnist"        # "mnist", "cifar_auto" or "disks" (no internet needed)
    base_ch: int = 64                   # width of the U-Net for the baseline
    exp_ch: int = 32                    # width of the U-Net for the simulated data
    base_steps: int = 6000              # training steps for the baseline
    exp_steps: int = 4000               # training steps for each value of N
    batch: int = 128
    lr: float = 2e-4
    n_list: tuple = (100, 500, 2000, 5000)
    reps: tuple = (0, 1)                # repetitions (new training set + new seed each time)
    n_gen: int = 1000                   # generated images per model
    ddim_steps: int = 100
    n_boot: int = 1000                  # bootstrap resamples
    ref_n: int = 5000                   # true images used for the reference level
    sigma_obs: float = 0.4              # noise of the observation in part D
    d_m: int = 50                       # test images in part D
    d_k: int = 30                       # reconstructions per test image in part D
    val_n: int = 5000                   # training images for the validation study
    val_steps: tuple = (2000, 4000, 8000)   # training lengths compared on validation
    val_samplers: tuple = ("ddim_50", "ddim_100", "ddim_250", "ddpm")
    out: str = "results"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def quick(cls, **kw):
        """Very small settings, only to check that everything run (the results means nothing)."""
        small = dict(base_ch=16, exp_ch=16, base_steps=30, exp_steps=30, batch=16, n_list=(50, 200),
                     reps=(0,), n_gen=64, ddim_steps=5, n_boot=100, ref_n=500, d_m=4, d_k=8,
                     baseline_data="disks", val_n=200, val_steps=(10, 20), val_samplers=("ddim_5", "ddpm"))
        small.update(kw)
        return cls(**small)

    @classmethod
    def cpu(cls, **kw):
        """Full experiment but with a smaller network and less steps, so it can run on a CPU."""
        light = dict(base_ch=16, exp_ch=16, base_steps=3000, exp_steps=3000, batch=64)
        light.update(kw)
        return cls(**light)

    def with_(self, **kw):
        return replace(self, **kw)
