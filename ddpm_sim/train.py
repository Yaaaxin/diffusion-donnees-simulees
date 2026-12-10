import copy
import time

import numpy as np
import torch

from .unet import UNet


def train(diffusion, data, ch_model, steps, batch=128, seed=0, lr=2e-4, ema_decay=0.999, log_every=1000,
          snapshot_steps=(), snapshots=None):
    """Train a U-Net on `data` (tensor (N, C, H, W) in [-1, 1], already on the good device).

    The budget is a number of steps and not of epochs, so every value of N get the same compute.
    At each step we take a random batch. We return the moving average of the weights (EMA),
    this is the one we use to generate.
    If `snapshots` is a dict, a copy of the EMA model is saved in it at each step of `snapshot_steps`.
    """
    torch.manual_seed(seed)
    model = UNet(data.shape[1], ch_model).to(data.device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses, t0 = [], time.time()
    model.train()   # no Dropout or BatchNorm here so train()/eval() change nothing, but we keep the habit
    for step in range(steps):
        idx = torch.randint(0, data.shape[0], (batch,), device=data.device)
        loss = diffusion.loss(model, data[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(ema_decay).add_(pm, alpha=1 - ema_decay)
        losses.append(loss.item())
        if snapshots is not None and (step + 1) in snapshot_steps:
            snapshots[step + 1] = copy.deepcopy(ema)
        if log_every and (step + 1) % log_every == 0:
            print(f"  step {step + 1}/{steps}  loss {np.mean(losses[-log_every:]):.4f}  ({time.time() - t0:.0f} s)")
    return ema, losses, time.time() - t0
