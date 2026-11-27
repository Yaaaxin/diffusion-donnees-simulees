import torch
import torch.nn.functional as F


class Diffusion:
    """Diffusion process of DDPM (Ho et al., 2020).

    Noising : x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps, with beta_t linear from 1e-4 to 0.02.
    Loss : MSE between the noise we added (eps) and the noise predicted by the network.
    """

    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device="cpu", img=32):
        self.T, self.device, self.img = T, device, img
        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0, t, noise):
        ab = self.abar[t].view(-1, 1, 1, 1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t), noise)

    @torch.no_grad()
    def ddpm_sample(self, model, n, ch, t_start=None, x_start=None, seed=0, chunk=500):
        """DDPM sampling. We start from pure noise (or from x_start, already at noise level t_start - 1)
        and we denoise one step at the time. At each step we predict the clean image x0, we clip it,
        and we sample x_{t-1} from q(x_{t-1} | x_t, x0)."""
        t_start = self.T if t_start is None else t_start
        g = torch.Generator(device=self.device).manual_seed(seed)
        out = []
        for i in range(0, n, chunk):
            m = min(chunk, n - i)
            if x_start is None:
                x = torch.randn(m, ch, self.img, self.img, device=self.device, generator=g)
            else:
                x = x_start[i:i + m].clone()
            for t in reversed(range(t_start)):
                tt = torch.full((m,), t, device=self.device, dtype=torch.long)
                eps = model(x, tt)
                b, a, ab = self.betas[t], self.alphas[t], self.abar[t]
                ab_prev = self.abar[t - 1] if t > 0 else torch.tensor(1.0, device=self.device)
                # predicted clean image, clipped to [-1, 1] (like in the DDPM code and in diffusers)
                x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
                mean = ab_prev.sqrt() * b / (1 - ab) * x0 + a.sqrt() * (1 - ab_prev) / (1 - ab) * x
                if t > 0:
                    sigma = ((1 - ab_prev) / (1 - ab) * b).sqrt()
                    x = mean + sigma * torch.randn(x.shape, device=self.device, generator=g)
                else:
                    x = mean
            out.append(x.clamp(-1, 1))
        return torch.cat(out)

    @torch.no_grad()
    def ddim_sample(self, model, n, ch, steps=100, seed=0, chunk=500):
        """DDIM (eta = 0) : deterministic and with less steps, so a lot faster."""
        ts = torch.linspace(self.T - 1, 0, steps).round().long().tolist()
        g = torch.Generator(device=self.device).manual_seed(seed)
        out = []
        for i in range(0, n, chunk):
            m = min(chunk, n - i)
            x = torch.randn(m, ch, self.img, self.img, device=self.device, generator=g)
            for k, t in enumerate(ts):
                tt = torch.full((m,), t, device=self.device, dtype=torch.long)
                eps = model(x, tt)
                ab = self.abar[t]
                x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()       # noise coherent with the clipped x0
                if k + 1 < len(ts):
                    ab_prev = self.abar[ts[k + 1]]
                else:
                    ab_prev = torch.tensor(1.0, device=self.device)
                x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
            out.append(x.clamp(-1, 1))
        return torch.cat(out)
