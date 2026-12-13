"""Class-conditional DDPM with classifier-free guidance and DDIM sampling (protocol 3.2).

The network layout, noise schedule and weight averaging follow the author's
photoacoustic-reconstruction/src/diffusion.py, extended with colour, class labels, dropout and guidance.
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from clsd.classifier import configure_determinism, to_signed, to_unit


def alphas_cumprod(cfg) -> np.ndarray:
    return np.cumprod(1.0 - np.linspace(cfg["beta_start"], cfg["beta_end"], cfg["n_train_steps"], dtype=np.float64))


def timestep_embedding(t, dim, max_period=10_000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, t_dim, dropout, groups=8):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(groups, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(t_dim, c_out)
        self.norm2, self.conv2 = nn.GroupNorm(groups, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x))) + self.emb(F.silu(emb))[:, :, None, None]
        return self.conv2(self.drop(F.silu(self.norm2(h)))) + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, channels, groups=8):
        super().__init__()
        self.norm, self.qkv = nn.GroupNorm(groups, channels), nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)
        attn = torch.softmax(torch.einsum("bci,bcj->bij", q, k) / math.sqrt(c), dim=-1)
        return x + self.proj(torch.einsum("bij,bcj->bci", attn, v).reshape(b, c, h, w))


class Upsample2x(nn.Module):
    """Nearest-neighbour upsampling whose backward pass is deterministic on CUDA."""

    def forward(self, x):
        b, c, h, w = x.shape
        return x[:, :, :, None, :, None].expand(b, c, h, 2, w, 2).reshape(b, c, 2 * h, 2 * w)


class UNet(nn.Module):
    """Predicts the noise from (noisy image, timestep, class). Class n_classes means "no class"."""

    def __init__(self, n_classes, base, mults, blocks_per_level, dropout):
        super().__init__()
        self.n_classes, self.base = n_classes, base
        t_dim, chans = 4 * base, [base * m for m in mults]
        self.temb = nn.Sequential(nn.Linear(base, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.cemb = nn.Embedding(n_classes + 1, t_dim)
        self.inp = nn.Conv2d(3, base, 3, padding=1)
        self.down, self.shrink, skips, c = nn.ModuleList(), nn.ModuleList(), [base], base
        for i, ch in enumerate(chans):
            level = nn.ModuleList()
            for _ in range(blocks_per_level):
                level.append(ResBlock(c, ch, t_dim, dropout))
                c = ch
                skips.append(c)
            self.down.append(level)
            if i < len(chans) - 1:
                self.shrink.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                skips.append(c)
        self.mid1, self.attn, self.mid2 = ResBlock(c, c, t_dim, dropout), SelfAttention(c), ResBlock(c, c, t_dim, dropout)
        self.up = nn.ModuleList()
        for ch in reversed(chans):
            level = nn.ModuleList()
            for _ in range(blocks_per_level + 1):
                level.append(ResBlock(c + skips.pop(), ch, t_dim, dropout))
                c = ch
            self.up.append(level)
        self.grow = Upsample2x()
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x, t, y):
        emb = self.temb(timestep_embedding(t, self.base)) + self.cemb(y)
        h = self.inp(x)
        hs = [h]
        for i, level in enumerate(self.down):
            for block in level:
                h = block(h, emb)
                hs.append(h)
            if i < len(self.shrink):
                h = self.shrink[i](h)
                hs.append(h)
        h = self.mid2(self.attn(self.mid1(h, emb)), emb)
        for i, level in enumerate(self.up):
            for block in level:
                h = block(torch.cat([h, hs.pop()], 1), emb)
            if i < len(self.up) - 1:
                h = self.grow(h)
        return self.out(h)


def new_unet(n_classes, cfg):
    return UNet(n_classes, cfg["base"], cfg["mults"], cfg["blocks_per_level"], cfg["dropout"])


def image_weights(labels, power) -> np.ndarray:
    """Sampling weight per image such that P(class) is proportional to (class size) ** power."""
    labels = np.asarray(labels)
    count = np.bincount(labels).astype(np.float64)
    return count[labels] ** (power - 1)


def train_generator(images, labels, n_classes, cfg, device="cpu", steps=None, log=None):
    """Returns (model holding the averaged weights of the last step, seconds per step)."""
    configure_determinism()
    steps = cfg["steps"] if steps is None else steps
    torch.manual_seed(cfg["seed"])
    model = new_unet(n_classes, cfg).to(device).train()
    average = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    amp = torch.device(device).type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator().manual_seed(cfg["seed"])
    x_all = torch.as_tensor(np.asarray(images)).to(device)
    y_all = torch.as_tensor(np.asarray(labels, np.int64)).to(device)
    cdf = np.cumsum(image_weights(labels, cfg["class_sampling_power"]))
    cdf = torch.as_tensor(cdf / cdf[-1])
    abar = torch.as_tensor(alphas_cumprod(cfg), dtype=torch.float32, device=device)
    b, start = cfg["batch_size"], time.time()
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = cfg["learning_rate"] * min(1.0, (step + 1) / cfg["warmup_steps"])
        idx = torch.searchsorted(cdf, torch.rand(b, generator=gen, dtype=torch.float64)).clamp(max=len(cdf) - 1).to(device)
        t = torch.randint(0, cfg["n_train_steps"], (b,), generator=gen).to(device)
        drop = (torch.rand(b, generator=gen) < cfg["label_dropout"]).to(device)
        x0 = to_signed(to_unit(x_all[idx]))
        noise = torch.randn(x0.shape, generator=gen).to(device)
        y = torch.where(drop, n_classes, y_all[idx])
        a = abar[t].view(-1, 1, 1, 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            pred = model(a.sqrt() * x0 + (1 - a).sqrt() * noise, t, y)
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            for avg, p in zip(average, model.parameters()):
                avg.lerp_(p, 1 - cfg["ema_decay"])
        if (step + 1) % 100 == 0 or step == steps - 1:
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"generator loss is not finite at step {step}")
            if log and ((step + 1) % 500 == 0 or step == steps - 1):
                log(f"step {step + 1}/{steps} loss {value:.4f} [{time.time() - start:.0f}s]")
    if amp:
        torch.cuda.synchronize()
    seconds = (time.time() - start) / steps
    with torch.no_grad():
        for avg, p in zip(average, model.parameters()):
            p.copy_(avg)
    return model.eval(), seconds


def affordable_steps(seconds_per_step, cfg) -> int:
    """The planned steps, or the largest multiple of 1,000 that fits the GPU-hour cap."""
    fits = int(cfg["max_gpu_hours"] * 3600 / seconds_per_step)
    return cfg["steps"] if fits >= cfg["steps"] else fits // 1000 * 1000


def ddim_steps(cfg):
    """Descending (timestep, abar_t, abar of the next, less noisy, timestep)."""
    abar = alphas_cumprod(cfg)
    ts = np.unique(np.round(np.linspace(0, cfg["n_train_steps"] - 1, cfg["sampler_steps"])).astype(np.int64))
    prev = np.concatenate([[1.0], abar[ts[:-1]]])
    return [(int(t), float(abar[t]), float(p)) for t, p in zip(ts[::-1], prev[::-1])]


@torch.no_grad()
def sample(model, class_id, n, cfg, device="cpu", batch=256) -> np.ndarray:
    """n uint8 images of one class. Deterministic DDIM from noise fixed by (seed, class)."""
    if cfg["eta"] != 0 or cfg["sampler"] != "ddim":
        raise ValueError("only deterministic DDIM is implemented")
    model.eval()
    gen = torch.Generator().manual_seed(1_000_003 * (cfg["seed"] + 1) + int(class_id))
    start, w, out = torch.randn((n, 3, 32, 32), generator=gen), cfg["guidance_scale"], []
    amp = torch.device(device).type == "cuda"
    for i in range(0, n, batch):
        x = start[i:i + batch].to(device)
        y = torch.cat([torch.full((len(x),), int(class_id)), torch.full((len(x),), model.n_classes)]).to(device)
        for t, a, a_next in ddim_steps(cfg):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                both = model(torch.cat([x, x]), torch.full((2 * len(x),), t, device=device), y)
            cond, free = both.float().chunk(2)
            eps = free + w * (cond - free)
            x0 = ((x - math.sqrt(1 - a) * eps) / math.sqrt(a)).clamp(-1, 1)
            eps = (x - math.sqrt(a) * x0) / math.sqrt(1 - a)          # keep the step consistent with the clipped image
            x = math.sqrt(a_next) * x0 + math.sqrt(1 - a_next) * eps
        out.append(((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu())
    return torch.cat(out).numpy()
