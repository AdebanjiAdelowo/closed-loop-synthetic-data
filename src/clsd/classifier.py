"""ResNet-20 and its training loop, shared by every arm and by the audit classifier (protocol 3.1)."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def to_unit(images):
    """uint8 -> [0, 1]."""
    return images.float() / 255


def to_signed(unit):
    """[0, 1] -> [-1, 1]."""
    return unit * 2 - 1


class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out)
        self.conv2, self.bn2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out)
        self.skip = nn.Identity() if stride == 1 and c_in == c_out else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x))


class ResNet20(nn.Module):
    def __init__(self, n_classes, widths=(16, 32, 64)):
        super().__init__()
        layers, c = [nn.Conv2d(3, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU()], widths[0]
        for i, w in enumerate(widths):
            for j in range(3):
                layers.append(Block(c, w, 2 if i > 0 and j == 0 else 1))
                c = w
        self.body, self.head = nn.Sequential(*layers), nn.Linear(c, n_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def features(self, x):
        return self.body(x).mean((2, 3))

    def forward(self, x):
        return self.head(self.features(x))


def augment(x, cfg, gen):
    """Random affine and colour changes for x in [0, 1]. Never flips. Draws come from `gen` on the CPU."""
    if cfg["flips"]:
        raise ValueError("flips can change the meaning of a sign")
    n = len(x)

    def uniform(lo, hi):
        return (lo + (hi - lo) * torch.rand(n, generator=gen)).to(x.device)

    angle = uniform(-cfg["rotation_degrees"], cfg["rotation_degrees"]) * math.pi / 180
    zoom = uniform(*cfg["scale"])
    # affine_grid maps output positions to input positions, in units where the image is 2 wide
    cos, sin, s = torch.cos(angle) / zoom, torch.sin(angle) / zoom, 2 * cfg["shift_fraction"]
    theta = torch.stack([torch.stack([cos, -sin, uniform(-s, s)], 1), torch.stack([sin, cos, uniform(-s, s)], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode=cfg["padding"], align_corners=False)

    def factor(key):
        return uniform(*cfg[key]).view(-1, 1, 1, 1)

    def grey(y):
        return (y * y.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)

    x = (x * factor("brightness")).clamp(0, 1)
    mean = grey(x).mean((2, 3), keepdim=True)
    x = (mean + (x - mean) * factor("contrast")).clamp(0, 1)
    g = grey(x)
    return (g + (x - g) * factor("saturation")).clamp(0, 1)


class Batches:
    """Positions into concat(real images, added images).

    Balanced: a class uniformly, then within it a real image or, for classes that have added images, an
    added one with probability 1 - real_fraction. The same random numbers are consumed whatever is added,
    so runs that share a seed see the same sequence of classes."""

    def __init__(self, real_labels, added_labels, n_classes, balanced, real_fraction=0.5):
        self.balanced, self.real_fraction, self.n_real, self.n_classes = balanced, real_fraction, len(real_labels), n_classes
        if len(added_labels) and not balanced:
            raise ValueError("added images need class-balanced batches")
        self.real, self.added = self._table(real_labels, 0), self._table(added_labels, len(real_labels))
        if balanced and int(self.real[2].min()) == 0:
            raise ValueError("every class needs at least one real training image")

    def _table(self, labels, offset):
        labels = torch.as_tensor(np.asarray(labels, np.int64))
        count = torch.bincount(labels, minlength=self.n_classes)
        return torch.argsort(labels, stable=True) + offset, torch.cumsum(count, 0) - count, count

    def draw(self, size, gen):
        if not self.balanced:
            return torch.randint(0, self.n_real, (size,), generator=gen)
        c = torch.randint(0, self.n_classes, (size,), generator=gen)
        where, coin = torch.rand(size, generator=gen, dtype=torch.float64), torch.rand(size, generator=gen)

        def pick(table):
            order, start, count = table
            if len(order) == 0:
                return torch.zeros(size, dtype=torch.int64)
            return order[(start[c] + (where * count[c]).long()).clamp(max=len(order) - 1)]

        use_added = (self.added[2][c] > 0) & (coin >= self.real_fraction)
        return torch.where(use_added, pick(self.added), pick(self.real))


def learning_rate(step, cfg):
    """Linear warm-up, then cosine to zero at the last step."""
    warm = cfg["warmup_steps"]
    if step < warm:
        return cfg["learning_rate"] * (step + 1) / warm
    return cfg["learning_rate"] * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, cfg["steps"] - warm)))


def configure_determinism():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def train_classifier(real, real_labels, added, added_labels, n_classes, cfg, seed, device="cpu",
                     balanced=True, augmented=True, log=None):
    """Train from scratch and return the model after the last step. Images are uint8 arrays (N, 3, 32, 32)."""
    configure_determinism()
    torch.manual_seed(seed)
    model = ResNet20(n_classes, cfg["widths"]).to(device)
    gen = torch.Generator().manual_seed(seed)
    batches = Batches(real_labels, added_labels, n_classes, balanced, cfg["real_fraction_in_rare_classes"])
    x_all = torch.as_tensor(np.concatenate([real, added]) if len(added) else np.asarray(real)).to(device)
    y_all = torch.as_tensor(np.concatenate([real_labels, added_labels]).astype(np.int64)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg["learning_rate"], momentum=cfg["momentum"],
                          nesterov=cfg["nesterov"], weight_decay=cfg["weight_decay"])
    model.train()
    for step in range(cfg["steps"]):
        for group in opt.param_groups:
            group["lr"] = learning_rate(step, cfg)
        idx = batches.draw(cfg["batch_size"], gen).to(device)
        x = to_unit(x_all[idx])
        if augmented:
            x = augment(x, cfg["augmentation"], gen)
        loss = F.cross_entropy(model(to_signed(x)), y_all[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == cfg["steps"] - 1:
            if not torch.isfinite(loss):
                raise FloatingPointError(f"classifier loss is not finite at step {step}")
            if log:
                log(f"step {step + 1}/{cfg['steps']} loss {float(loss.detach()):.4f}")
    return model.eval()


@torch.no_grad()
def predict(model, images, device="cpu", batch=512):
    """(softmax probabilities, pooled features), float64, without augmentation."""
    model.eval()
    probs, feats = [], []
    for i in range(0, len(images), batch):
        f = model.features(to_signed(to_unit(torch.as_tensor(np.asarray(images[i:i + batch])).to(device))))
        feats.append(f.double().cpu())
        probs.append(torch.softmax(model.head(f).double(), 1).cpu())
    return torch.cat(probs).numpy(), torch.cat(feats).numpy()
