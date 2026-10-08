import torch, torch.nn.functional as F

def pgd(model, Z, evec, steps, mask, inc, bs=8192):
    """Per-feature budget evec (scaled units), mask = mutable, inc = increase-only."""
    out = []
    m = torch.from_numpy(mask); e = torch.from_numpy(evec); incv = torch.from_numpy(inc)
    alpha = 2.5 * e / steps
    for i in range(0, len(Z), bs):
        x0 = torch.from_numpy(Z[i:i+bs]); xa = x0.clone()
        y = torch.ones(len(x0))
        lo = x0 - e * (1 - incv)          # increase-only features: lower bound = original
        hi = x0 + e
        for _ in range(steps):
            xa.requires_grad_(True)
            loss = F.binary_cross_entropy_with_logits(model(xa), y)
            g, = torch.autograd.grad(loss, xa)
            xa = xa.detach() + alpha * g.sign() * m
            xa = torch.min(torch.max(xa, lo), hi).clamp(0, 1)
        out.append(xa.detach())
    return torch.cat(out).numpy()