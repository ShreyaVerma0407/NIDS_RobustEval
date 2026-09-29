import torch, torch.nn.functional as F

def pgd(model, Z, eps, steps, mask, bs=8192):
    """Z: np float32 malicious samples (scaled). Returns adversarial np array."""
    out = []
    m = torch.from_numpy(mask)
    alpha = 2.5 * eps / steps
    for i in range(0, len(Z), bs):
        x0 = torch.from_numpy(Z[i:i+bs]); xa = x0.clone()
        y = torch.ones(len(x0))
        for _ in range(steps):
            xa.requires_grad_(True)
            loss = F.binary_cross_entropy_with_logits(model(xa), y)   # ascend loss on true label=1
            g, = torch.autograd.grad(loss, xa)
            xa = xa.detach() + alpha * g.sign() * m
            xa = torch.min(torch.max(xa, x0 - eps), x0 + eps).clamp(0, 1)
        out.append(xa.detach())
    return torch.cat(out).numpy()