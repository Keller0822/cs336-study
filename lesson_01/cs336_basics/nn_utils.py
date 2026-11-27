import torch
import math

def softmax(x, dim):
    dim_max = x.amax(dim=dim, keepdim=True)
    x = (x - dim_max).exp()
    return x / x.sum(dim=dim, keepdim=True)

def cross_entropy(logits, targets):
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    log_probs = shifted - shifted.exp().sum(dim=-1, keepdim=True).log()

    index = targets.unsqueeze(-1)
    correct = log_probs.gather(-1, index).squeeze(-1)

    return -correct.mean()

@torch.no_grad()
def gradient_clipping(parameters, max_l2_norm):
    grads = []
    total_sq = []

    for p in parameters:
        if p.grad is None:
            continue
        grads.append(p.grad)
        total_sq.append(p.grad.square().sum())

    norm = math.sqrt(sum(total_sq))

    if norm > max_l2_norm:
        scale = max_l2_norm / norm
        for g in grads:
            g.mul_(scale)
