import torch
import math

class AdamW(torch.optim.Optimizer):
    def __init__(self, params,
                lr, betas, eps, weight_decay):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            beta1 = group["betas"][0]
            beta2 = group["betas"][1]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad

                state = self.state[p]

                if not state:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                state["t"] += 1
                state["m"] = beta1 * state["m"] + (1 - beta1) * g
                state["v"] = beta2 * state["v"] + (1 - beta2) * g * g
                lr_t = lr * (math.sqrt(1 - beta2 ** state["t"]) / (1 - beta1 ** state["t"]))
                p.sub_(lr_t * state["m"] / (state["v"].sqrt() + eps))
                p.mul_(1 - lr * weight_decay)

        return loss


def get_lr_cosine_schedule(
        it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters
):
    if it < warmup_iters:
        lr = (it / warmup_iters) * max_learning_rate
        return lr

    if it > cosine_cycle_iters:
        return min_learning_rate

    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    factor = (math.cos(math.pi * progress) + 1) / 2
    return (max_learning_rate - min_learning_rate) * factor + min_learning_rate
