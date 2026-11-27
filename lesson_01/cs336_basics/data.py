import numpy as np
import torch

def get_batch(dataset, batch_size, context_length, device):
    N = len(dataset)
    starts = np.random.randint(0, N - context_length, size=batch_size)

    xs = [dataset[s : s + context_length] for s in starts]
    ys = [dataset[s + 1 : s + 1 + context_length] for s in starts]
    x = torch.as_tensor(np.stack(xs), dtype=torch.long, device=device)
    y = torch.as_tensor(np.stack(ys), dtype=torch.long, device=device)
    return x, y
