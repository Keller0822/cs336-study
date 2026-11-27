import torch

def save_checkpoint(model, optimizer, iteration, out):
    data_dict = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
    }
    torch.save(data_dict, out)

def load_checkpoint(src, model, optimizer):
    data_dict = torch.load(src)
    model.load_state_dict(data_dict["model"])
    optimizer.load_state_dict(data_dict["optimizer"])
    return data_dict["iteration"]
