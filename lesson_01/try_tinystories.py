from pathlib import Path
import torch
import numpy as np

from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import softmax, cross_entropy, gradient_clipping
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule
from cs336_basics.data import get_batch
from cs336_basics.tokenizer import train_bpe, BPETokenizerParams, BPETokenizer
from cs336_basics.checkpoint import save_checkpoint

path = Path(__file__).resolve().parent / "data" / "TinyStoriesV2-GPT4-valid.txt"

with path.open(encoding="utf-8") as f:
    valid_text = f.read(500)

with open("train_data_more.txt", encoding="utf-8") as f:
    train_text = f.read()

special_tokens = ["<|endoftext|>", "<|startoftext|>"]
vocab, merge_list = train_bpe("train_data.txt", 512, special_tokens)
params = BPETokenizerParams(vocab, merge_list)

tokenizer = BPETokenizer(params, special_tokens)

train_ids = np.asarray(tokenizer.encode(train_text), dtype=np.int64)
valid_ids = np.asarray(tokenizer.encode(valid_text), dtype=np.int64)

batch_size = 2
context_length = 4
device = "cpu"
vocab_size = 5
d_model = 16
num_layers = 1
num_heads = 2
d_ff = 64
rope_theta = 10000

model = TransformerLM(len(vocab), context_length, d_model, num_layers, num_heads,
                      d_ff, rope_theta, device, dtype=torch.float32)
optimizer = AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

x_val, y_val = get_batch(valid_ids, 32, context_length, device)

for it in range(2000):
    x, y = get_batch(train_ids, batch_size, context_length, device)
    logits = model(x)
    loss = cross_entropy(logits, y)
    lr = get_lr_cosine_schedule(it, max_learning_rate=1e-3, min_learning_rate=1e-4, warmup_iters=5, cosine_cycle_iters=1999)

    optimizer.zero_grad()

    loss.backward()

    gradient_clipping(model.parameters(), max_l2_norm=1.0)

    for group in optimizer.param_groups:
            group["lr"] = lr

    optimizer.step()

    if it % 500 == 0 or it == 1999:
        with torch.no_grad():
            loss_after = cross_entropy(model(x), y)
            print(cross_entropy(model(x_val), y_val).item())

        print("步数:", it, "更新前:", loss.item(), "更新后:", loss_after.item(), "学习率:", lr)

save_checkpoint(model, optimizer, 1999, "try_tinystories.pt")

test_text = "Once upon a time"
test_ids = np.asarray(tokenizer.encode(test_text), dtype=np.int64)
generated = torch.as_tensor(
        test_ids, dtype=torch.long, device=device
    ).unsqueeze(0)

temperature = 1.0
p = 0.7

eos_ids = tokenizer.encode("<|endoftext|>")
assert len(eos_ids) == 1
eos_id = eos_ids[0]

with torch.no_grad():
    for _ in range(30):
        prompt = generated[:, -context_length:]
        logits = model(prompt)
        next_logits = logits[:, -1, :]
        probs = softmax(next_logits / temperature, dim=-1)
        probs, tokens_ids = probs.sort(dim=-1, descending=True)
        cum_prob = torch.cumsum(probs, dim=-1)
        mask = torch.ones_like(probs, dtype=torch.bool)

        for i in range(probs.size(-1)):
            if cum_prob[0, i] >= p:
                mask[0, i + 1:] = False
                break

        probs = probs * mask
        res = torch.multinomial(probs, num_samples=1)
        res = tokens_ids.gather(-1, res)

        if res.item() == eos_id:
            print("抽到结束符，提前停止")
            break

        generated = torch.cat((generated, res), dim=-1)

print(tokenizer.decode(generated[0].tolist()))
