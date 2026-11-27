import math
import torch

from torch import nn
from .nn_utils import softmax

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()

        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype)
        )

        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(
            self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std
        )

    def forward(self, x):
        return x @ self.weight.T

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()

        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        )

        nn.init.trunc_normal_(self.weight, mean=0.0, std=1, a=-3, b=3)

    def forward(self, tokens_ids):
        return self.weight[tokens_ids]

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5, device=None, dtype=None):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(
            torch.ones(d_model, device=device, dtype=dtype)
        )

    def forward(self, x):
        in_dtype = x.dtype
        x = x.to(torch.float32)
        r = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + self.eps)
        y = (x / r) * self.weight
        return y.to(in_dtype)

def silu(x):
    sigmoid = 1 / (1 + torch.exp(-x))
    return x * sigmoid

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()

        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x):
        x1 = silu(self.w1(x))
        x3 = self.w3(x)
        x2 = self.w2(x1 * x3)
        return x2

class RoPE(nn.Module):
    def __init__(self, d_k, theta, max_seq_len, device=None):
        super().__init__()

        pos = torch.arange(max_seq_len, device=device).unsqueeze(1)
        group = torch.arange(d_k // 2, device=device)
        omega = (theta ** (-2 * group / d_k)).unsqueeze(0)
        table = pos * omega
        cos_table = torch.cos(table)
        sin_table = torch.sin(table)
        self.register_buffer("cos_cache", cos_table, persistent=False)
        self.register_buffer("sin_cache", sin_table, persistent=False)

    def forward(self, x, token_positions):
        cos = self.cos_cache[token_positions]
        sin = self.sin_cache[token_positions]
        a = x[..., 0::2]
        b = x[..., 1::2]
        a_new = a * cos - b * sin
        b_new = a * sin + b * cos
        table_new = torch.stack([a_new, b_new], dim=-1).flatten(-2)
        return table_new

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    weights = softmax(scores, dim=-1)
    return weights @ V

class multihead_self_attention(nn.Module):
    def __init__(self, d_model, num_heads, device=None, dtype=None, *, rope=None):
        super().__init__()

        self.rope = rope
        self.num_heads = num_heads
        self.Q = Linear(d_model, d_model, device=device, dtype=dtype)
        self.K = Linear(d_model, d_model, device=device, dtype=dtype)
        self.V = Linear(d_model, d_model, device=device, dtype=dtype)
        self.O = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(self, x, token_positions=None):
        head_dim = x.shape[-1] // self.num_heads

        q = self.Q(x)
        q = q.reshape(*q.shape[:-1], self.num_heads, head_dim)
        q = q.transpose(-3, -2)

        k = self.K(x)
        k = k.reshape(*k.shape[:-1], self.num_heads, head_dim)
        k = k.transpose(-3, -2)

        v = self.V(x)
        v = v.reshape(*v.shape[:-1], self.num_heads, head_dim)
        v = v.transpose(-3, -2)

        seq_len = x.shape[-2]
        causal_mask = torch.ones(
            (seq_len, seq_len), dtype=torch.bool, device=x.device
        ).tril()

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)

            positions = token_positions.unsqueeze(-2)
            q = self.rope(q, positions)
            k = self.rope(k, positions)

        output = scaled_dot_product_attention(q, k, v, mask=causal_mask)
        output = output.transpose(-3, -2)
        output = output.flatten(-2)
        return self.O(output)

class TransformerBlock(nn.Module):
    def __init__(
            self, d_model, num_heads, d_ff,
            max_seq_len, theta, device=None, dtype=None
    ):
        super().__init__()

        self.rmsnorm1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.rmsnorm2 = RMSNorm(d_model, device=device, dtype=dtype)

        rope = RoPE(
            d_model // num_heads, theta, max_seq_len, device=device
        )
        self.attn = multihead_self_attention(
            d_model, num_heads, device=device, dtype=dtype, rope=rope
        )

        self.swiglu = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x, token_positions=None):
        h = x + self.attn(self.rmsnorm1(x), token_positions)
        y = h + self.swiglu(self.rmsnorm2(h))
        return y

class TransformerLM(nn.Module):
    def __init__(
            self, vocab_size, context_length, d_model, num_layers,
            num_heads, d_ff, rope_theta, device=None, dtype=None
    ):
        super().__init__()

        self.embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, context_length,
                             rope_theta, device=device, dtype=dtype)
            for _ in range(num_layers)
        )
        self.rmsnorm = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids, token_positions=None):
        x = self.embedding(token_ids)

        for block in self.blocks:
            x = block(x, token_positions)

        x = self.rmsnorm(x)
        logits = self.lm_head(x)
        return logits

def pzh(dd):
    if dd == "豆豆":
        return "爱你宝宝"
    return "也爱你呀"
