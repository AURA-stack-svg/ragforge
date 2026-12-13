"""A GPT, from scratch, in ~200 lines of PyTorch.

This is the same architecture family as Llama, Qwen and Claude-era models, at toy size:

    tokens -> embeddings (+ positions) -> N x [ LayerNorm -> causal self-attention -> residual
                                                LayerNorm -> MLP                    -> residual ]
           -> LayerNorm -> linear head -> next-token logits

Train it on the RAGForge docs (`ragforge model gpt-train`) and watch the loss drop and
samples go from noise to plausible "Lumen Analytics" sentences. Read it top to bottom;
every line maps to a concept you will be asked about in interviews:

- tokenization (here: characters; production: BPE)
- causal masking (a token can only attend to earlier tokens)
- multi-head attention, the scaled dot product, why we divide by sqrt(d)
- residual connections + pre-LayerNorm (why deep nets train at all)
- weight tying, cross-entropy loss, perplexity
- sampling: temperature, top-k
- knowledge distillation (`distill_loss`): train a small student on a teacher's soft labels
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

# ----------------------------------------------------------------- tokenizer


class CharTokenizer:
    """Simplest possible tokenizer: one token per character. Real LLMs use BPE
    (byte-pair encoding) which merges frequent character pairs into ~100k tokens."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)


# -------------------------------------------------------------------- model


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128  # context length
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head, self.head_dim = cfg.n_head, cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)  # one matmul for Q, K and V
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        # Lower-triangular mask: position t may only look at positions <= t.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(
            1, 1, cfg.block_size, cfg.block_size
        )
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, head_dim): each head attends independently.
        q, k, v = (t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))
        # Scaled dot-product: divide by sqrt(d) so softmax doesn't saturate as d grows.
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.drop(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)  # re-join heads
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(cfg.n_embd), CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # residual stream: blocks *add* to it
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)  # learned positions (Llama uses RoPE)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying: input and output share embeddings
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        _B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8, top_k: int | None = 20
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size :])
            logits = logits[:, -1, :] / max(temperature, 1e-5)  # temperature <1 = sharper
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")  # keep only the k most likely
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, dim=-1), 1)], dim=1)
        return idx


# --------------------------------------------------------------- training


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])  # targets = inputs shifted by one
    return x.to(device), y.to(device)


def distill_loss(student_logits, teacher_logits, targets, temperature: float = 2.0, alpha: float = 0.5):
    """Knowledge distillation (Hinton et al., 2015).

    Mix the normal hard-label loss with KL divergence to the teacher's *softened*
    distribution. The soft labels carry "dark knowledge": which wrong answers
    are almost right. The T^2 factor keeps gradient scale comparable across T.
    """
    v = student_logits.size(-1)
    hard = F.cross_entropy(student_logits.view(-1, v), targets.view(-1))
    soft = (
        F.kl_div(
            F.log_softmax(student_logits.view(-1, v) / temperature, -1),
            F.softmax(teacher_logits.view(-1, v) / temperature, -1),
            reduction="batchmean",
        )
        * temperature**2
    )
    return alpha * hard + (1 - alpha) * soft


@torch.no_grad()
def evaluate(
    model: GPT, data: torch.Tensor, batch_size: int = 16, iters: int = 20, device: str = "cpu"
) -> float:
    model.eval()
    losses = [
        model(*get_batch(data, model.cfg.block_size, batch_size, device))[1].item() for _ in range(iters)
    ]
    model.train()
    return sum(losses) / len(losses)


def train(
    text: str,
    cfg: GPTConfig | None = None,
    steps: int = 500,
    lr: float = 3e-3,
    batch_size: int = 32,
    device: str | None = None,
    teacher: GPT | None = None,
    log_every: int = 100,
    seed: int = 0,
):
    """Train on `text`. Pass `teacher` to train with knowledge distillation instead."""
    torch.manual_seed(seed)
    device = device or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    tok = CharTokenizer(text)
    cfg = cfg or GPTConfig(vocab_size=tok.vocab_size)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    model = GPT(cfg).to(device)
    if teacher is not None:
        teacher = teacher.to(device).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)  # warmup + cosine decay
    history = []
    best_val, best_state = float("inf"), None
    for step in range(1, steps + 1):
        x, y = get_batch(train_data, cfg.block_size, batch_size, device)
        logits, loss = model(x, y)
        if teacher is not None:
            with torch.no_grad():
                t_logits, _ = teacher(x)
            loss = distill_loss(logits, t_logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stops rare huge updates
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps:
            val = evaluate(model, val_data, device=device)
            history.append(
                {
                    "step": step,
                    "train_loss": round(loss.item(), 4),
                    "val_loss": round(val, 4),
                    "val_perplexity": round(math.exp(val), 2),
                }
            )
            # Early stopping by checkpoint: on a small corpus train loss keeps falling while
            # val loss turns up (overfitting/memorisation). Keep the best-generalising weights.
            if val < best_val:
                best_val = val
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, tok, history


def save(model: GPT, tok: CharTokenizer, path: str | Path) -> None:
    torch.save({"cfg": model.cfg.__dict__, "state": model.state_dict(), "chars": tok.chars}, path)


def load(path: str | Path, device: str = "cpu") -> tuple[GPT, CharTokenizer]:
    ckpt = torch.load(path, map_location=device)
    tok = CharTokenizer("")
    tok.chars, tok.stoi = ckpt["chars"], {c: i for i, c in enumerate(ckpt["chars"])}
    model = GPT(GPTConfig(**ckpt["cfg"]))
    model.load_state_dict(ckpt["state"])
    return model.to(device).eval(), tok
