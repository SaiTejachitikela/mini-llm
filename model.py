"""
model.py - a tiny GPT (Generative Pre-trained Transformer).

This is the SAME architecture family used by ChatGPT, Claude, Llama, etc.,
just millions of times smaller. Read it top to bottom:

    token ids
       |
    [Token Embedding]  +  [Position Embedding]     -> each token becomes a vector
       |
    [Transformer Block] x N_LAYERS
         - Self-Attention   (tokens "look at" earlier tokens)
         - Feed-Forward     (each token "thinks" on its own)
       |
    [LayerNorm] -> [Linear "lm_head"]               -> a score for every vocab item
       |
    softmax -> probabilities of the NEXT token
"""

import torch
import torch.nn as nn
from torch.nn import functional as F


class SelfAttentionHead(nn.Module):
    """One head of self-attention.

    Every token produces three vectors:
      - Query (Q): "what am I looking for?"
      - Key   (K): "what do I contain?"
      - Value (V): "what will I share if you pick me?"
    Attention score between two tokens = Q . K  (high = relevant).
    """

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Lower-triangular mask: a token may only look at itself and the PAST,
        # never the future (otherwise it could cheat when predicting the next token).
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape                      # batch, time (sequence length), channels
        k = self.key(x)                        # (B, T, head_size)
        q = self.query(x)                      # (B, T, head_size)
        # How much each token cares about every other token:
        scores = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)   # (B, T, T)
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)    # each row sums to 1
        weights = self.dropout(weights)
        v = self.value(x)                      # (B, T, head_size)
        return weights @ v                     # weighted mix of the values


class MultiHeadAttention(nn.Module):
    """Several attention heads in parallel. Each head can learn to focus on a
    different kind of relationship (e.g. one on the previous letter, one on
    the start of the word)."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [SelfAttentionHead(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """A small 2-layer neural network applied to each token separately."""

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One Transformer block = attention (communicate) + feed-forward (compute).
    The `x + ...` parts are "residual connections": they help training by
    letting information skip straight through."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, block_size=64, n_embd=128, n_head=4, n_layer=4, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        # Lookup tables: token id -> vector, position -> vector
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_embedding(idx)                                   # (B, T, n_embd)
        pos = self.position_embedding(torch.arange(T, device=idx.device)) # (T, n_embd)
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                          # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy: how "surprised" the model is by the real next token.
            # Lower loss = better predictions.
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Autoregressive generation: predict one token, append it, repeat."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]          # keep only the last block_size tokens
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature        # scores for the NEXT token only
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # sample (adds creativity)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
