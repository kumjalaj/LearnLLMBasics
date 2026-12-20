"""
Step 10 — MULTI-HEAD attention. Several heads in parallel, each on a D/n_head slice.

Change from single head:
  - head_size is now n_embd // n_head  (each head gets a SLICE of the embedding, not all of it)
  - a MultiHeadAttention module runs n_head copies of Head and CONCATENATES their outputs
  - a projection mixes the concatenated heads back to n_embd

This is the "multiple perspectives" upgrade: each head learns a different relationship.
On real data it should push the loss below the single-head ~2.3 ceiling.

    ../.venv/bin/python 03_multihead.py

YOUR JOB: the 1 spot marked YOUR CODE HERE (MultiHeadAttention.forward).
--------------------------------------------------------------------------------
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(42)

# ---- data: tiny-shakespeare ----
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join(itos[i] for i in l)
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"vocab_size = {vocab_size}, train = {len(train_data)}, val = {len(val_data)}")

# ---- hyperparameters ----
batch_size = 32
block_size = 32
n_embd = 64
n_head = 4                       # NEW: number of attention heads
head_size = n_embd // n_head     # each head gets D/n_head = 16 dims (the slice)
eval_interval = 500
eval_iters = 100

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# ------------------------------------------------------------------
# ONE head (your code from 02 — unchanged, now operates on a D/n_head slice)
# ------------------------------------------------------------------
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        wei = (q @ k.transpose(-2, -1)) * (head_size ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        out = wei @ v
        return out

# ------------------------------------------------------------------
# MULTI-HEAD attention  (YOUR CODE HERE)
# ------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, head_size):
        super().__init__()
        # n_head independent heads (each gets its own Wq/Wk/Wv via its own Head)
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        # a projection to MIX the concatenated head outputs back to n_embd
        self.proj = nn.Linear(n_head * head_size, n_embd)

    def forward(self, x):
        # ---------------- YOUR CODE HERE: run heads, concat, project ----------------
        # (1) Run EACH head on x and CONCATENATE their outputs along the LAST dim.
        #     Each head outputs (B, T, head_size); concatenating n_head of them gives
        #     (B, T, n_head*head_size) = (B, T, n_embd).
        #     Use: torch.cat([ ...one output per head in self.heads... ], dim=-1)
        #     (a list comprehension over self.heads, calling each head h on x)
        #
        # (2) Then pass the concatenated result through self.proj (mixes the heads).
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)   # <-- (2) project with self.proj
        # ----------------------------------------------------------------------------
        return out

# ------------------------------------------------------------------
# FEED-FORWARD  (YOUR CODE HERE) — a per-token MLP. Your XOR layer, applied to each token.
# ------------------------------------------------------------------
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        # ---------------- YOUR CODE HERE: the per-token MLP ----------------
        # Build an nn.Sequential with THREE layers (your XOR layer: Linear -> nonlinearity -> Linear):
        #   (1) nn.Linear(n_embd, 4 * n_embd)   -- expand to a 4x bigger "scratch space"
        #   (2) nn.ReLU()                        -- the nonlinearity (your tanh, but ReLU here)
        #   (3) nn.Linear(4 * n_embd, n_embd)    -- contract back to n_embd
        # Assign it to self.net.
        self.net = nn.Sequential(nn.Linear(n_embd ,4*n_embd), nn.ReLU() , nn.Linear(4*n_embd, n_embd))

        # ------------------------------------------------------------------
    def forward(self, x):
        return self.net(x)   # (B, T, n_embd) -> (B, T, n_embd), applied per token

# ------------------------------------------------------------------
# the model (multi-head attention + feed-forward)
# ------------------------------------------------------------------
class AttentionLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_heads = MultiHeadAttention(n_head, head_size)   # attention: COMMUNICATION
        self.ffwd = FeedForward(n_embd)                         # feed-forward: COMPUTATION
        self.lm_head = nn.Linear(n_embd, vocab_size)

    # idx = the raw input tokens as numbers
    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T))
        x = tok_emb + pos_emb
        x = self.sa_heads(x)             # (B, T, n_embd) — attention (gather info across tokens)
        x = self.ffwd(x)                 # (B, T, n_embd) — feed-forward (process each token)
        logits = self.lm_head(x)         # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, Cc = logits.shape
            loss = F.cross_entropy(logits.view(B * T, Cc), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# ---- train ----
model = AttentionLM()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

max_steps = 5000
for step in range(max_steps):
    if step % eval_interval == 0 or step == max_steps - 1:
        losses = estimate_loss()
        print(f"step {step:4d}  train {losses['train']:.4f}  val {losses['val']:.4f}")
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ------------------------------------------------------------------
# THE FEED-FORWARD AS AN EQUATION (like show_equation.py did for XOR)
# FFN(x) = W2 · ReLU(W1 · x + b1) + b2   — your XOR layer, per token.
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("FEED-FORWARD AS AN EQUATION")
print("=" * 60)
W1 = model.ffwd.net[0].weight     # (4*n_embd, n_embd)
b1 = model.ffwd.net[0].bias       # (4*n_embd,)
W2 = model.ffwd.net[2].weight     # (n_embd, 4*n_embd)
b2 = model.ffwd.net[2].bias       # (n_embd,)
print("\n  FFN(x) = W2 @ ReLU(W1 @ x + b1) + b2   (your XOR layer: Linear -> ReLU -> Linear)\n")
print(f"  W1: {tuple(W1.shape)} = {W1.numel():,} numbers   (expand  {n_embd} -> {4*n_embd})")
print(f"  b1: {tuple(b1.shape)} = {b1.numel():,} numbers")
print(f"  W2: {tuple(W2.shape)} = {W2.numel():,} numbers   (contract {4*n_embd} -> {n_embd})")
print(f"  b2: {tuple(b2.shape)} = {b2.numel():,} numbers")
ffn_params = W1.numel() + b1.numel() + W2.numel() + b2.numel()
print(f"  -> FFN total fitted coefficients: {ffn_params:,}")
print(f"\n  a peek at the fitted W1 (first row, first 6 of {n_embd}):")
print(f"    {[round(v, 3) for v in W1[0, :6].tolist()]}  ...")
total = sum(p.numel() for p in model.parameters())
print(f"\n  WHOLE MODEL: {total:,} parameters (vs your XOR's 17, your bigram's 64)")
print("  The *formula* is small; the *coefficients* are too many to print as an equation.")

# ---- generate ----
print("\n--- generated sample ---")
start = torch.zeros((1, 1), dtype=torch.long)
out = model.generate(start, max_new_tokens=500)[0].tolist()
print(decode(out))
