"""
Step 11 — the FULL GPT: Blocks (attention + feed-forward) with residuals + LayerNorm,
STACKED n_layer deep. This is essentially nanoGPT.

What's new vs 04:
  - a Block = attention + feed-forward, each wrapped with a RESIDUAL (x = x + layer(x))
    and preceded by a LayerNorm (stabilizes training)
  - n_layer Blocks STACKED (depth) — the model can now reason in multiple rounds
  - a final LayerNorm before the prediction head
  - runs on the MPS GPU (your M4) since it's bigger now

    ../.venv/bin/python 05_gpt.py

YOUR JOB: the 2 residual lines in Block.forward (marked YOUR CODE HERE).
--------------------------------------------------------------------------------
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(42)
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device = {device}")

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

# ---- hyperparameters ----
batch_size = 64
block_size = 64          # T: context length
n_embd = 128             # D: embedding dimension
n_head = 4               # heads per block  (head_dim = 128/4 = 32)
n_layer = 3              # NUMBER OF BLOCKS stacked (depth)
head_size = n_embd // n_head
eval_interval = 500
eval_iters = 100
max_steps = 3000

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)      # move the batch to the GPU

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

# ---- building blocks (your code from 02–04, unchanged) ----
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
    def forward(self, x):
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)
        wei = (q @ k.transpose(-2, -1)) * (head_size ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        return wei @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_head * head_size, n_embd)
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(out)

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.ReLU(), nn.Linear(4 * n_embd, n_embd),
        )
    def forward(self, x):
        return self.net(x)

# ------------------------------------------------------------------
# A BLOCK: attention + feed-forward, with RESIDUALS + LayerNorm  (YOUR CODE HERE)
# ------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa   = MultiHeadAttention(n_head, n_embd // n_head)  # communication
        self.ffwd = FeedForward(n_embd)                          # computation
        self.ln1  = nn.LayerNorm(n_embd)                         # norm before attention
        self.ln2  = nn.LayerNorm(n_embd)                         # norm before feed-forward

    def forward(self, x):
        # ===== RECONSTRUCT (1/3): the two residual sublayers =====
        # A block runs TWO sublayers, each wrapped as a residual (add its output back to x),
        # with its OWN LayerNorm applied to x FIRST.
        #   - sublayer A: attention  (you have self.sa and self.ln1)
        #   - sublayer B: feed-forward (you have self.ffwd and self.ln2)
        # Recall: residual = "x = x + (what the sublayer computed from a normed x)".
        # Write both lines yourself (no answer given).
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x) )
        # =========================================================
        return x

# ------------------------------------------------------------------
# the GPT model: embeddings -> stacked Blocks -> final LayerNorm -> head
# ------------------------------------------------------------------
class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # ===== RECONSTRUCT (2/3): STACK n_layer Blocks =====
        # Make a stack of `n_layer` Block(n_embd, n_head) modules that run one after another.
        # Hint: nn.Sequential(*[ ...one Block per layer... ]) — a list comprehension over n_layer.
        #self.blocks = nn.Sequential(Block(n_head,temp) for temp in range(n_layer))   # <-- build the stack of blocks
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        # ===================================================
        self.ln_f = nn.LayerNorm(n_embd)                 # final norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                               # (B,T,n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,n_embd)
        # ===== RECONSTRUCT (3/3): the forward FLOW =====
        # Assemble the forward pass, in order:
        #   (a) combine token + position embeddings
        #   (b) run them through the stacked blocks (self.blocks)
        #   (c) apply the final LayerNorm (self.ln_f)
        #   (d) project to vocab logits (self.lm_head)
        # Write the 4 lines yourself. (This is the whole GPT, top to bottom.)
        x = tok_emb + pos_emb        # (a) token + position
        x = self.blocks(x)        # (b) blocks
        x = self.ln_f(x)        # (c) final norm
        logits = self.lm_head(x)   # (d) head -> logits
        # ===============================================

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
model = GPT().to(device)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

for step in range(max_steps):
    if step % eval_interval == 0 or step == max_steps - 1:
        losses = estimate_loss()
        print(f"step {step:4d}  train {losses['train']:.4f}  val {losses['val']:.4f}")
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ---- generate ----
print("\n--- generated sample ---")
start = torch.zeros((1, 1), dtype=torch.long, device=device)
out = model.generate(start, max_new_tokens=600)[0].tolist()
print(decode(out))
