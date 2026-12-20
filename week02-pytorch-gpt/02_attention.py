"""
Step 9 — single-head SELF-ATTENTION in PyTorch. Your minigpt, in tensors.

Builds on the bigram. We now:
  - embed tokens into n_embd dims (not straight to vocab) + add POSITION embeddings
  - run ONE self-attention head (Q/K/V, scaled scores, causal mask, softmax, blend)
  - project the result to vocab logits with a final Linear (lm_head)

This is EXACTLY your minigpt attention — same math — but as whole-tensor ops.
Your scalar `dot(Q[i], K[j])` loop becomes one matmul `q @ k.transpose(-2,-1)`.

    ../.venv/bin/python 02_attention.py

YOUR JOB: the 4 spots marked YOUR CODE HERE. Conceptual hints only — no answers given.
Where you need a PyTorch function name you don't know, ask me; then assemble it yourself.
--------------------------------------------------------------------------------
"""

from sympy.printing.dot import Float
import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(42)

# ---- data: tiny-shakespeare (~1M chars) ----
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join(itos[i] for i in l)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))          # 90% train, 10% val (held-out, to see overfitting)
train_data = data[:n]
val_data = data[n:]
print(f"vocab_size = {vocab_size}, train = {len(train_data)}, val = {len(val_data)}")

# ---- hyperparameters ----
batch_size = 32
block_size = 32      # T: context length  (also the max positions we support)
n_embd = 64          # D: embedding dimension
head_size = n_embd   # single head takes the whole embedding dim (head_dim = D, n_head = 1)
eval_interval = 500
eval_iters = 100     # how many batches to average over when estimating loss

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x, y

@torch.no_grad()                   # no gradient tracking during eval (saves memory/compute)
def estimate_loss():
    """Average loss over eval_iters batches for train AND val — a clean, stable readout."""
    out = {}
    model.eval()                   # eval mode (matters once we add dropout/LayerNorm)
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()                  # back to train mode
    return out

# ------------------------------------------------------------------
# ONE self-attention head
# ------------------------------------------------------------------
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        # the three projection matrices (your Wq, Wk, Wv). bias=False like real attention.
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # a fixed lower-triangular matrix for the causal mask (not a parameter -> buffer)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    #  x holds all tokens of all sequences in the batch at once, as embeddings
    # It's a tensor of shape (B, T, n_embd):
    # - B sequences,
    # - each with T tokens,
    # - each token an n_embd-dimensional embedding vector.
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)     # (B, T, head_size)   your K = Wk·x, for every token at once
        q = self.query(x)   # (B, T, head_size)   your Q = Wq·x
        v = self.value(x)   # (B, T, head_size)   your V = Wv·x

        # ---------------- YOUR CODE HERE (1/4): the SCALED scores ----------------
        # Compute the (B, T, T) attention scores = Q · Kᵀ, scaled by 1/√head_size.
        # - matmul q with k, but k must be TRANSPOSED on its last two dims so the
        #   head_size axes meet (think: (B,T,hs) @ (B,hs,T) -> (B,T,T)).
        #   PyTorch: k.transpose(-2, -1) swaps the last two dims.
        # - scale: multiply by head_size ** -0.5  (that's 1/√head_size — the √d_k scaling).
        #wei = None   # <-- write this (one line: q @ (k transposed) * scale)

        kt =  k.transpose(-2, -1)
        wei = (q @ kt) * (head_size ** -0.5)

        # -------------------------------------------------------------------------

        # ---------------- YOUR CODE HERE (2/4): causal mask + softmax ----------------
        # (a) Mask the FUTURE: wherever self.tril[:T,:T] == 0 (upper triangle), set wei
        #     to float('-inf') so softmax gives it 0 weight.
        #     PyTorch: wei.masked_fill(condition, float('-inf'))
        # (b) Softmax over the LAST dim (dim=-1) so each row of weights sums to 1.
        #     PyTorch: F.softmax(wei, dim=-1)

        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))

        wei = F.softmax(wei, dim=-1)
        # ----------------------------------------------------------------------------

        # ---------------- YOUR CODE HERE (3/4): blend the values ----------------
        # out = weighted sum of the value vectors = wei @ v.  (your out_i, all at once)
        # Shapes: (B,T,T) @ (B,T,head_size) -> (B,T,head_size).
        out = (wei@ v)
        # ------------------------------------------------------------------------
        return out

# ------------------------------------------------------------------
# the model: embeddings + one head + a prediction head
# ------------------------------------------------------------------
class AttentionLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)      # token -> n_embd vector
        self.position_embedding_table = nn.Embedding(block_size, n_embd)   # position -> n_embd vector
        self.sa_head = Head(head_size)                                     # one attention head
        self.lm_head = nn.Linear(head_size, vocab_size)                    # context -> vocab logits (your Wo)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                         # (B, T, n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T))          # (T, n_embd)

        # ---------------- YOUR CODE HERE (4/4): add positional encoding ----------------
        # Each token's input = its token embedding + its position embedding.
        # Just add the two tensors. (PyTorch broadcasts (T,n_embd) across the B batch.)
        x = tok_emb + pos_emb
        # -------------------------------------------------------------------------------

        x = self.sa_head(x)          # (B, T, head_size) — run attention
        logits = self.lm_head(x)     # (B, T, vocab_size) — project to next-char scores

        loss = None
        if targets is not None:
            B, T, Cc = logits.shape
            loss = F.cross_entropy(logits.view(B * T, Cc), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]        # crop to last block_size tokens (context window!)
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# ---- train ----
model = AttentionLM()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

max_steps = 10000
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
start = torch.zeros((1, 1), dtype=torch.long)   # start from token 0 (newline)
out = model.generate(start, max_new_tokens=500)[0].tolist()
print(decode(out))
