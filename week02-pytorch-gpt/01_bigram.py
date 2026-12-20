"""
Step 8 — the BIGRAM, now in PyTorch (tensors). The on-ramp from your scalar engine.

You already understand the bigram cold (train_lm.py). This file does the SAME thing,
but with tensors instead of a Python loop over Value objects — so it runs fast and on
the GPU. The goal here is NOT new concepts; it's getting comfortable with:
  - the (B, T, C) tensor shape
  - nn.Embedding  (= your W lookup table, as a PyTorch layer)
  - F.cross_entropy  (= your -log(probs[target]), bundled)
  - the PyTorch training loop (zero_grad -> backward -> step)

    ../.venv/bin/python 01_bigram.py     (run from this folder)

YOUR JOB: the 2 lines marked YOUR CODE HERE.
--------------------------------------------------------------------------------
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(42)

# ------------------------------------------------------------------
# 1. DATA  (scaffolding) — names, newline-separated into one stream
# ------------------------------------------------------------------
words = [
    "aarav", "aditya", "akash", "amit", "anand", "anil", "ankit", "arjun", "arun", "ashok",
    "deepak", "dev", "dhruv", "gaurav", "harsh", "ishaan", "karan", "kiran", "krishna", "kunal",
    "mohan", "naveen", "nikhil", "nitin", "pankaj", "rahul", "raj", "rakesh", "ravi", "rohan",
    "rohit", "sachin", "sagar", "sahil", "sandeep", "sanjay", "shiv", "sumit", "varun", "vikram",
    "aarti", "aditi", "ananya", "anjali", "asha", "deepa", "divya", "gita", "isha", "kavya",
    "lata", "maya", "meera", "neha", "nisha", "pooja", "priya", "radha", "rani", "riya",
    "seema", "shreya", "sneha", "sunita", "swati", "tara", "usha",
]
text = "\n".join(words)                     # one big string; '\n' marks name boundaries
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join(itos[i] for i in l)

data = torch.tensor(encode(text), dtype=torch.long)   # the whole corpus as one 1-D tensor
print(f"vocab_size = {vocab_size}, corpus = {len(data)} chars")

# ------------------------------------------------------------------
# 2. BATCHING  (scaffolding) — sample B random chunks of length T
# ------------------------------------------------------------------
batch_size = 32      # B: how many sequences in parallel
block_size = 10       # T: context length (chars per sequence)

def get_batch():
    # pick B random start positions
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])        # (B, T) inputs
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix]) # (B, T) targets (shifted by 1)
    return x, y

# ------------------------------------------------------------------
# 3. THE MODEL  (scaffolding + YOUR CODE HERE)
# ------------------------------------------------------------------
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # nn.Embedding(vocab_size, vocab_size) is your W: a (V x V) lookup table.
        # Row i = the scores for the next char given current char i.
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # ---------------- YOUR CODE HERE (1/2): the lookup ----------------
        # idx is (B, T) token indices. Look them up in the embedding table to get
        # logits of shape (B, T, C) where C = vocab_size.
        # This is EXACTLY your bigram's W[ix] — a row lookup — as a PyTorch layer.
        #
        # logits = ...   (call self.token_embedding_table on idx)
        logits = self.token_embedding_table(idx)
        # logits = [vocab_size]
        # for i in idx :
        #     logits[i] = self.token_embedding_table[idx][i]

        # ------------------------------------------------------------------

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            # ---------------- YOUR CODE HERE (2/2): the loss ----------------
            # F.cross_entropy expects logits shaped (N, C) and targets shaped (N),
            # but ours are (B, T, C) and (B, T). Flatten the B and T axes together
            # into one big N = B*T, then call F.cross_entropy.
            # (F.cross_entropy = softmax + -log(prob of target), bundled — your old
            #  -probs[target].log(), done over the whole batch at once.)
            # loss = None   # <-- replace me (3 lines: two .view() reshapes + F.cross_entropy)
            logits_flat  = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

            # ----------------------------------------------------------------
        return logits, loss

    def generate(self, idx, max_new_tokens):
        # autoregressive generation — same loop as your minigpt.generate()
        for _ in range(max_new_tokens):
            logits, _ = self(idx)              # (B, T, C)
            logits = logits[:, -1, :]          # take the LAST position -> (B, C)
            probs = F.softmax(logits, dim=-1)  # -> probabilities
            idx_next = torch.multinomial(probs, num_samples=1)  # sample one -> (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)             # append -> (B, T+1)
        return idx

# ------------------------------------------------------------------
# 4. TRAIN  (scaffolding) — the PyTorch loop (same shape as yours)
# ------------------------------------------------------------------
model = BigramLanguageModel(vocab_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

for step in range(3000):
    xb, yb = get_batch()
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)   # zero the grads (your p.grad = 0.0)
    loss.backward()                         # fill the grads (your loss.backward())
    optimizer.step()                        # update weights (your p.data -= lr*p.grad)
    if step % 500 == 0 or step == 2999:
        print(f"step {step:4d}  loss {loss.item():.4f}")

# ------------------------------------------------------------------
# 5. GENERATE  (scaffolding — the payoff)
# ------------------------------------------------------------------
print("\nGenerated names:")
start = torch.tensor([[stoi["\n"]]], dtype=torch.long)   # start from a newline (B=1, T=1)
out = model.generate(start, max_new_tokens=200)[0].tolist()
print(decode(out))
