# Building a GPT in PyTorch — Recap

*Step 7 of my from-scratch LLM course. Code: `week02-pytorch-gpt/` (01_bigram → 05_gpt). This rebuilds the hand-made transformer as a real, trainable GPT using PyTorch tensors — the same math as the scalar engine, but fast and on the GPU. Trained on tiny-Shakespeare (~1M chars), it generates recognizable Shakespeare-like text.*

---

## Why PyTorch (tensors)

The scalar engine (one `Value` object per operation, Python loops) is perfect for *understanding* but far too slow to train anything real. PyTorch expresses the identical math as **tensor operations** — whole arrays processed at once — which run in parallel on a GPU, orders of magnitude faster. The mental shift: **never loop over elements; describe the operation on the whole tensor and let PyTorch vectorize it.**

Everything is a **tensor** — a multi-dimensional array. A scalar is a 0-D tensor, a vector 1-D, a matrix 2-D, and the data flowing through a transformer is 3-D: `(B, T, C)`.

| axis | meaning |
|---|---|
| **B** (batch) | how many sequences are processed in parallel per step (one model, many samples) |
| **T** (time) | position within a sequence |
| **C** (channels) | the vector of numbers at each position (= the embedding dimension, also called `n_embd` / D / `d_model`) |

Input is 2-D `(B, T)` — integer token indices. The first thing the model does is embed them into 3-D `(B, T, C)` vectors.

---

## The PyTorch building blocks

A handful of pieces recur everywhere; each maps to something built by hand earlier.

- **`nn.Module`** — base class for a model. You define `__init__` (the layers/weights) and `forward` (the computation). PyTorch handles `backward()` automatically.
- **`nn.Linear(in, out)`** — a weight matrix of shape `(out, in)` plus a bias. It applies to the **last dimension** of its input and broadcasts over all leading dimensions. So `Linear(64, 256)` applied to `(B, T, 64)` gives `(B, T, 256)` — the same transform run on every token independently. (This is the per-token "weighted sum + bias" from the scalar `matvec`, vectorized.)
- **`nn.Embedding(vocab, dim)`** — a lookup table: integer index → a learned `dim`-vector. This is the embedding table `C`.
- **`F.cross_entropy(logits, targets)`** — softmax + negative-log-likelihood bundled into one call (the hand-written `-log(prob of target)`). It expects logits `(N, C)` and targets `(N)`, so a `(B, T, C)` tensor is flattened with `.view(B*T, C)` first.
- **The training loop** — always three steps:
  ```
  optimizer.zero_grad()   # wipe old gradients
  loss.backward()         # compute gradients
  optimizer.step()        # update every weight
  ```
  This is the hand-written `p.grad = 0`, `loss.backward()`, `p.data -= lr * p.grad`, with an optimizer (AdamW) doing a smarter update.

---

## 1. The bigram (the on-ramp)

The simplest model: `nn.Embedding(vocab_size, vocab_size)` — a V×V table where row `i` is the scores for the next character given current character `i`. Looking up a batch of indices gives logits `(B, T, vocab_size)` directly. Trained, it predicts the next char from the current one; it floors out quickly because it only sees one character of context.

---

## 2. Single-head self-attention (in tensors)

The core mechanism, now as tensor operations. For input `x` of shape `(B, T, C)`:

```
k = Wk(x)                              # keys   (B, T, head_size)   — all tokens at once
q = Wq(x)                              # queries
v = Wv(x)                              # values
wei = (q @ k.transpose(-2,-1)) / √head_size   # scores (B, T, T) — all pairs at once
wei = wei.masked_fill(future == 0, -inf)      # causal mask: zero out the future
wei = softmax(wei, dim=-1)                     # weights, each row sums to 1
out = wei @ v                                  # blend values (B, T, head_size)
```

Key points:
- **`Wq`, `Wk`, `Wv`** are `nn.Linear` layers. Calling them on `x` produces Q, K, V for **all tokens in parallel** — no loop.
- **`q @ k.transpose(-2,-1)`** computes **every** pairwise score `Q_i · K_j` in one matrix multiply, giving a `(B, T, T)` matrix. The transpose lines up the `head_size` axes so the dot products come out.
- **Causality by masking:** the model computes *all* scores (including future ones), then sets the future to `-inf` so softmax gives them weight 0. It doesn't compute less — it masks. (More total work, but fully parallel — which is why transformers train faster than sequential RNNs.)
- **`/√head_size`** (scaled attention): the dot product's magnitude grows with `head_size`, which would push softmax toward a peaky, near-one-hot distribution (killing gradients). Dividing by √head_size keeps it smooth and trainable.

Positional information is added separately: a second embedding table maps each **position** to a vector, and `x = token_embedding + position_embedding`. (Attention is order-blind on its own; this tells it where each token sits — and it imposes a maximum sequence length = the context window.)

---

## 3. Multi-head attention

Run several attention heads **in parallel**, each on a slice of the embedding, then combine:

```
head_size = n_embd // n_head          # each head gets D/n_head dims
out = concat([ head_i(x) for each head ], dim=-1)   # (B, T, n_embd)
out = proj(out)                                     # mix the heads
```

- Each head is an independent `Head` module with its **own** Wq/Wk/Wv, so each learns a different relationship.
- The heads' outputs are **concatenated** (stacked side by side) back to `n_embd`, then a **projection** (`nn.Linear(n_embd, n_embd)`) **mixes** them — because the concatenation alone leaves the heads as disjoint chunks; the projection lets each output dimension combine all heads.
- `head_size = n_embd / n_head` because the concatenation must return to `n_embd`, and splitting keeps the total compute equal to one full-size head (N perspectives for the price of one).

---

## 4. Feed-forward (per-token MLP)

After attention gathers context, a small MLP processes each token independently:

```
FFN(x) = Linear(4*n_embd → n_embd)( ReLU( Linear(n_embd → 4*n_embd)(x) ) )
```

This is the classic `Linear → nonlinearity → Linear` (the same structure that solves XOR), applied per token. Two points:
- **Attention gathers; feed-forward computes.** Attention is mostly linear mixing (a weighted average of values) — it moves information around. The FFN adds **non-linear per-token processing**, which is what lets the model actually *transform* representations (compose letters into words). Without a non-linearity, stacked linear layers collapse into one.
- **The 4× expansion** gives the hidden layer more neurons → more capacity to approximate complex functions. 4× is a convention.

---

## 5. The transformer block (residuals + LayerNorm)

A **block** bundles the two sublayers — attention and feed-forward — each wrapped in a **residual** and preceded by a **LayerNorm**:

```
x = x + attention( LayerNorm(x) )
x = x + feedforward( LayerNorm(x) )
```

**Residual connection (`x = x + sublayer(x)`):** instead of *replacing* `x` with the sublayer's output, *add* the output to `x`. Two reasons:
1. **Each layer refines rather than rewrites** — the sublayer computes a small *change* to add, so information is preserved through many layers (like editing a document instead of rewriting it).
2. **Gradient highway** — the `+ x` gives gradients a direct path backward, bypassing the sublayer. Without it, gradients vanish through a deep stack and the model won't train. This is what makes deep transformers trainable.

There are **two** residual additions per block because there are **two** sublayers (attention and feed-forward); each gets its own residual.

**LayerNorm:** normalizes each token's vector to mean 0, standard deviation 1 (then applies a learned scale and shift). It's a **stabilizer** — it keeps values in a healthy range as they flow through many layers, so training stays stable. Each sublayer gets its own LayerNorm (applied to the input before the sublayer — "pre-norm").

---

## 6. Stacking blocks (depth)

The full model stacks `n_layer` blocks, each refining the previous one's output:

```
x = embeddings
x = blocks(x)          # n_layer blocks, one after another
x = final_LayerNorm(x)
logits = lm_head(x)    # project to vocab scores
```

**Why depth:** one block is one round of gather + compute — limited. Stacking lets the model reason in **multiple rounds**, each building on the last: early layers capture local patterns (letters, syntax), later layers build meaning and long-range relationships. Some tasks need multiple steps (e.g. identify the nouns, *then* resolve a pronoun to one of them) — one layer can't do multi-step reasoning; depth can. More layers = more capacity for deeper, compositional "thinking."

---

## 7. The full forward pass

```
idx (B, T) integer indices
  → token_embedding + position_embedding   → (B, T, n_embd)
  → stacked blocks (attention + feed-forward, with residuals + LayerNorm)
  → final LayerNorm
  → lm_head (Linear to vocab)              → logits (B, T, vocab_size)
  → (training) cross-entropy vs the true next tokens
  → (generation) softmax the last position, sample, append, repeat
```

Generation is autoregressive: predict the next-token distribution at the last position, sample one token, append it, feed back, repeat — cropping the context to the last `block_size` tokens (the sliding context window).

---

## Practical training notes

- **Train/validation split.** Hold out ~10% of the data; report loss on both. If validation loss stops improving while training loss keeps dropping, the model is **overfitting** (memorizing rather than generalizing). The gap between train and val is the signal to watch.
- **Clean loss estimates.** A single batch's loss is noisy; average over many batches (with gradients disabled) for a stable readout.
- **GPU.** Move the model and each batch to the device (`mps` on Apple Silicon, `cuda` on NVIDIA). Worth it once the model has multiple layers; for tiny models the CPU is often faster due to transfer overhead.

---

## Lessons learned by experiment

Three things that are easy to assume but better to *see*:

1. **More capacity hits a data ceiling.** On a tiny dataset, increasing the embedding size past a point stops helping — the data, not the model, becomes the bottleneck. Model size and data must be balanced (the scaling-law idea). You can't out-model a data shortage.
2. **More steps hit an architecture ceiling.** Once a model converges, extra training steps do nothing — the loss plateaus. To go lower you need a *better architecture*, not more steps.
3. **Architecture is the real lever.** When capacity and steps are exhausted, adding architecture (multi-head → feed-forward → depth) is what breaks through. Each piece added here lowered the loss, visibly:
   ```
   bigram 2.5 → single-head 2.33 → multi-head 2.13 → +feed-forward 1.95 → full GPT ~1.75 (val)
   ```

---

## Reading the loss

Cross-entropy loss is in `[0, ∞)`. Interpret it two ways:
- **Compare to `ln(vocab_size)`** — the random-guessing baseline (for 65 chars, `ln(65) ≈ 4.17`). An untrained model starts there.
- **Perplexity = `e^loss`** — the "effective number of choices" the model is deciding among. A val loss of 1.75 → `e^1.75 ≈ 5.8` → it narrowed 65 characters down to ~6 effective choices.

The achievable minimum is the data's entropy, not 0 — language is genuinely uncertain, so the loss plateaus above zero.

---

## The one-paragraph summary

A GPT in PyTorch is the hand-built transformer expressed as tensor operations on a `(B, T, C)` array, trained fast on a GPU. Tokens are embedded (plus positional embeddings), then flow through a stack of **blocks**; each block runs **multi-head masked self-attention** (gather context from previous tokens, in parallel via `softmax(Q·Kᵀ/√d)·V`) and a **per-token feed-forward MLP** (non-linear processing), each wrapped in a **residual** (`x = x + sublayer(x)`, a gradient highway that makes depth trainable) and preceded by **LayerNorm** (a stabilizer). A final LayerNorm and a linear head produce next-token logits, trained with cross-entropy and generated autoregressively by sampling. Stacking blocks gives depth (multi-round reasoning); multi-head gives parallel perspectives; the feed-forward gives non-linearity; residuals + LayerNorm make deep stacks trainable. That is a complete transformer — the same architecture as production LLMs, just smaller.
