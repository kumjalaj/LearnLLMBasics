# Scaling to Real Transformers — Recap

*Step 7 of my from-scratch LLM course. This bridges the hand-built scalar mini-GPT (`minigpt.py`) to how real transformers are actually built — tensors and batching for speed — and fills in the attention details a production model needs: scaled dot-product attention, positional encoding, multi-head attention, and context windows. Reference code: Karpathy's nanoGPT (`model.py`).*

---

## Why this step exists

The scalar engine (one `Value` object per operation, Python loops) is perfect for *understanding* but hopelessly slow at scale — training on even ~100 short sequences takes minutes. Real models express the exact same math as **tensor operations** (big array multiplies) that run in parallel on a GPU, ~1000× faster. This note is about that reformulation, plus the handful of attention details that separate a toy from a real transformer.

Everything here computes the **same results** as the hand-built version — it's a change of *implementation* (and a few additions), not of *concept*.

---

## 1. From loops to tensors: the (B, T, C) shape

Real models process data as a 3-dimensional tensor with shape **(B, T, C)**:

| axis | name | meaning |
|---|---|---|
| **B** | Batch | how many sequences are processed **at once**, in parallel |
| **T** | Time | position within a sequence (1st token, 2nd token, …) |
| **C** | Channels | the vector of numbers stored at each position |

Read `(B, T, C)` as: *"for each of B sequences, at each of T positions, a vector of C numbers."* B and T **locate** a cell; C is **what's stored** in it.

**Worked example.** Three sequences (`emma`, `anna`, `mila`), each 4 characters. As token indices this is a (B=3, T=4) grid:

```
          T=0   T=1   T=2   T=3
 seq0:     e     m     m     a
 seq1:     a     n     n     a
 seq2:     m     i     l     a
```

After the model runs, each cell holds a C-vector (e.g. the next-token scores), making it (B=3, T=4, C). The input is 2D (one token index per cell); the output is 3D (a vector per cell).

Three things that are easy to confuse — they are **different counts**:
- **T** = sequence length (how many tokens in this sequence). From the data.
- **V** = vocabulary size (how many distinct tokens exist). A fixed property of the dataset.
- **C** = the size of the vector at each position. At the model's output C = V (next-token scores); inside the model C = the embedding dimension.

**B (batching) is the main new idea.** The hand-built version processed one sequence at a time (a Python `for word in words` loop). Batching stacks B sequences into one tensor so the GPU does them simultaneously. Crucially, **sequences in a batch do not interact** — `seq0` never attends to `seq1`. Batching is purely for parallel throughput; each sequence is handled independently, as if alone.

---

## 2. The matmul trick: weighted aggregation is a matrix multiply

The core realization that makes attention fast: **"blend the previous tokens" (a weighted average over positions) is exactly a matrix multiply.**

To average each token with all the tokens before it, build a **lower-triangular, row-normalized** weight matrix `a` and multiply: `c = a @ b`.

```
b (data):                a (weights):                    c = a @ b:
 [[2, 7],                [[1.00, 0.00, 0.00],            [[2,    7   ],   ← just token 0
  [6, 4],                 [0.50, 0.50, 0.00],             [4,    5.5 ],   ← avg of tokens 0,1
  [6, 5]]                 [0.33, 0.33, 0.33]]             [4.67, 5.33]]   ← avg of tokens 0,1,2
```

Row `i` of `c` is the weighted average of `b`'s rows up to position `i`. Two jobs are encoded in the **shape** of `a`:
- **Lower-triangular (zeros above the diagonal)** = the **causal mask** — a position gets zero weight on future positions.
- **Rows sum to 1** = it's a proper weighted average (normalization).

This has three equivalent forms, built up in order:
1. **For-loop:** average previous tokens one position at a time (slow, sequential).
2. **Matrix multiply `a @ b`:** the same averages, all positions at once (fast, parallel).
3. **`softmax(masked scores) @ b`:** build `a` from *scores* instead of hardcoding it. Set future positions to `−∞` (so `softmax` gives them weight 0), softmax each row. With zero scores this reproduces the uniform average; with real scores from `Q·K`, it becomes **attention** (data-dependent weights).

The `−∞` trick works because `softmax(−∞) = e^{−∞} = 0` — a masked position contributes nothing. (In practice a large negative number like `−1e9` stands in for `−∞`.)

---

## 3. Why the matmul form matters: parallelism, and why transformers beat RNNs

A running/incremental average (`c[i] = f(c[i−1], …)`) does *less* total work — O(T) — but has a **sequential dependency**: each step must wait for the previous one. The matmul recomputes each row's full weighted sum independently — *more* work, O(T²) — but with **zero dependency**, so all rows compute in parallel.

This is the classic **work vs. depth** tradeoff:

| approach | total work | critical path (depth) | GPU-friendly? |
|---|---|---|---|
| incremental (sequential) | O(T) (low) | O(T) (long serial chain) | no |
| matrix multiply | O(T²) (high) | O(1) per layer (parallel) | yes |

**GPUs optimize for low depth, not low work.** With thousands of cores available, it's worth doing more total arithmetic if it collapses the serial chain into one parallel sweep. A matrix multiply is embarrassingly parallel — every output element is an independent dot product — so it saturates a GPU; a dependency chain starves it.

**This is the central reason transformers replaced RNNs.** An RNN's hidden state `h[t] = f(h[t−1], x[t])` is exactly a sequential dependency — it cannot be parallelized across the sequence, so it trains slowly. Attention removes that recurrence: every position is computed independently via matmul, fully parallel. The cost is the O(T²) work (every token attends to every other), which is also **why long context is expensive** — doubling the sequence length quadruples the attention cost.

---

## 4. Q · Kᵀ: all attention scores in one matmul

The attention score between token *i* and token *j* is a single number: the dot product of *i*'s query with *j*'s key, `Q_i · K_j`. Computing this for every pair at once is a matrix multiply with a transpose:

```
Q (T × d)  @  Kᵀ (d × T)  =  scores (T × T)
```

- `Q` is (T × d): T query vectors, each of dimension `d` (= head_dim).
- `K` is (T × d): T key vectors. **Transposing** it to (d × T) turns the keys into *columns*.
- The matmul rule `(A @ B)[i][j] = row i of A · column j of B` then yields exactly `Q_i · K_j` in cell `[i][j]`.

The transpose isn't a hack to make shapes fit — it's the correct arrangement that makes the matmul produce the genuine pairwise dot products. The dot sums over the `d` dimension, so `d` collapses and the result is **T × T** (every token against every token), not T × d. Each row is then masked (future → −∞), softmaxed into weights, and used to blend the value vectors.

---

## 5. Scaled dot-product attention: dividing by √d_k

The real formula divides the scores by the square root of the head dimension *before* softmax:

```
scores = (Q · Kᵀ) / √d_k        (d_k = head_dim)
```

**Why.** `Q · K` sums `d_k` products, so its magnitude grows with `d_k` — statistically its standard deviation is ∝ √d_k. Larger scores push softmax toward a **peaky, near one-hot** distribution, which is harmful: (a) attention becomes razor-sharp before the model has learned anything, and (b) a saturated softmax has near-zero gradient, so training stalls.

**Worked example.** Take the same relative pattern (token 0 twice as relevant as token 1) at two head sizes:

```
head_dim = 4:   raw scores ≈ [2, 1, 0]   → softmax = [0.67, 0.25, 0.09]   (smooth, healthy)
head_dim = 64:  raw scores ≈ [8, 4, 0]   → softmax = [0.98, 0.018, 0.0003] (razor-sharp — collapsed)
```

The bigger head produced larger raw scores purely because the dot product summed more terms (magnitude ∝ √d_k: √64 = 8 vs √4 = 2), and softmax collapsed. Dividing by √d_k fixes it:

```
[8, 4, 0] / √64 = [8, 4, 0] / 8 = [1, 0.5, 0]   → softmax = [0.51, 0.31, 0.19]  (smooth again)
```

**Why √ specifically:** the standard deviation grows like √d_k, so dividing by √d_k restores unit-ish variance. Dividing by d_k itself would over-flatten the scores; √d_k is exactly the right correction. The effect keeps softmax in a healthy, trainable regime regardless of head size.

---

## 6. The complete attention formula

Putting it together — the canonical scaled dot-product attention:

```
Attention(Q, K, V) = softmax( (Q · Kᵀ) / √d_k ) · V
```

Reading it: score every query against every key (`Q · Kᵀ`), scale by √d_k, softmax into weights that sum to 1 (with the causal mask applied first for a decoder), then blend the value vectors by those weights. This single expression is the heart of every transformer. A decoder (GPT-style) adds the causal mask; everything else is this formula.

---

## 7. Positional encoding (and the context window it creates)

Attention is **order-blind**: `Q · K` doesn't know whether token *j* is adjacent to or far from token *i*. The scores depend only on the vectors' *contents*, not their positions. So a transformer must be *told* where each token sits.

**The fix:** a second embedding table for positions. Each token's input vector becomes the **sum** of its token embedding and a position embedding:

```
x[t] = token_embedding[idx[t]] + position_embedding[t]
         "what this token is"      "where it sits"
```

Both are vectors of size C; they are added element-wise (keeping the vector size C, so nothing downstream changes). The model learns to use the positional component. Adding (rather than concatenating) is standard and keeps dimensions clean.

**The hidden consequence — the context window.** The position table has a fixed number of rows, one per supported position (say `MAX_T`). The model therefore *cannot* process a sequence longer than `MAX_T` — there is no position embedding for position `MAX_T` or beyond. **This is exactly why every real LLM has a maximum context length** (e.g. "128K context" = 128K position slots). Feed it more and it has no position vector for the overflow. Generation code handles this by cropping the input to the last `MAX_T` tokens (a sliding window) — so arbitrarily long generation only ever attends to the most recent `MAX_T` positions.

---

## 8. Multi-head attention

A **head** is one complete attention computation: one set of Q/K/V projections, one `softmax(Q·Kᵀ/√d_k)·V`. A single head can only track **one kind of relationship** (it has one notion of "relevant").

**Multi-head attention** runs several heads **in parallel**, each with its *own* Q/K/V weights, all on the **same sequence**. Each head learns a different relationship (one might track subject→verb, another adjective→noun, another nearby position). Their outputs are concatenated and mixed. It is simply the single-head mechanism, copied N times with separate weights, run side by side.

**Head size is split, not duplicated:**

```
head_dim = d_model / n_head
```

The reason is two-fold:
- **Concatenation constraint:** the N heads' outputs are concatenated back into a `d_model`-sized vector (to feed the next layer). So `N × head_dim = d_model`, which forces `head_dim = d_model / n_head`.
- **Constant cost:** splitting `d_model` across heads (rather than giving each head the full `d_model`) means N heads cost the same total parameters and compute as one full-sized head. The N heads' projection matrices — each `(d_model/n_head) × d_model` — sum to exactly `d_model × d_model`, identical to a single head. Multi-head gives N perspectives for the price of one; it reorganizes a fixed budget into N subspaces rather than adding capacity.

In practice you choose `n_head`, and `head_dim` falls out as `d_model / n_head` (and `d_model` must be divisible by `n_head`). Head dimension is conventionally kept around **64–128**; models scale by adding heads and layers, not by enlarging each head. (With a single head, `head_dim = d_model` — the one head takes the whole representation.)

**Not to be confused with cross-attention.** "Multi-head" is about *how many heads* (all on the same sequence). **Cross-attention** is a different axis: Q comes from one sequence while K and V come from *another* sequence (e.g. a translation decoder consulting an encoded input). These are independent — a model can have multi-head self-attention, multi-head cross-attention, etc. A GPT-style decoder uses multi-head **self**-attention: many heads, all on the current sequence, no cross-attention.

---

## 9. Reading the loss: perplexity and the entropy floor

Cross-entropy loss is in `[0, ∞)`, but there is a standard way to interpret the actual number.

- **Compare to `ln(V)`** — the loss of random guessing over V tokens. An untrained model starts near `ln(V)`; how far below it the model gets measures how much it learned. (Vocab 65 → random baseline `ln(65) ≈ 4.17`; vocab 8 → `ln(8) ≈ 2.08`.)
- **Perplexity = `e^loss`** — the standard metric, interpretable as the "effective number of choices" the model is deciding among. Loss 2.5 → perplexity ≈ 12 ("effectively choosing among ~12 options"); loss 1.5 → ≈ 4.5; loss 0 → 1 (certain).
- **`e^(−loss)`** = the average probability the model assigns to the correct token.

Trained losses cluster in an interpretable band (often ~1–3 for language) because the model can never be certain (language is genuinely ambiguous — the **entropy floor** is above 0) and quickly beats random. The achievable minimum is the data's conditional entropy, not 0; the gap between the loss and that floor is the model's remaining error.

---

## 10. Terminology map

The same quantities go by several names across code and papers:

| concept | names seen |
|---|---|
| embedding dimension (size of each token's vector) | `D`, `C`, `d_model`, `n_embd`, hidden size |
| per-head Q/K/V size | `head_dim`, `d_k`, head size |
| number of heads | `n_head`, num_attention_heads |
| raw pre-softmax scores | **logits** (unnormalized scores, one per token) |
| sequence length / vocab size | `T` (positions) / `V` (vocabulary) — different things |

Key relationships: `head_dim = d_model / n_head`; at the model output, `C = V` (logits over vocab); inside the model, `C = d_model`.

---

## The one-paragraph summary

Real transformers compute the same attention math as the hand-built version but express it as **tensor operations** on a `(B, T, C)` array — batching B sequences for GPU parallelism, and replacing the per-position blend loop with a single matrix multiply (`softmax(Q·Kᵀ/√d_k) · V`). The matmul form matters because it removes the sequential dependency that made RNNs slow, trading more total work for full parallelism — which is why transformers won, and why their O(T²) cost makes long context expensive. The production formula adds **√d_k scaling** (to keep softmax from saturating as head size grows), **positional encoding** (because attention is order-blind — which also imposes the model's maximum context length), and **multi-head attention** (N parallel heads splitting the representation into subspaces, each learning a different relationship). The remaining pieces toward a full GPT — stacking many such blocks, the feed-forward layer, residual connections, and LayerNorm — are refinements of this same core, not new ideas.
