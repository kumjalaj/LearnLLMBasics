# Attention — Recap

*Step 5 of my from-scratch LLM course. Code: `attention.py`, built on my own autograd engine (`engine.py`). This is THE mechanism behind transformers / GPT.*

---

## The Problem It Solves

My **bigram** model (`train_lm.py`) predicted the next char from the **current char only** — one `W[ix]` lookup. It could never see more than one character of context. That's its hard ceiling (loss floored at ~0.79).

**Attention lets every token look at the other tokens and pull in information from the ones it finds relevant** — cheaply, without an exploding n-gram table. It's the one piece standing between a bigram and a real GPT.

---

## The Core Idea: Query, Key, Value

Each token plays three roles, each a learned projection of its embedding:

| | question it answers | how it's made |
|---|---|---|
| **Q** (query) | "what am I looking for?" | `Wq @ x` |
| **K** (key)   | "what do I contain?" | `Wk @ x` |
| **V** (value) | "what do I pass on if chosen?" | `Wv @ x` |

`Wq`, `Wk`, `Wv` are the **trainable knobs** (like `W` in the bigram). They have real gradients — `backward()` flows through the whole thing for free, because attention is built only from `*`, `+`, `exp`, `/` that the engine already knows.

### The three steps (for each token i)

```
1. SCORE:   score_j = Q_i · K_j      for every token j     ← "how relevant is j to me?"  (a dot product)
2. WEIGHT:  w = softmax(scores)                             ← turn matches into weights that sum to 1
3. BLEND:   out_i = Σ_j  w_j · V_j                          ← weighted sum of everyone's Value
```

- **Score = dot product** of my query with your key. High = "you're relevant to me."
- **Weight = softmax** of the scores (NOT sigmoid — see below).
- **Blend = weighted sum** — the exact same multiply-then-sum as cross-entropy `Σ p·log q`.

**The output is NOT the weight matrix — it's the blended vectors.** Each token starts knowing only itself and comes out as a **context-aware vector** that contains information about the tokens around it. Those output vectors are what attention hands onward.

---

## What I Saw (the payoff)

Weight matrix (row i = how much token i attends to each token j). Tokens 0 and 2 had identical embeddings:

```
          tok0  tok1  tok2
  tok0   0.40  0.19  0.40     ← attends equally to itself and token 2 (identical twins)
  tok1   0.27  0.47  0.27     ← attends most to itself (it's unique)
  tok2   0.40  0.19  0.40     ← identical to row 0, as predicted
```

- **Identical embeddings → identical rows.** Same query → same attention pattern. Confirmed.
- **Every row sums to 1.00** — because softmax divides by the total.

---

## Key "Why"s

### softmax vs sigmoid (I kept mixing these up)

- **sigmoid** squashes **one** number into [0,1], independently. Outputs do NOT sum to 1. Use for "yes/no on one thing."
- **softmax** takes a **whole vector** and makes it sum to **exactly 1** — because it divides each `exp(score)` by the **total of all** of them. Use for "pick ONE of many."
- Attention rows must sum to 1 (a token spends 100% of its attention budget), so it's **softmax**. The "÷ total" is the whole difference.

### Attention weights are RELATIVE, not absolute

Softmax is a **competition**. When I changed token 2 to be different from token 0:
- `tok0 → tok2` weight went **down** (less overlap → less attention — my intuition was right).
- BUT `tok0 → tok0` (self) went **up**, even though token 0 didn't change at all.

Why: token 2 got weaker → the softmax **denominator shrank** → everyone else's share grew. A token's weight can change even when its own score is frozen, because softmax normalizes against all the others. (Same competitive behavior as the bigram's next-char probabilities.)

---

## The Causal Mask (what makes it a GPT)

A language model predicts the **next** token, so token i must **not see the future** (tokens after it) — that would be cheating (peeking at the answer).

**The fix:** before softmax, set every future score (`j > i`) to a huge negative number (`-1e9`). Then `exp(-1e9) = 0`, so future tokens get weight ~0 and drop out of the blend.

```python
for j in range(T):
    if j > i:
        scores[j] = Value(-1e9)
```

Result — a **lower-triangular** weight matrix (upper-right = the masked future):

```
          tok0  tok1  tok2
  tok0   1.00  0.00  0.00     ← first token: sees only itself
  tok1   0.36  0.64  0.00     ← sees tokens 0 and 1, NOT 2
  tok2   0.40  0.19  0.40     ← last token: sees everything
```

That triangle **is** the "no peeking at the future" rule, made visible. This one change turns self-attention into a **decoder** — the exact architecture behind GPT.

---

## The Big Takeaway

Attention doesn't generate text directly. It **upgrades each token's vector to include context**, then hands those vectors to the same next-token-prediction head I already built (`softmax → -log(prob)` from the bigram). Same ending, richer middle.

A full transformer LM = **attention (context-aware vectors) → prediction head (softmax) → same train loop as always.** GPT is this, stacked many layers deep, with a vastly bigger vocabulary and context.

**Next:** wire the attention output into a prediction head + training loop → a tiny working GPT that trains and generates.
