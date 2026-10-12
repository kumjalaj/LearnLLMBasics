# Attention — Recap

*Step 5 of my from-scratch LLM course. Code: `attention.py`, built on my own autograd engine (`engine.py`). This is THE mechanism behind transformers / GPT.*

---

## Why attention exists

A **bigram** model predicts the next character from the **current character only** — a single `W[ix]` lookup. It has no way to use more than one character of context, so its accuracy hits a hard floor no matter how long you train it.

**Attention removes that ceiling.** It lets every token look at the other tokens in the sequence and pull in information from the ones that are relevant to it — and it does this *cheaply*, without the lookup table exploding the way an n-gram table would (bigram = V², trigram = V³, …). Attention is the single idea that separates a toy character model from a real language model.

The output of attention is a set of **context-aware vectors**: each token starts knowing only itself, and comes out as a vector that also encodes information about the tokens around it. Those vectors are then fed into the same next-token prediction head a bigram uses (`softmax → -log(prob)`). So attention is the *richer middle*; the prediction ending is unchanged.

---

## The mechanism: Query, Key, Value

Every token is projected into three vectors, each a learned linear transform of its embedding:

| vector | the question it answers | how it's built |
|---|---|---|
| **Q** — query | "What am I looking for?" | `Wq @ x` |
| **K** — key   | "What do I contain?"     | `Wk @ x` |
| **V** — value | "What do I pass on if I'm chosen?" | `Wv @ x` |

`Wq`, `Wk`, `Wv` are the trainable weights (the knobs gradient descent tunes — the attention equivalent of `W` in the bigram). Because every operation below is built from `*`, `+`, `exp`, `/`, the autograd engine backpropagates through all of it with no extra code.

For a given token `i`, attention runs three steps:

```
1. SCORE   score_j = Q_i · K_j   for every token j      "how relevant is token j to me?"
2. WEIGHT  w = softmax(scores)                           turn the scores into weights that sum to 1
3. BLEND   out_i = Σ_j  w_j · V_j                         weighted sum of everyone's value vector
```

- **Score** is a dot product of token i's query with token j's key. A large dot product means "token j is relevant to token i."
- **Weight** is the softmax of those scores — the step that turns raw relevance into a set of fractions summing to 1 (an "attention budget" the token spends across the sequence).
- **Blend** is a weighted sum: each token's value vector, scaled by how much attention it received, added up. (Same multiply-then-sum shape as cross-entropy `Σ p·log q`.)

---

## Worked example (trace this to rebuild the idea)

Three tokens, where **token 0 and token 2 have identical embeddings**. After running the three steps, the attention-weight matrix (row `i` = how much token `i` attends to each token `j`) comes out as:

```
          tok0  tok1  tok2
  tok0   0.40  0.19  0.40     each row sums to 1.00
  tok1   0.27  0.47  0.27
  tok2   0.40  0.19  0.40
```

Two things to read off it, each a check that the mechanism is working:

1. **Rows 0 and 2 are identical.** Identical embeddings produce identical queries, so they attend to the sequence identically. (Same input → same attention pattern.)
2. **Every row sums to 1.00** — guaranteed by softmax.

Then each token's output vector is the blend. For token 0: `out_0 = 0.40·V_0 + 0.19·V_1 + 0.40·V_2` — i.e. 40% itself, 40% token 2, 19% token 1. That blended vector is token 0's new, context-aware representation.

---

## Two "why"s worth keeping

### softmax, not sigmoid

These are easy to confuse. The distinction:

- **sigmoid** takes **one** number and squashes it into [0,1], on its own. A group of sigmoid outputs do **not** sum to 1. It answers "yes/no on one thing."
- **softmax** takes a **whole vector** and turns it into values that sum to **exactly 1**, because it divides each `exp(score)` by the **total of all** of them. It answers "pick ONE of several."

Attention needs each row to sum to 1 (a token distributes 100% of its attention), so it uses **softmax**. The "÷ total" is the entire difference. Rule of thumb: *sum-to-1 or pick-one → softmax; standalone yes/no → sigmoid.*

### Attention weights are relative, not absolute

Softmax is a competition. Because every weight is divided by the shared total, **changing one token's relevance shifts every other weight — even weights whose own score never changed.**

Concretely: if one token becomes less relevant, its `exp(score)` drops, so the softmax denominator shrinks, so every *other* token's share rises. A token's attention weight can go up purely because a competitor got weaker, not because anything about that token changed. (The bigram's next-char probabilities behave the same way — raise one, the rest fall.)

---

## The causal mask — what makes it a GPT

A language model predicts the **next** token, so when processing token `i` it must **not see the future** (any token after `i`). Seeing ahead would be cheating — the answer would already be in the input.

The fix: before the softmax, set the score of every future position (`j > i`) to a large negative number. Then `exp(-1e9) = 0`, so future tokens get a weight of ~0 and drop out of the blend entirely.

```python
for j in range(T):
    if j > i:
        scores[j] = Value(-1e9)   # "negative infinity" → exp → 0 → zero weight
```

This produces a **lower-triangular** weight matrix — zeros everywhere above the diagonal (the masked future):

```
          tok0  tok1  tok2
  tok0   1.00  0.00  0.00     first token: only itself exists before it
  tok1   0.36  0.64  0.00     sees tokens 0 and 1, not 2
  tok2   0.40  0.19  0.40     last token: its whole past is visible
```

That triangle *is* the "no peeking at the future" rule made visible. Adding it turns plain self-attention into a **decoder** — the exact architecture used by GPT.

---

## The one-paragraph summary

Attention gives each token a query, key, and value. It scores every token pair by `Q·K`, softmaxes the scores into weights that sum to 1, and blends the value vectors by those weights — producing a context-aware vector per token. A causal mask zeros out the future so the model can't cheat at next-token prediction. Those output vectors then flow into the same `softmax → -log(prob)` prediction head as the bigram. A full transformer is this, stacked many layers deep, with a large vocabulary and long context. **Everything here is built from the same `*`, `+`, `exp`, `/`, `softmax` and backprop loop used in every earlier step — attention is a new arrangement of parts already understood, not new math.**

**Next:** wire the attention output into a prediction head + training loop → a tiny working GPT that trains and generates end-to-end.
