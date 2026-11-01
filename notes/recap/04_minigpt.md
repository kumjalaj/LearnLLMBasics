# Mini-GPT — Recap

*Step 6 of my from-scratch LLM course. Code: `minigpt.py`, built on my own autograd engine (`engine.py`). This is a complete, tiny transformer language model — it trains and generates text.*

---

## What this is

A **tiny GPT**: a character-level language model that fuses everything from the earlier steps into one working model —

- the autograd engine (`engine.py`),
- softmax + cross-entropy loss (from the bigram),
- masked self-attention (from `attention.py`),
- and the one new piece, a **prediction head** that turns each token's context-aware vector into scores over the next character.

It's trained with the same loop used everywhere in this course (forward → loss → backward → update), then generates new names character by character.

The leap from the bigram: the **bigram predicted the next character from one character** (a single `W[ix]` lookup). **Mini-GPT predicts from all previous characters**, via attention. That is the whole jump from a lookup table to a transformer.

---

## The pipeline (input → output)

**Goal:** given the characters so far, predict the next character.

```
char indices → embeddings (C) → Q,K,V (Wq,Wk,Wv) → masked attention → context vector → head (Wo) → softmax → next-char probs
```

Step by step, for one name:

1. **Embed.** Each character index `i` looks up row `C[i]` — a learned D-dimensional vector. (Richer, trainable replacement for the bigram's one-hot.)
2. **Project.** Each embedding is turned into a query, key, and value: `Q = Wq·x`, `K = Wk·x`, `V = Wv·x`. One shared machine per role, applied to every token.
3. **Attention (per position i).** Score the current token's query against every allowed key (`Q_i · K_j`), softmax the scores into weights that sum to 1, then blend the values: `out_i = Σ weights[j]·V[j]`. The result is a **context-aware vector** for token i.
4. **Causal mask.** The attention sum only runs over tokens `j ≤ i` — a token may see itself and the past, never the future. (Predicting the next token while seeing it would be cheating.)
5. **Prediction head.** `logits = Wo · out_i` turns the D-dim context vector into **V scores**, one per possible next character.
6. **Softmax → loss.** Softmax the logits into probabilities; the loss is `-log(prob of the true next char)` (cross-entropy).
7. **Train.** Sum the loss over every position of every name, then backward + update all parameters. Repeat.
8. **Generate.** Freeze the params; start from the boundary marker, predict the next char at the last position, sample one, append it, repeat until the end marker.

---

## The model as one equation

The whole model, written out. Let `e_t = C[idx_t]` be each character's embedding. To predict the character after position `i`:

```
P(next = y | chars 0..i) = softmax_y( Wo · Σ_{j=0..i} α(i,j) · (Wv e_j) )

where   α(i,j) = exp( (Wq e_i)·(Wk e_j) ) / Σ_{m=0..i} exp( (Wq e_i)·(Wk e_m) )
```

- The inner fraction `α(i,j)` is the **attention weight** — how much token i attends to token j (softmax of the Q·K scores).
- The sum `Σ_{j=0..i}` is the **blend**, and its upper limit `i` (not T) **is the causal mask**.
- `Wo · (…)` is the **prediction head**; the outer `softmax` makes probabilities.

This is a real (small) language model equation. A full GPT is the *same shape*, stacked many layers deep, with multiple attention heads, an extra feed-forward layer, and positional encoding — but the core (embed → attention-weighted sum → project → softmax) is exactly this.

---

## The three sizes: T, V, D (the thing that's easy to confuse)

Three different counts appear, and mixing them up is the most common bug. They are unrelated:

| symbol | what it counts | loop that uses it |
|---|---|---|
| **T** | tokens in this sequence (one name) | — (sequence length) |
| **i+1** | tokens to attend to at position i (causal: 0..i) | attention scores + blend |
| **V** | vocabulary size — how many possible characters | the prediction head |
| **D** | embedding dimension — numbers per token vector | inside each dot / the blend's dimensions |

The rule that keeps them straight:

> **Attend over tokens** (`i+1`). **Score the next char over vocab** (`V`). **A vector has D dimensions** (`D`).

So the attention loops run over `i+1` (tokens), the prediction-head loop runs over `V` (possible next chars), and a single `dot` sums over `D` (dimensions). Three loops, three different counts.

---

## The machines: C, Wq, Wk, Wv, Wo

Every weight matrix is the **same kind of thing** — a learned linear projection ("machine") that transforms one vector into another:

| machine | maps | shape | role |
|---|---|---|---|
| `C`  | char index → embedding | V × D | embedding table (input side) |
| `Wq` | embedding → query | D × D | "what am I looking for?" |
| `Wk` | embedding → key   | D × D | "what do I contain?" |
| `Wv` | embedding → value | D × D | "what do I pass on?" |
| `Wo` | context → next-char scores | V × D | prediction head (output side) |

Two facts about all of them:

- **Shape = (output size) × (input size).** Rows = how many numbers come out, columns = how many go in (because matrix×vector dots each *row* with the input, so columns must match the input length and there's one output per row). That's why `Wq` is D×D (D in, D out) but `Wo` is V×D (D context in, V scores out).
- **Nobody hand-sets the values.** Each matrix is born as *random numbers* and **training discovers the right values** via gradient descent — exactly like the bigram's score grid. The shape is a design choice; the numbers are learned. The behavior of a head (e.g. "adjectives attend to nouns") lives in the learned *values* of `Wq`/`Wk` together, not in any single vector.

---

## Training vs generation (mirror images)

These are two separate phases with the roles reversed:

| | what's FIXED | what CHANGES | uses which positions |
|---|---|---|---|
| **Training** | the true next chars (targets, ground truth) | the **parameters** (learning) | **all** positions — every one has a known next char, so every one gives a loss term (more signal) |
| **Generation** | the **parameters** (frozen) | the sequence (chars appended) | **only the last** — it's the only position whose next char is unknown |

In training you hold the characters still and move the parameters to fit them; the loss is recomputed each step *because the parameters changed*, not because the targets changed. In generation you hold the parameters still and let the model grow the sequence.

**"Last position" ≠ "last character."** The prediction at the last position already uses *all* previous characters (attention summed over all of them). We read only the last position because it's the only place the next char is still unknown — the earlier positions would just re-predict characters we already have.

**Generation is autoregressive:** predict → *sample* (not argmax — sampling by probability is what gives variety) → append → predict again. This is exactly how real LLMs (including ChatGPT) generate — the same loop, just a vastly bigger model and more context.

---

## Reading the loss

Cross-entropy loss lives in **[0, ∞)**, never negative:

- `0` = perfect (probability 1 on the true char).
- `→ ∞` = confidently wrong (probability → 0 on the true char).
- Start loss ≈ `ln(V)` — an untrained model guesses roughly uniformly among V characters.

**The achievable minimum is not 0.** It's the data's *conditional entropy* — the irreducible uncertainty (after a given character, several different ones genuinely follow). The loss plateaus at that floor, not at 0; the gap is not model error, it's ambiguity baked into the data. Training can't push below it; only a better model + more/richer data can lower the floor itself.

---

## What this is NOT yet (and why it's slow)

This is a **single-head, single-layer** transformer with no positional encoding. A real GPT adds:

- **Multi-head attention** — run the attention block several times in parallel with separate weights, each learning a different relationship, then concatenate.
- **Depth** — stack many such blocks (the output of one feeds the next).
- **Positional encoding** — attention alone is order-blind; this injects *where* each token is.
- **A feed-forward (MLP) layer** inside each block.

Also: the scalar engine creates one `Value` object per arithmetic operation and walks the whole graph on every backward pass. That is fine for understanding but hopelessly slow at scale — training on even ~100 names becomes painful. **This is exactly why real models use tensors on a GPU**: the same math, but thousands of numbers processed per operation, ~1000× faster. Feeling this wall is the motivation for the next phase.

---

## The one-paragraph summary

Mini-GPT embeds each character into a learned vector, uses masked self-attention so each position builds a context-aware vector from all previous characters, projects that through a prediction head into scores over the next character, and softmaxes to probabilities. It's trained by cross-entropy over every position of every name (targets fixed, parameters learned), and generates by sampling the next character at the last position and feeding it back (parameters fixed, sequence grown). It is a complete transformer language model — the same equation as GPT, just one head, one layer, and 560 parameters instead of billions.
