# Bigram Character-Level Language Model — My Notes

*(Step 4 of the from-scratch course. Code: `train_lm.py`, built on `engine.py`.)*

---

## Problem Statement

**Goal:** Given a character, predict the *next* character — and by repeating that,
generate new text one character at a time.

This is a "bigram" model: it looks at exactly **one** previous character to predict
the next. It's the simplest possible language model, and it's the same job GPT does
(predict the next token), just with one character of context instead of thousands.

**Training data:** 7 names — `emma, ava, mia, ella, eva, ana, mila`.
Each word is wrapped with a boundary marker `.` (start/end), so `emma` → `.emma.`.

**What "learning" means here:** find the weights `W` such that, for each character,
the model's predicted probability distribution over the *next* character matches the
true statistics of the data as closely as possible.

---

## The Pipeline (my recap, corrected)

```
1. examples = list of all (current_char, next_char) PAIRS from the data
              e.g. "emma" -> (.,e) (e,m) (m,m) (m,a) (a,.)
              [a plain list of pairs — NOT the computation graph]

2. W = an 8x8 grid of WEIGHTS (scores), init random in [-1,1]
       - row i = "given current char i, my score for each possible next char"
       - these are SCORES, not probabilities
       - after training they become unbounded (can be 3, -5, ...)
       - params = flat view of the SAME W objects (references, not copies)

3. for each training example (ix, iy):        # iy = the GROUND TRUTH next char
       # ---- FORWARD ----
4.     probs = softmax(W[ix])                  # row ix -> 8 PROBABILITIES
              - each in [0,1], and all 8 SUM TO 1 (a real distribution)
              - softmax is what TURNS scores into probabilities

5.     loss_i = -log(probs[iy])                # cross-entropy for this example
              - we KNOW the true next char, so the true distribution p is
                one-hot (1 at iy, 0 elsewhere)
              - the full formula -Σ p(x)·log q(x) collapses to a single term
                because 7 of the 8 terms are 0 · log(...) = 0
              - only -log(probs[iy]) survives

6. loss = average of all loss_i               # sum over all 31 examples, / 31
   loss.backward()                            # engine fills every .grad
   for p in params: p.data -= lr * p.grad     # gradient descent update

7. repeat for STEPS iterations
       - each step refines the SAME W (built on previous, never reset)
       - W persists because it lives OUTSIDE the loop and is mutated in place
```

---

## Key Concepts (the "why"s)

**Softmax** — turns raw scores (any real numbers) into a probability distribution:
`exp` each score (makes them positive), divide by the total. Result: all positive,
sums to 1.

**Cross-entropy `H(p,q) = -Σ p(x)·log q(x)`** — the AVERAGE SURPRISE.
- `-log q(x)` = surprise of event x (small predicted prob → big surprise)
- `p(x)` = how often x truly happens
- "multiply then sum" = weighted average (expected value), just like average score
- weight by the TRUE p (reality decides frequencies), take log of the MODEL's q
  → that "crossing" of truth and prediction is why it's called *cross*-entropy
- For one known example, p is one-hot → collapses to `-log(probs[iy])`

**Why log (not just multiply probabilities)?**
- probabilities of a sequence MULTIPLY; multiplying many <1 numbers underflows to 0.0
  on a computer (demoed: 0.1**400 = 0.0). Everything breaks.
- log turns the product into a SUM (log(xy) = log x + log y): safe, additive.
- also: log punishes confident-wrong infinitely (-log(→0) = ∞), and summing logs =
  maximizing the probability of the whole dataset (= maximum likelihood).

**Why the minus sign?** A probability is in [0,1], so log(prob) is always ≤ 0.
The minus flips it into a positive "surprise". Loss range: [0, ∞), never negative.

**Reading the loss:** `e^(-loss)` = avg probability on the correct char.
Perplexity = `e^loss` = "how many chars is the model effectively choosing between".

**One-hot encoding** — represent a character as a vector of all 0s with a single 1
at its index. Keeps categories unordered/equal. Multiplying a one-hot by W selects
exactly one row → which is why `W[ix]` (a lookup) IS the matrix multiply, collapsed.

**Weight init (small, symmetric, random):**
- small → model starts humble (softmax ≈ uniform), loss starts ≈ ln(V)
- symmetric around 0 → no directional bias
- random → symmetry breaking (crucial for deeper nets so neurons specialize)
- `[-1,1]` is a heuristic; real nets use Xavier/He (scaled by layer size)

---

## Key Numbers I Discovered

| number | meaning |
|--------|---------|
| start loss ≈ 2.1 | = `ln(8)` = ln(vocab size). Untrained model guesses ~uniformly (1/8 each). Sanity check that init is sane. |
| floor ≈ 0.7889 | the data's **conditional entropy** — irreducible uncertainty (same char is followed by different chars). NOT universal; specific to these 7 words. A perfect bigram model can't beat this. |
| loss range | [0, ∞), never negative |

**Why the loss stops at 0.79:** cross-entropy ≥ entropy always; training shrinks the
gap (model error) to ~0, leaving only the data's own entropy (0.7889). Not stuck —
it reached the theoretical best a *bigram* model can do. More context (→ attention)
would lower that floor.

---

## The Big Takeaway

Same machinery as everything else built this course: **forward → loss → backward →
update → repeat.** GPT differs only by SCALE:
- tokens instead of characters
- thousands of characters of context instead of 1  ← this is what ATTENTION provides
- billions of parameters instead of 64

**Next topic:** attention — how a model uses the *whole* context instead of just the
last character.
