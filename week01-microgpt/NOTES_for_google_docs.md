# Bigram Character-Level Language Model — Notes

*Step 4 of my from-scratch LLM course. Code: train_lm.py, built on my own autograd engine (engine.py).*

## Problem Statement

**Goal:** Given a character, predict the next character — and by repeating that, generate new text one character at a time.

This is a "bigram" model: it looks at exactly one previous character to predict the next. It's the simplest possible language model, and it's the same job GPT does (predict the next token), just with one character of context instead of thousands.

**Training data:** 7 names — emma, ava, mia, ella, eva, ana, mila. Each word is wrapped with a boundary marker "." (start/end), so "emma" becomes ".emma.".

**What "learning" means here:** find the weights W such that, for each character, the model's predicted probability distribution over the next character matches the true statistics of the data as closely as possible.

## The Pipeline (my recap)

**1. Build the examples.** A list of all (current_char, next_char) pairs from the data. For instance, "emma" produces the pairs (., e), (e, m), (m, m), (m, a), (a, .). This is a plain list of pairs — not to be confused with the computation graph.

**2. Initialize the weights W.** An 8×8 grid of weights (scores), initialized randomly in the range [-1, 1]. Row i means "given current character i, my score for each possible next character." Important: these are scores, not probabilities. After training they become unbounded (they can be 3, -5, etc.). The list "params" is just a flat view of the same W objects (references, not copies).

**3. Loop over each training example (ix, iy),** where iy is the ground-truth next character.

**4. Forward — compute softmax(W[ix]).** Take row ix of W and run softmax, giving 8 probabilities: each in [0, 1], and all 8 summing to 1 (a real probability distribution). Softmax is the step that turns scores into probabilities.

**5. Compute the loss (cross-entropy) = -log(probs[iy]).** Because we know the true next character, the true distribution p is one-hot (1 at iy, 0 everywhere else). The full formula, -Σ p(x)·log q(x), collapses to a single term because 7 of the 8 terms are 0 · log(...) = 0. Only -log(probs[iy]) survives.

**6. Average and update.** Sum the per-example losses over all 31 examples and divide by 31. Call loss.backward() so the engine fills in every gradient. Then do the gradient-descent update on every weight: p.data -= learning_rate × p.grad.

**7. Repeat for many steps.** Each step refines the same W (it builds on the previous step, never resets). W persists because it lives outside the loop and is mutated in place.

## Key Concepts (the "why"s)

**Softmax** turns raw scores (any real numbers) into a probability distribution: exponentiate each score (makes them positive), then divide by the total. Result: all positive, sums to 1.

**Cross-entropy, H(p, q) = -Σ p(x)·log q(x), is the average surprise.**
- -log q(x) is the surprise of event x (small predicted probability → big surprise).
- p(x) is how often x truly happens.
- "Multiply then sum" is just a weighted average (expected value), exactly like computing an average score.
- We weight by the true p (reality decides frequencies) but take the log of the model's q. That crossing of truth and prediction is why it's called cross-entropy.
- For one known example, p is one-hot, so it collapses to -log(probs[iy]).

**Why log instead of multiplying probabilities directly?** The probability of a sequence is the product of per-step probabilities, and multiplying many numbers below 1 underflows to exactly 0.0 on a computer (I demoed this: 0.1 to the power 400 = 0.0). Log turns the product into a sum (log(xy) = log x + log y), which is numerically safe and additive. It also punishes confident-wrong predictions infinitely (-log of a value approaching 0 goes to infinity), and summing logs is equivalent to maximizing the probability of the whole dataset (maximum likelihood).

**Why the minus sign?** A probability is in [0, 1], so log(prob) is always ≤ 0. The minus flips it into a positive "surprise." Loss range is [0, ∞), never negative.

**Reading the loss:** e^(-loss) is the average probability the model puts on the correct character. Perplexity, e^(loss), is "how many characters the model is effectively choosing between."

**One-hot encoding** represents a character as a vector of all 0s with a single 1 at its index. This keeps categories unordered and equal (no false "b is between a and c"). Multiplying a one-hot vector by W selects exactly one row — which is why W[ix] (a lookup) is the matrix multiply, collapsed.

**Weight initialization (small, symmetric, random):**
- Small, so the model starts humble (softmax ≈ uniform) and the starting loss ≈ ln(V).
- Symmetric around 0, so there's no directional bias.
- Random, for symmetry breaking (crucial in deeper networks so neurons specialize).
- [-1, 1] is a heuristic; real networks use Xavier/He initialization, scaled by layer size.

## Key Numbers I Discovered

| Number | Meaning |
|--------|---------|
| Start loss ≈ 2.1 | Equals ln(8) = ln(vocab size). An untrained model guesses roughly uniformly (1/8 each). A sanity check that initialization is sane. |
| Floor ≈ 0.7889 | The data's conditional entropy — irreducible uncertainty (the same character is followed by different characters). Not universal; specific to these 7 words. A perfect bigram model cannot beat this. |
| Loss range | [0, ∞), never negative. |

**Why the loss stops at ~0.79:** cross-entropy is always ≥ entropy. Training shrinks the gap (the model-error part) toward 0, leaving only the data's own entropy (0.7889). The model isn't stuck — it reached the theoretical best a bigram model can do. More context (which attention provides) would lower that floor.

## The Big Takeaway

The same machinery drives everything in this course: forward → loss → backward → update → repeat. GPT differs only by scale:
- Tokens instead of characters.
- Thousands of characters of context instead of 1 — this is what attention provides.
- Billions of parameters instead of 64.

**Next topic:** attention — how a model uses the whole context instead of just the last character.
