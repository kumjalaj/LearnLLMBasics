"""
Step 4 — A character-level LANGUAGE MODEL (a baby GPT).

It reads a list of names, learns which character tends to follow which,
and then GENERATES new name-like strings. Same engine, same backward(),
same gradient descent — we've only changed WHAT it predicts.

This is a "bigram" model: predict the next char from the current char.
GPT does the same job (predict the next token) with a vastly bigger model
and much more context — but the training objective is exactly this.

    ../.venv/bin/python train_lm.py

YOUR JOB: one line — the cross-entropy loss (marked YOUR CODE HERE).

--------------------------------------------------------------------------------
PREDICT BEFORE YOU RUN:
  1. Untrained, the model guesses ~uniformly among the V characters. The starting
     loss is around 2.1. Where does 2.1 come from?  (Hint: it's ln of something.)
  2. The loss will NOT reach 0, it settles around 0.8. Why can't a next-char
     predictor be perfect?  (Hint: after 'a', what letters appear across the words?)
--------------------------------------------------------------------------------
"""

import random
from engine import Value

random.seed(42)

# ------------------------------------------------------------------
# 1. THE DATA  (scaffolding)
# ------------------------------------------------------------------
words = ["emma", "ava", "mia", "ella", "eva", "ana", "mila"]

# vocabulary: every character used, plus '.' as a start/end marker
chars = sorted(set("".join(words)))
vocab = ["."] + chars

# stoi ({'.': 0, 'a': 1, 'e': 2, 'i': 3, 'l': 4, 'm': 5, 'n': 6, 'v': 7} chars): {'.': 0, 'a': 1, 'e': 2, 'i': 3, 'l': 4, 'm': 5, 'n': 6, 'v': 7}
stoi = {c: i for i, c in enumerate(vocab)}   # char -> index
# itos ({0: '.', 1: 'a', 2: 'e', 3: 'i', 4: 'l', 5: 'm', 6: 'n', 7: 'v'} chars): {0: '.', 1: 'a', 2: 'e', 3: 'i', 4: 'l', 5: 'm', 6: 'n', 7: 'v'}
itos = {i: c for i, c in enumerate(vocab)}   # index -> char
V = len(vocab)

# training examples: (current_char_index, next_char_index) pairs
#   "emma" becomes:  .->e, e->m, m->m, m->a, a->.
examples = []
for w in words:
    chs = ["."] + list(w) + ["."]
    for c1, c2 in zip(chs, chs[1:]):
        examples.append((stoi[c1], stoi[c2]))

print(f"vocab ({V} chars): {vocab}")
print(f"stoi ({stoi} chars): {stoi}")
print(f"itos ({itos} chars): {itos}")
print(f"examples ({examples} chars): {examples}")

print(f"{len(examples)} training pairs\n")

# ------------------------------------------------------------------
# 2. THE MODEL  (scaffolding)
# ------------------------------------------------------------------
# W[i] is a row of V scores: "given current char i, how much do I favor
# each possible next char?"  These scores are the trainable knobs.
W = [[Value(random.uniform(-1, 1)) for _ in range(V)] for _ in range(V)]
params = [w for row in W for w in row]
print(f"params ({params} chars): {params}")


def softmax(logits):
    """Turn V raw scores into V probabilities that sum to 1."""
    exps = [l.exp() for l in logits]          # make everything positive
    total = sum(exps, Value(0.0))             # the normalizer
    return [e / total for e in exps]          # each score's share of the total


# ------------------------------------------------------------------
# 3. TRAIN  (the loop is the same as always)
# ------------------------------------------------------------------
LEARNING_RATE = 20.0
STEPS = 120


# 1. W (8×8 weights, start in [-1,1], become unbounded)
# 2. examples = all (current, next) pairs from the data
# 3. for each example: probs = softmax(W[ix])   → 8 probs summing to 1
# 4. loss += -log(probs[iy])                     → sum over all examples, then average  ∈ [0, ∞)
# 5. zero grads → backward → update              → repeat

for step in range(STEPS):
    loss = Value(0.0)
    for ix, iy in examples:
        probs = softmax(W[ix])                # model's predicted distribution
        # ----------------------- YOUR CODE HERE -----------------------
        # Cross-entropy for this one example.
        # probs[iy] = the probability the model gave the CORRECT next char.
        # The loss is the NEGATIVE LOG of that probability.
        # (High prob on the right answer -> small loss.  Use .log() and a minus.)
        # example_loss = None   # <-- replace with the cross-entropy expression
        #
        #  H(p,q) = cross-entropy = "how surprised is a q-predictor by p-reality," and the argument order is (truth, prediction).
        #
        # H(p, q)  =  -Σ  p(x) · log q(x)          ← the formula (sum over all 8 chars)
        # -log q(x) = the surprise of event x. If the model predicted x with probability q(x),
        #             this is how shocked you are when x actually happens. (Small prob → big surprise.)
        #            if x -> 0 , loss which is -log q(x) -> infinity
        # - p(x) = how often event x actually happens (its true frequency).
        # Plug the one-hot p in and the sum collapses to a single term (the 7 zeros vanish):
        #
        # average surprise = 1 · (-log q(iy)) + 0·(...) + 0·(...) = -log q(iy) = -probs[iy].log()
        #
        # H(p, q)  =  -[ 0·log q₀ + ... + 1·log q(iy) + ... + 0·log q₇ ]
        #          =  -log q(iy)
        #          =  -log(probs[iy])
        #          =  -probs[iy].log()             ← next line
        #
        #
        example_loss = -probs[iy].log()
        #raise NotImplementedError("write the cross-entropy loss")
        # --------------------------------------------------------------
        loss = loss + example_loss
    loss = loss / len(examples)               # average over all examples

    for p in params: p.grad = 0.0
    loss.backward()
    for p in params: p.data -= LEARNING_RATE * p.grad

    if step % 20 == 0 or step == STEPS - 1:
        print(f"step {step:3d}  loss {loss.data:.4f}")


# ------------------------------------------------------------------
# 3b. THE TRAINED MODEL *IS* AN EQUATION (scaffolding)
# After training, the 64 numbers in W are the "fitted coefficients." The whole
# model is just: P(next = j | current = ix) = exp(W[ix][j]) / sum_k exp(W[ix][k]).
# Small enough to print in full — the entire bigram model, laid bare.
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("THE TRAINED MODEL AS AN EQUATION")
print("=" * 70)

# (a) the fitted coefficients: the full 8x8 W, the learned scores (logits)
print("\nLearned score grid W  (row = current char, col = next char):")
print("        " + "".join(f"{itos[j]:>7}" for j in range(V)))
for i in range(V):
    print(f"   {itos[i]} :" + "".join(f"{W[i][j].data:>7.2f}" for j in range(V)))

# (b) write out the actual probability equation for ONE current char, numbers plugged in
ix_demo = stoi["a"]                       # "given current char 'a', what comes next?"
probs_demo = softmax(W[ix_demo])
scores_demo = [W[ix_demo][j].data for j in range(V)]

print(f"\nThe equation for current char = '{itos[ix_demo]}'  (softmax of row '{itos[ix_demo]}'):")
print(f"\n  P(next | '{itos[ix_demo]}')[j] = exp(score_j) / ( " +
      " + ".join(f"exp({s:.2f})" for s in scores_demo) + " )")

print("\n  plugging the trained numbers in:")
for j in range(V):
    print(f"    P('{itos[ix_demo]}' -> '{itos[j]}')  =  "
          f"exp({scores_demo[j]:+.2f}) / total  =  {probs_demo[j].data:.3f}")
print(f"    {'(sums to)':>34}  =  {sum(p.data for p in probs_demo):.3f}")
print("\nThat's the whole model: 8 such equations, one per current char. GPT is this,")
print("just with a vastly bigger W and many stacked layers between lookup and softmax.")


# ------------------------------------------------------------------
# 4. GENERATE  (scaffolding — the payoff)
# ------------------------------------------------------------------
def generate():
    """Start at '.', sample the next char from the model, repeat until '.'."""
    ix = stoi["."]
    out = []
    for _ in range(20):                       # safety cap
        probs = softmax(W[ix])
        p = [pr.data for pr in probs]
        ix = random.choices(range(V), weights=p)[0]   # sample by probability
        if itos[ix] == ".":
            break
        out.append(itos[ix])
    return "".join(out)


print("\nGenerated names:")
for _ in range(10):
    print("  ", generate())
