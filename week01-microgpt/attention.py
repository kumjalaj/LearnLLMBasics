"""
Step 5 — ATTENTION, from scratch, on your own engine.

This is THE mechanism behind transformers (and GPT). Everything you built so far
led here. And you already own every part:
  - dot products      -> your `*` and `+`
  - softmax           -> you wrote it in train_lm.py
  - weighted sums     -> same Sigma pattern as your cross-entropy
  - backprop          -> your engine does it for free

    ../.venv/bin/python attention.py

--------------------------------------------------------------------------------
THE IDEA (one paragraph):
  Your bigram model gave each token ONE fixed row of scores (W[ix]) — it could only
  ever see the current character. Attention lets each token LOOK AT every other token
  and pull in information from the ones it finds relevant. Each token asks a question
  (its Query), every token advertises what it offers (its Key), and the match between
  a Query and a Key decides HOW MUCH of that token's content (its Value) to blend in.
  "Match" = dot product. "How much" = softmax over those matches. "Blend" = weighted sum.
--------------------------------------------------------------------------------

  Q (query) : "what am I looking for?"      = Wq @ x
  K (key)   : "what do I contain?"          = Wk @ x
  V (value) : "what do I pass on if chosen?"= Wv @ x

  attention(token i):
      score_j  = Q_i . K_j          for every token j      <-- how relevant is j to i
      w        = softmax(scores)                            <-- turn matches into weights (sum=1)
      out_i    = sum_j  w_j * V_j                           <-- blend the values by those weights

--------------------------------------------------------------------------------
PREDICT BEFORE YOU RUN:
  1. Token 0 and token 2 below have IDENTICAL embeddings. What should their rows in the
     attention-weight matrix look like relative to each other?
        [JK : ] identical embedding should produce cosine similarty as 1 but it also depends on  Value if Q is asking for that K
  2. Each ROW of the weight matrix must sum to ~1.0. Why? (What op guarantees it?)
        [JK : ] : it should be through sigmoid
  3. If two tokens have very DIFFERENT embeddings, will their Q.K score be high or low?
     What does that do to how much they attend to each other?
        [JK] - it should be low. it means they attend less. since their dot product is low so value contribution would be low.
--------------------------------------------------------------------------------

YOUR JOB: the two lines marked YOUR CODE HERE. That's the whole mechanism.
"""

import random
from engine import Value

random.seed(1)

# ------------------------------------------------------------------
# 1. THE INPUT  (scaffolding)
# A tiny "sentence": 3 tokens, each already turned into a 3-dim embedding vector.
# (In a real model these come from an embedding table like your W. Hand-set here so
#  the attention pattern is easy to read.)  NOTE tokens 0 and 2 are the SAME.
# ------------------------------------------------------------------
def vec(nums):
    return [Value(n) for n in nums]

x = [
    vec([1.0, 0.0, 0.0]),   # token 0
    vec([0.0, 1.0, 0.0]),   # token 1
    vec([1.0, 0.0, 0.0]),   # token 2  (identical to token 0)
]
T = len(x)          # sequence length (3)
D = 3               # embedding dim
HEAD = 3            # dimension of Q/K/V for this head

# ------------------------------------------------------------------
# 2. THE LEARNABLE WEIGHTS  (scaffolding)
# Three matrices that project each embedding into a Query, Key, and Value.
# These are the knobs attention would train (just like W in the bigram model).
# ------------------------------------------------------------------
def matrix(rows, cols):
    return [[Value(random.uniform(-1, 1)) for _ in range(cols)] for _ in range(rows)]

Wq = matrix(HEAD, D)
Wk = matrix(HEAD, D)
Wv = matrix(HEAD, D)

# ------------------------------------------------------------------
# 3. HELPERS  (scaffolding — mechanical, no concept here)
# ------------------------------------------------------------------
def matvec(M, v):
    """Matrix @ vector -> vector. Each output entry is a dot of one row with v."""
    return [dot(row, v) for row in M]

def dot(a, b):
    """Dot product of two Value vectors -> a single Value."""
    return sum((ai * bi for ai, bi in zip(a, b)), Value(0.0))

def softmax(logits):
    """Your softmax from train_lm.py: turn scores into probabilities that sum to 1."""
    exps = [l.exp() for l in logits]
    total = sum(exps, Value(0.0))
    return [e / total for e in exps]

# ------------------------------------------------------------------
# 4. PROJECT every token into Q, K, V  (scaffolding)
# ------------------------------------------------------------------
Q = [matvec(Wq, xi) for xi in x]     # Q[i] = query vector of token i
K = [matvec(Wk, xi) for xi in x]     # K[j] = key   vector of token j
V = [matvec(Wv, xi) for xi in x]     # V[j] = value vector of token j

# ------------------------------------------------------------------
# 5. SELF-ATTENTION  (YOUR CODE HERE)
# For each token i, look at every token j, and blend their Values.
# ------------------------------------------------------------------


outputs = []
weight_matrix = []      # just for printing, so you can SEE who attends to whom


for i in range(T):

    # ---------------- YOUR CODE HERE (1/2): the scores ----------------
    # How relevant is each token j to token i?  It's the match between token i's
    # QUERY and token j's KEY -> a dot product. Build a list of T scores, one per j.
    # Use the dot() helper and Q[i], K[j].
    #
    # scores = [ ... one Value per j ... ]
    #
    # RECONSTRUCT (no scrolling up): token i's query matched against EVERY token j's key.
    # One dot() per j. Does j include i?  (yes — a token attends to itself.)
    scores = [Value(0.0)]*T
    for j in  range(T):
        scores[j] = dot(Q[i], K[j])

    # -----------------------------------------------------------------

    # ---------------- YOUR CODE HERE (3/3): the CAUSAL MASK ----------------
    # A language model predicts the NEXT token, so token i must NOT see the FUTURE.
    # Token i may attend only to itself and EARLIER tokens: positions j <= i.
    # For any FUTURE position (j > i), kill its score so softmax gives it weight ~0.
    #
    # Trick: set a future score to a huge NEGATIVE number. Then exp(score) -> 0,
    # so that position's softmax weight becomes ~0 (it drops out of the blend).
    #   use Value(-1e9) as "negative infinity".
    #
    # Write the loop: for each j, if j is in the future (j > i), overwrite scores[j].
    #
    # for j in range(T):
    #     if j > i:
    #         scores[j] = ...        # <-- your line
    # -----------------------------------------------------------------------

    for j in range(T):
        if j>i:
            scores[j] = Value(-1e9)
    weights = softmax(scores)        # matches -> weights that sum to 1

    # ---------------- YOUR CODE HERE (2/2): blend the values ----------
    # out_i is a HEAD-dim vector. For each output dimension d, it's the weighted sum
    # of every token's value in that dimension: sum over j of  weights[j] * V[j][d].
    # (This is the exact same "multiply-then-sum" you used for cross-entropy H(p,q).)
    #
    # out_i = [ ...one Value per dimension d... ]
    #
    # RECONSTRUCT: which index goes on `weights` — j or d?  (the weight is per-TOKEN.)
    # And you must SUM over j, not overwrite.
    out_i = [Value(0.0)]*D    # <-- rewrite from scratch

    for j in range(D) :
        temp = Value(0.0)
        for k in range(T):
            temp += (weights[k]*V[k][j])
        out_i[j] = temp


    # -----------------------------------------------------------------
    outputs.append(out_i)
    weight_matrix.append([w.data for w in weights])

# ------------------------------------------------------------------
# 6. LOOK AT WHAT HAPPENED  (scaffolding — the payoff)
# ------------------------------------------------------------------
print("Attention weight matrix  (row i = how much token i attends to each token j):")
print("        " + "".join(f"  tok{j}" for j in range(T)))
for i, row in enumerate(weight_matrix):
    print(f"  tok{i} " + "".join(f"  {w:.2f}" for w in row) + f"   (sums to {sum(row):.2f})")

print("\nOutput vectors (each token's NEW, context-aware representation):")
for i, o in enumerate(outputs):
    print(f"  tok{i}: [" + ", ".join(f"{v.data:+.3f}" for v in o) + "]")

# Sanity check that backprop still flows through the whole thing:
loss = sum((o_d for o in outputs for o_d in o), Value(0.0))
loss.backward()
print(f"\nbackward() ran. Example grad on Wq[0][0]: {Wq[0][0].grad:.4f}")
print("(non-zero grad => the engine backprops through attention for free.)")
