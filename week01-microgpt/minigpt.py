"""
minigpt.py takes one name at a time, treats each character as a D-dim token, and runs attention across that name's characters
(within the word — because the word is the sequence).
At every position it outputs a probability distribution over the next character;
training pushes those probabilities toward the true next char (cross-entropy);
generation then samples characters one by one to produce new names.
Word-vs-sentence is just the scale of "sequence" — the mechanism is the same one real LLMs use.


Step 6 — a tiny GPT: masked self-attention + a prediction head, trained end to end.

This fuses everything you've built:
  - the autograd engine            (engine.py)
  - softmax + cross-entropy loss   (train_lm.py)
  - masked self-attention          (attention.py)
and adds the one missing piece: a PREDICTION HEAD that turns each token's
context-aware vector into scores over the next character. Then the SAME training
loop you've run five times (forward -> loss -> backward -> update) trains it.

    ../.venv/bin/python minigpt.py

Difference from the bigram: the bigram predicted the next char from ONE char
(W[ix]). This predicts from ALL previous chars, via attention. That's the whole
jump from a lookup table to a transformer.

--------------------------------------------------------------------------------
YOUR JOB: the 2 lines marked YOUR CODE HERE.
  (1) the prediction head  (2) the cross-entropy loss  — you've written both shapes before.
--------------------------------------------------------------------------------
"""

import random
import math
from engine import Value

random.seed(42)

MAX_T = 16            # max sequence length we support (longest name + 2 markers)

# ------------------------------------------------------------------
# 1. DATA  (scaffolding) — same names as the bigram
# ------------------------------------------------------------------
words = [
    "aarav", "aditya", "akash", "amit", "anand", "anil", "ankit", "arjun", "arun", "ashok",
    "krishna", "kunal", "lakshya"

]
chars = sorted(set("".join(words)))
vocab = ["."] + chars
stoi = {c: i for i, c in enumerate(vocab)}
itos = {i: c for i, c in enumerate(vocab)}
V = len(vocab)        # vocab size (8)
D = 8                 # embedding / head dimension

""

# Your vocab mapping is stoi = {'.': 0, 'a': 1, 'e': 2, 'i': 3, 'l': 4, 'm': 5, 'n': 6, 'v': 7}, so:

# "emma"  →  .  e  m  m  a  .
#            ↓  ↓  ↓  ↓  ↓  ↓
#           [0, 2, 5, 5, 1, 0]

# So encode("emma") returns [0, 2, 5, 5, 1, 0] — a list of 6 integers.
""
def encode(word):
    """'.emma.' -> list of char indices."""
    return [stoi["."]] + [stoi[c] for c in word] + [stoi["."]]

# ------------------------------------------------------------------
# 2. PARAMETERS  (scaffolding) — all the trainable knobs
# ------------------------------------------------------------------
def matrix(rows, cols):
    return [[Value(random.uniform(-1, 1) * 0.3) for _ in range(cols)] for _ in range(rows)]

C  = matrix(V, D)     # embedding table: C[i] = the D-dim vector for char i
# (output_size) × (input_size). # This is important (output is considered as row as thats what we want to obtain in output)
#
# Wq:  embedding (D) ──→ query   (D)     "what am I looking for?"
# Wk:  embedding (D) ──→ key     (D)     "what do I contain?"
# Wv:  embedding (D) ──→ value   (D)     "what do I pass on?"
# Wo:  context   (D) ──→ scores  (V)     "how much do I favor each next char?"
#

Wq = matrix(D, D)     # query projection
Wk = matrix(D, D)     # key   projection
Wv = matrix(D, D)     # value projectiongot

Wo = matrix(V, D)     # PREDICTION HEAD: context vector (D) -> scores over V chars

# POSITIONAL EMBEDDING TABLE: P[t] = a learned D-dim vector for POSITION t.
# (Attention is order-blind; this injects "where in the sequence am I".)
P  = matrix(MAX_T, D)  # one D-dim vector per position (0..MAX_T-1)

params = [p for M in (C, Wq, Wk, Wv, Wo, P) for row in M for p in row]
print(f"{len(params)} parameters")

# ------------------------------------------------------------------
# 3. HELPERS  (scaffolding — all seen before)
# ------------------------------------------------------------------
def dot(a, b):
    return sum((ai * bi for ai, bi in zip(a, b)), Value(0.0))

def matvec(M, v):
    return [dot(row, v) for row in M]

def softmax(logits):
    exps = [l.exp() for l in logits]
    total = sum(exps, Value(0.0))
    return [e / total for e in exps]

# ------------------------------------------------------------------
# 4. FORWARD  (scaffolding + YOUR CODE HERE)
# Process a whole sequence; at each position, predict the NEXT char using
# masked self-attention over the current char and all earlier ones.
# ------------------------------------------------------------------
def forward(idxs):
    T = len(idxs)
    # ===== YOUR CODE HERE (A): POSITIONAL ENCODING =====
    # Each token's input vector = its TOKEN embedding (C[idx]) PLUS its POSITION
    # embedding (P[t]), added element-wise (both are D-dim vectors).
    # Build x = a list of T vectors, where x[t][d] = C[idxs[t]][d] + P[t][d].
    # (enumerate(idxs) gives you (t, idx) pairs.)


    x = matrix(T, D)
    # without positional encoding
    #  x = [C[i] for i in idxs]          # <-- CURRENTLY token-only; add the position part

    # with positional encoding
    for t in range(T):
        for d in range(D) :
            x[t][d] = C[idxs[t]][d] + P[t][d]
    # ===================================================

    # for each char (aka token as char is token for simplifcation here), we create Q,K,V
    Q = [matvec(Wq, xt) for xt in x] # shape T × D  (T × 8)
    K = [matvec(Wk, xt) for xt in x]
    Vv = [matvec(Wv, xt) for xt in x]

    logits_all = []
    for i in range(T):
        # ===== RECONSTRUCT (1/4): the attention SCORES, with the CAUSAL MASK =====
        # Token i's query matched against each key j. CAUSAL: only j <= i (no future).
        # (Which range over j gives "0..i inclusive"?)
        # ===== YOUR CODE HERE (B): SCALED attention (/ √d_k) =====
        # The canonical formula is softmax( (Q·Kᵀ) / √d_k ) · V, where d_k = head_dim = D.
        # Divide each raw score by sqrt(D)  (= multiply by 1/sqrt(D))  BEFORE softmax.
        # Define `scale = 1.0 / math.sqrt(D)` and multiply each score by it.
        scores = [Value(0.0)]*(i+1)
        for j in range (i+1):
            scores[j] = dot(Q[i], K[j]) / math.sqrt(D)        # <-- multiply this by the scale factor
        # =========================================================

        weights = softmax(scores)

        # ===== RECONSTRUCT (2/4): the BLEND (context vector out_i) =====
        # out_i has D numbers. Dimension d = weighted sum over the allowed tokens j
        # of weights[j] * Vv[j][d].  (weight indexed by TOKEN, sum over tokens.)
        out_i = [Value(0.0)]*D
        for d in range(D):
            for j in range(i+1):
                out_i[d] += weights[j] * Vv[j][d]

        # ===== RECONSTRUCT (3/4): the PREDICTION HEAD =====
        # Turn out_i (D numbers) into V next-char scores using Wo (shape V x D).
        # One matvec, or a loop of dot(Wo[j], out_i). (C embeds IN; Wo projects OUT.)

        logits = [Value(0.0)]*V

        #calculate scores through prediction head for each chars
        for w_out in range(V) :
            logits[w_out] = dot(Wo[w_out],out_i)
        logits_all.append(logits)

    return logits_all

# ------------------------------------------------------------------
# 5. TRAIN  (scaffolding + YOUR CODE HERE) — the loop you know
# ------------------------------------------------------------------
STEPS = 300
LEARNING_RATE = 0.8

for step in range(STEPS):
    loss = Value(0.0)
    count = 0
    for word in words:
        #encode("emma") returns [0, 2, 5, 5, 1, 0] — a list of 6 integers.
        idxs = encode(word)

        # for each char at index i of word , get probability of next character.
        #  for "emma" , logits_all contain probability for next character of lets say e over all possible V chars.
        #  Repeat same for remaining chars = m,m and a
        logits_all = forward(idxs)
        for t in range(len(idxs) - 1):           # predict idxs[t+1] from position t
            probs = softmax(logits_all[t])
            target = idxs[t + 1]
            # ===== RECONSTRUCT (4/4): the CROSS-ENTROPY loss =====
            # Negative log of the prob the model gave the TRUE next char (probs[target]).
            example_loss = -probs[target].log()
            loss = loss + example_loss
            count += 1
    loss = loss / count

    for p in params: p.grad = 0.0
    loss.backward()
    for p in params: p.data -= LEARNING_RATE * p.grad

    if step % 10 == 0 or step == STEPS - 1:
        print(f"step {step:3d}  loss {loss.data:.4f}")

# ------------------------------------------------------------------
# 6. GENERATE  (scaffolding — the payoff)
# ------------------------------------------------------------------
def generate():
    idxs = [stoi["."]]
    for _ in range(20):
        logits_all = forward(idxs)
        probs = [p.data for p in softmax(logits_all[-1])]   # predict from the LAST position
        nxt = random.choices(range(V), weights=probs)[0]
        if itos[nxt] == ".":
            break
        idxs.append(nxt)
    return "".join(itos[i] for i in idxs[1:])

print("\nGenerated names:")
for _ in range(10):
    print("  ", generate())
