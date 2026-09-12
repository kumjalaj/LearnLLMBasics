"""
Step 2 — Wire your engine into a neuron and TRAIN it.

You built the engine (engine.py). It can differentiate any graph of Values.
A neuron is just a small graph of Values. So your engine can train a neuron.

That's the whole idea. Run this and watch the loss fall — using YOUR gradients.

    ../.venv/bin/python train_neuron.py

YOUR JOB: one line, marked `YOUR CODE HERE`. That line is gradient descent —
the "make the number go down" rule from Part 3. Everything else is scaffolding.

--------------------------------------------------------------------------------
PREDICT BEFORE YOU RUN (write it down):
  1. The update is `w.data -= lr * w.grad`. Why MINUS? (What did the gradient's
     sign tell us to do?)
  2. What happens to the loss over the steps — up, down, flat? Roughly what shape?
  3. Why must we ZERO the gradients each step before calling backward()?
     (Hint: your _backward uses +=. What piles up if you never reset?)
--------------------------------------------------------------------------------
"""

from engine import Value


# =============================================================================
# THE NEURON  (scaffolding — read it, it's just your engine wired up)
# =============================================================================
#
# One neuron with 2 inputs:   output = tanh(w1*x1 + w2*x2 + b)
#
# w1, w2, b are the KNOBS (weights). They start at random-ish values and we
# will train them. x1, x2 are the INPUT we feed in. Everything here is a Value,
# so the whole computation is a graph your engine can backprop through.

# The knobs we're training. (Fixed starting values so your run matches mine.)
w1 = Value(0.5)
w2 = Value(-0.3)
b  = Value(0.1)

params = [w1, w2, b]   # the three knobs we'll nudge


def neuron(x1, x2):
    """Forward pass: feed two numbers in, get the neuron's output Value out."""
    x1, x2 = Value(x1), Value(x2)
    act = (w1 * x1 + w2 * x2 + b).tanh()   # <-- the neuron, built from your ops
    return act


# =============================================================================
# THE TASK  (scaffolding)
# =============================================================================
#
# We'll teach the neuron ONE example: when the input is (1.0, -1.0),
# the output should be 0.8.  Simple, but it exercises the whole machine.

X1, X2 = 1.0, -1.0     # the input
TARGET = 0.8           # what we want the neuron to output

LEARNING_RATE = 5.0
STEPS = 100


# =============================================================================
# THE TRAINING LOOP
# =============================================================================

print(f"{'step':>4}  {'loss':>10}  {'output':>8}   w1,     w2,     b")
print("-" * 60)

for step in range(STEPS):

    # --- 1. FORWARD: run the neuron, measure how wrong it is ---
    out = neuron(X1, X2)
    loss = (out - TARGET) ** 2      # squared error: 0 when perfect, big when wrong

    # --- 2. ZERO the gradients (scaffolding, but understand WHY — see predict Q3) ---
    for p in params:
        p.grad = 0.0

    # --- 3. BACKWARD: YOUR engine fills every .grad ---
    loss.backward()

    # --- 4. UPDATE: nudge each knob to lower the loss ---
    for p in params:
        # ---------------------- YOUR CODE HERE ----------------------
        # Gradient descent. p.grad tells you how the loss responds to p.
        # Step p in the direction that LOWERS the loss.
        # One line. Use: p.data, LEARNING_RATE, p.grad
        p.data -= (p.grad*LEARNING_RATE)
        #raise NotImplementedError("write the gradient-descent update")
        # ------------------------------------------------------------

    # --- 5. report ---
    if step % 4 == 0 or step == STEPS - 1:
        print(f"{step:>4}  {loss.data:>10.6f}  {out.data:>8.4f}   "
              f"{w1.data:+.3f}, {w2.data:+.3f}, {b.data:+.3f}")

print("-" * 60)
final = neuron(X1, X2)
print(f"\nAfter {STEPS} steps: neuron outputs {final.data:.4f}, target was {TARGET}")
if abs(final.data - TARGET) < 0.01:
    print("It learned. The loss fell because YOUR gradients pointed the way down.\n")
