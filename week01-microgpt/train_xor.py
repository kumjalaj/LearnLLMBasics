"""
Step 3 — Train an MLP to solve XOR (the thing one neuron CANNOT do).

XOR: output 1 when the two inputs DIFFER, 0 when they're the SAME.
    (0,0)->0   (0,1)->1   (1,0)->1   (1,1)->0

No single straight line separates the 1s from the 0s, so a single neuron fails.
A small MLP (a hidden layer) can bend the boundary and solve it.

Same training loop as Step 2 — forward, zero, backward, update — just more knobs.

    ../.venv/bin/python train_xor.py

(Finish Neuron.forward in nn.py first, or this will raise NotImplementedError.)

--------------------------------------------------------------------------------
PREDICT BEFORE YOU RUN:
  1. This network has 2->4->1 neurons. How many total parameters (weights+biases)?
  2. The training loop is IDENTICAL to Step 2. Does anything about backward() or
     the update need to change for a 9-parameter net vs a 3-parameter one? Why/why not?
--------------------------------------------------------------------------------
"""

from nn import MLP

# The 4 XOR examples: (inputs, target)
DATA = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
]

# 2 inputs -> hidden layer of 4 neurons -> 1 output neuron
model = MLP(2, [4, 1])
print(f"Model has {len(model.parameters())} parameters\n")

LEARNING_RATE = 0.1
STEPS = 200

print(f"{'step':>4}  {'loss':>10}")
print("-" * 22)

for step in range(STEPS):

    # --- FORWARD: run all 4 examples, sum their squared errors ---
    loss = None
    for inputs, target in DATA:
        pred = model.forward(inputs)
        err = (pred - target) ** 2
        loss = err if loss is None else loss + err   # total loss over the dataset

    # --- ZERO every gradient ---
    for p in model.parameters():
        p.grad = 0.0

    # --- BACKWARD: your engine fills .grad for all parameters ---
    loss.backward()

    # --- UPDATE: gradient descent on every parameter (same line as Step 2) ---
    for p in model.parameters():
        p.data -= LEARNING_RATE * p.grad

    if step % 20 == 0 or step == STEPS - 1:
        print(f"{step:>4}  {loss.data:>10.6f}")

print("-" * 22)
print("\nFinal predictions (want ~0, ~1, ~1, ~0):")
for inputs, target in DATA:
    pred = model.forward(inputs)
    print(f"  input {inputs} -> {pred.data:+.3f}   (target {target})")
