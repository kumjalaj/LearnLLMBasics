"""
Visualize what the trained MLP actually learned for XOR.

Draws the network's decision surface over the 2D input space as an ASCII heatmap.
Dark (#, @) = output near 1.  Light (space, .) = output near 0.
The 4 XOR training points are marked with their target labels.

    ../.venv/bin/python visualize_xor.py

No dependencies — pure Python, using your engine + nn.
"""

from nn import MLP

DATA = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
]

# --- train the same model as train_xor.py ---
model = MLP(2, [4, 1])
LR, STEPS = 0.1, 300
for step in range(STEPS):
    loss = None
    for inputs, target in DATA:
        err = (model.forward(inputs) - target) ** 2
        loss = err if loss is None else loss + err
    for p in model.parameters():
        p.grad = 0.0
    loss.backward()
    for p in model.parameters():
        p.data -= LR * p.grad

# --- draw the decision surface ---
RAMP = " .:-=+*#%@"          # light -> dark, i.e. output 0 -> 1
ROWS, COLS = 25, 50
LO, HI = -0.3, 1.3            # a bit of margin around the [0,1] square


def char_for(value):
    v = max(0.0, min(1.0, value))     # clamp to [0,1]
    return RAMP[min(len(RAMP) - 1, int(v * len(RAMP)))]


def near(a, b, tol=0.06):
    return abs(a - b) < tol


print("\nDecision surface the network learned (dark = 1, light = 0):\n")
print("      x1 ->")
# row 0 is the TOP, which is the HIGHEST x2 — so iterate x2 from HI down to LO
for r in range(ROWS):
    x2 = HI - (HI - LO) * r / (ROWS - 1)
    line = []
    for c in range(COLS):
        x1 = LO + (HI - LO) * c / (COLS - 1)
        out = model.forward([x1, x2]).data
        # overlay the 4 training points with their target label
        label = None
        for (tx1, tx2), target in DATA:
            if near(x1, tx1, 0.03) and near(x2, tx2, 0.05):
                label = str(int(target))
        line.append(label if label else char_for(out))
    tag = " x2" if r == 0 else ("  |" if r < ROWS - 1 else " v ")
    print(f"{tag} {''.join(line)}")

print("\nThe 0s and 1s are your 4 training points (target labels).")
print("Notice: the dark regions wrap around to reach BOTH 1-corners,")
print("while staying light at BOTH 0-corners. No single straight line")
print("could do that — the hidden layer bent the boundary.\n")
