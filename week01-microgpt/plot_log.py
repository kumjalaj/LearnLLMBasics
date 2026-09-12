"""Plot log(x) and the loss -log(x) side by side, to see the shapes."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

x = np.linspace(0.01, 3, 400)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# --- left: ln(x) itself ---
ax1.plot(x, np.log(x), lw=2.5, color="#2166ac")
ax1.axhline(0, color="gray", lw=0.8)
ax1.axvline(1, color="gray", lw=0.8, ls="--")
ax1.scatter([1], [0], color="black", zorder=5)
ax1.annotate("ln(1) = 0\n(the turning point)", (1, 0), xytext=(1.3, 0.6),
             fontsize=10, arrowprops=dict(arrowstyle="->"))
ax1.annotate("x < 1  →  NEGATIVE\n(dives to −∞ near 0)", (0.15, np.log(0.15)),
             xytext=(0.5, -3.2), fontsize=10, color="#b2182b",
             arrowprops=dict(arrowstyle="->", color="#b2182b"))
ax1.annotate("x > 1  →  positive", (2.2, np.log(2.2)), xytext=(1.6, 1.2), fontsize=10)
ax1.set_title("ln(x)  —  negative whenever x < 1")
ax1.set_xlabel("x"); ax1.set_ylabel("ln(x)")
ax1.set_ylim(-4.5, 2); ax1.grid(alpha=0.2)

# --- right: the loss, -ln(x), over probabilities [0,1] ---
p = np.linspace(0.01, 1.0, 400)
ax2.plot(p, -np.log(p), lw=2.5, color="#b2182b")
ax2.scatter([1], [0], color="black", zorder=5)
ax2.annotate("p = 1 (right & certain)\nloss = 0", (1, 0), xytext=(0.5, 0.6),
             fontsize=10, arrowprops=dict(arrowstyle="->"))
ax2.annotate("p → 0 (said 'impossible')\nloss → ∞", (0.05, -np.log(0.05)),
             xytext=(0.25, 3.4), fontsize=10,
             arrowprops=dict(arrowstyle="->"))
for pv in [0.5, 0.1, 0.01]:
    ax2.scatter([pv], [-np.log(pv)], color="#2166ac", zorder=5)
    ax2.annotate(f"p={pv}\n→ {-np.log(pv):.2f}", (pv, -np.log(pv)),
                 textcoords="offset points", xytext=(8, -2), fontsize=8)
ax2.set_title("your loss:  -ln(p)  —  'surprise'\n(minus flips it positive)")
ax2.set_xlabel("p  (prob model gave the correct answer)")
ax2.set_ylabel("loss = -ln(p)")
ax2.set_ylim(-0.3, 5); ax2.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("log_curves.png", dpi=110, bbox_inches="tight")
print("saved log_curves.png")
