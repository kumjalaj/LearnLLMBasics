"""
Plot the XOR network's learned equation as a 3D surface + a top-down contour.

  x1, x2  = the two inputs  (the flat floor)
  y       = the network's output  (height above the floor)

Saves xor_surface.png — open it to see the shape.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nn import MLP

DATA = [([0.,0.],0.), ([0.,1.],1.), ([1.,0.],1.), ([1.,1.],0.)]

# --- train ---
model = MLP(2, [4, 1])
for _ in range(300):
    loss = None
    for inp, t in DATA:
        e = (model.forward(inp) - t) ** 2
        loss = e if loss is None else loss + e
    for p in model.parameters(): p.grad = 0.0
    loss.backward()
    for p in model.parameters(): p.data -= 0.1 * p.grad

# --- evaluate the surface on a grid ---
N = 60
xs = np.linspace(-0.3, 1.3, N)
X1, X2 = np.meshgrid(xs, xs)
Y = np.zeros_like(X1)
for i in range(N):
    for j in range(N):
        Y[i, j] = model.forward([float(X1[i, j]), float(X2[i, j])]).data

pts = np.array([[0,0,0],[0,1,1],[1,0,1],[1,1,0]], dtype=float)

fig = plt.figure(figsize=(13, 5.5))

# left: 3D surface
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.plot_surface(X1, X2, Y, cmap="RdBu_r", alpha=0.85, linewidth=0, antialiased=True)
ax.scatter(pts[:,0], pts[:,1], pts[:,2], c=["blue","red","red","blue"], s=90,
           edgecolor="k", depthshade=False)
for (a,b,c) in pts:
    ax.text(a, b, c+0.08, f"({a:.0f},{b:.0f})={c:.0f}", fontsize=8)
ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y (output)")
ax.set_title("The learned equation as a 3D surface\n(a saddle: up at 2 corners, down at 2)")
ax.view_init(elev=28, azim=-58)

# right: top-down contour (same thing, seen from above)
ax2 = fig.add_subplot(1, 2, 2)
cf = ax2.contourf(X1, X2, Y, levels=20, cmap="RdBu_r")
ax2.contour(X1, X2, Y, levels=[0.5], colors="k", linewidths=2)  # the decision boundary
ax2.scatter(pts[:,0], pts[:,1], c=["blue","red","red","blue"], s=120, edgecolor="k", zorder=5)
for (a,b,c) in pts:
    ax2.annotate(f"{c:.0f}", (a,b), textcoords="offset points", xytext=(8,6), fontsize=11, weight="bold")
ax2.set_xlabel("x1"); ax2.set_ylabel("x2")
ax2.set_title("Same surface from above (contour)\nblack line = decision boundary (y=0.5)")
fig.colorbar(cf, ax=ax2, label="output y")

plt.tight_layout()
plt.savefig("xor_surface.png", dpi=110, bbox_inches="tight")
print("saved xor_surface.png")
