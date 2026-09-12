"""Print the actual equation the trained XOR network represents."""
from nn import MLP

DATA = [([0.,0.],0.), ([0.,1.],1.), ([1.,0.],1.), ([1.,1.],0.)]
model = MLP(2, [4, 1])
for _ in range(300):
    loss = None
    for inp, t in DATA:
        e = (model.forward(inp) - t) ** 2
        loss = e if loss is None else loss + e
    for p in model.parameters(): p.grad = 0.0
    loss.backward()
    for p in model.parameters(): p.data -= 0.1 * p.grad

hidden, out = model.layers[0], model.layers[1]

print("\nThe learned equation for your XOR network:\n")
for i, n in enumerate(hidden.neurons):
    w1, w2 = n.w[0].data, n.w[1].data
    b = n.b.data
    print(f"  h{i+1} = tanh({w1:+.2f}*x1 {w2:+.2f}*x2 {b:+.2f})")

on = out.neurons[0]
vs = [v.data for v in on.w]
c = on.b.data
terms = " ".join(f"{v:+.2f}*h{i+1}" for i, v in enumerate(vs))
print(f"\n  y  = tanh({terms} {c:+.2f})")

print("\nVerify by plugging in the 4 inputs:")
for inp, t in DATA:
    print(f"  x1={inp[0]}, x2={inp[1]}  ->  y = {model.forward(inp).data:+.3f}   (want {t})")
print()
