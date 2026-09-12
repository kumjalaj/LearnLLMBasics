"""
Gradient checker for engine.py.

Your analytic gradients are compared against numerical finite differences:
    df/dx  ~=  (f(x+h) - f(x-h)) / 2h

This is ground truth. It cannot be fooled by a formula that merely looks right.

    python test_engine.py
"""

import math
import random

from engine import Value

H = 1e-6
TOL = 1e-4


def numeric_grad(fn, inputs, i):
    """d fn / d inputs[i], by central difference on plain floats."""
    lo = list(inputs)
    hi = list(inputs)
    lo[i] -= H
    hi[i] += H
    return (fn(*hi) - fn(*lo)) / (2 * H)


def check(name, build, floats, hint=""):
    """build: takes Values -> Value.  floats: the raw numbers to feed in."""
    vals = [Value(x) for x in floats]
    out = build(*vals)
    out.backward()

    # ground truth via finite differences on the same expression in plain floats
    def as_float(*xs):
        return build(*[Value(x) for x in xs]).data

    ok = True
    for i, v in enumerate(vals):
        want = numeric_grad(as_float, floats, i)
        got = v.grad
        if abs(want - got) > TOL * max(1.0, abs(want)):
            if ok:
                print(f"\n  FAIL  {name}")
                if hint:
                    print(f"        {hint}")
            print(f"        input[{i}]={floats[i]:+.4f}  analytic={got:+.8f}  numeric={want:+.8f}")
            ok = False
    if ok:
        print(f"  pass  {name}")
    return ok


def main():
    random.seed(0)
    r = lambda: random.uniform(-2, 2)  # noqa: E731
    p = lambda: random.uniform(0.5, 3)  # noqa: E731

    tests = [
        # --- the individual ops ---
        ("add", lambda a, b: a + b, [r(), r()], ""),
        ("mul", lambda a, b: a * b, [r(), r()], ""),
        ("pow", lambda a: a**3, [p()], ""),
        ("exp", lambda a: a.exp(), [r()], ""),
        ("log", lambda a: a.log(), [p()], ""),
        ("tanh", lambda a: a.tanh(), [r()], ""),
        # --- TRAP 1: the same node used twice. ---
        # If your backward does `self.grad = ...` instead of `self.grad += ...`,
        # one of these two writes clobbers the other and you lose half the gradient.
        (
            "x * x  (shared node)",
            lambda a: a * a,
            [r()],
            "d(x*x)/dx = 2x. If you got x, you ASSIGNED where you should have ACCUMULATED.",
        ),
        # --- TRAP 2: a diamond. One node feeding two paths that later rejoin. ---
        (
            "diamond: (x+y) * (x-y)",
            lambda a, b: (a + b) * (a - b),
            [r(), r()],
            "x flows down two paths. Both must contribute. Accumulation again.",
        ),
        # --- realistic composites: this is a neuron, and this is cross-entropy ---
        (
            "neuron: tanh(w*x + b)",
            lambda w, x, b: (w * x + b).tanh(),
            [r(), r(), r()],
            "",
        ),
        (
            "softmax-ish: -log(e^a / (e^a + e^b))",
            lambda a, b: -((a.exp() / (a.exp() + b.exp())).log()),
            [r(), r()],
            "This IS cross-entropy loss over 2 classes. You will see it again in Week 2.",
        ),
        (
            "deep chain",
            lambda a, b, c: ((a * b + c).tanh() * a + b.exp()).log() ** 2,
            [p(), p(), p()],
            "",
        ),
    ]

    print("\ngradient check (analytic vs. numerical)\n" + "-" * 46)
    results = []
    for name, build, floats, hint in tests:
        try:
            results.append(check(name, build, floats, hint))
        except NotImplementedError as e:
            print(f"  ----  {name}  (not implemented: {e})")
            results.append(False)
        except Exception as e:
            print(f"  ERR   {name}: {type(e).__name__}: {e}")
            results.append(False)

    n_ok = sum(results)
    print("-" * 46)
    print(f"{n_ok}/{len(results)} passing")
    if n_ok == len(results):
        print(
            "\nAll gradients match ground truth. Your autograd is correct.\n"
            "Now go answer the 3 PREDICT questions at the top of engine.py out loud,\n"
            "then tell Claude and let it probe you.\n"
        )
    print()


if __name__ == "__main__":
    main()
