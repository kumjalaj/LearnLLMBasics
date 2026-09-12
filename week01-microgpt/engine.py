"""
Step 1: A scalar autograd engine, from scratch. Pure Python, zero dependencies.

Every gradient in every LLM ever trained is this, repeated a trillion times.

YOUR JOB: implement the 7 spots marked `YOUR CODE HERE`.
Everything else (operator sugar, repr) is scaffolding — ignore it.

Run `python test_engine.py` to check yourself. It verifies your analytic gradients
against numerical finite differences, so it cannot be fooled by a plausible-looking
wrong answer.

--------------------------------------------------------------------------------
PREDICT BEFORE YOU RUN (protocol loop #4). Write your answers down first:

  1. For c = a * b, what is dc/da? In terms of what values?
  2. If a node feeds into TWO downstream nodes, do its gradients overwrite or accumulate?
     Why? What breaks if you get this wrong?
  3. Why must we walk the graph in reverse topological order? What happens if we
     process a node before all of its consumers?
--------------------------------------------------------------------------------
"""


class Value:
    """A scalar, and the gradient tape that produced it."""

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        # _backward: given self.grad, push gradient into the children.
        # Default: a leaf has no children, so nothing to push.
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    # ------------------------------------------------------------------
    # THE OPS. Each builds the forward value, then closes over the inputs
    # to define how gradient flows backward through it.
    # ------------------------------------------------------------------

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # ---------------- YOUR CODE HERE (1/7) ----------------
            # out = self + other.  Given out.grad, what does each input receive?
            # Think: d(out)/d(self) = ?   and remember the accumulation question above.
             # d(out)/d(self) is 1
             self.grad  += out.grad
             other.grad += out.grad
            # ------------------------------------------------------

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # ---------------- YOUR CODE HERE (2/7) ----------------
            # out = self * other.  This is the one everybody gets right and then
            # gets subtly wrong when self IS other (i.e. x * x). Your test will catch it.
            self.grad += other.data*out.grad
            other.grad += self.data*out.grad
            # ------------------------------------------------------

        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only supports constant exponents"
        out = Value(self.data**k, (self,), f"**{k}")

        def _backward():
            # ---------------- YOUR CODE HERE (3/7) ----------------
            # out = self ** k, with k a constant.
            self.grad += k*self.data**(k-1)*out.grad

            # ------------------------------------------------------

        out._backward = _backward
        return out

    def exp(self):
        import math

        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            # ---------------- YOUR CODE HERE (4/7) ----------------
            # out = e**self.  There is a shortcut here: the derivative is the output
            # itself. Use out.data — this trick is why exp is cheap, and it shows up
            # again in softmax.
            self.grad += out.data * out.grad

            # ------------------------------------------------------

        out._backward = _backward
        return out

    def log(self):
        import math

        assert self.data > 0, "log of non-positive"
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            # ---------------- YOUR CODE HERE (5/7) ----------------
            # out = ln(self).  You will meet this again inside cross-entropy loss.
            self.grad += (1 / self.data) * out.grad

            # ------------------------------------------------------

        out._backward = _backward
        return out

    def tanh(self):
        import math

        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            # ---------------- YOUR CODE HERE (6/7) ----------------
            # out = tanh(self).  Like exp, the derivative is expressible in terms of
            # the OUTPUT, not the input. Find it. (This is why saturating activations
            # kill gradients — you should be able to see exactly why from your formula.)
            self.grad += (1 - out.data**2) * out.grad
            # ------------------------------------------------------

        out._backward = _backward
        return out

    # ------------------------------------------------------------------
    # THE DRIVER. This is the other half of the concept: the graph walk.
    # ------------------------------------------------------------------

    def backward(self):
        """Populate .grad on every node in the graph that produced self."""
        # ---------------- YOUR CODE HERE (7/7) ----------------
        # Two parts:
        #   (a) Build a topological ordering of the graph reachable from self.
        #       (DFS, post-order, with a visited set. ~8 lines.)
        #   (b) Seed self.grad, then walk the order in REVERSE calling node._backward().
        #
        # Question to answer before you write it: what do you seed self.grad to, and why
        # is that value and not some other one? (Hint: d(self)/d(self).)
        topo = []
        visited = set()
        def build_topo(node):
            if node not in visited:
                visited.add(node)
                for child_node in node._prev:
                    build_topo(child_node)
                topo.append(node)
        build_topo(self)
        ## Seed
        self.grad = 1
        # walk in reverse, firing each node's own recipe
        for node in reversed(topo):
            node._backward()
        # ------------------------------------------------------

    # ------------------------------------------------------------------
    # Scaffolding below — no concept lives here. Ignore it.
    # ------------------------------------------------------------------

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"
