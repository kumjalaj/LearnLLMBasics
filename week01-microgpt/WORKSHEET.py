"""
WORKSHEET — fill in the blanks, then ask Claude to verify.

Rules for this round:
  - It does NOT need to compile. Pseudocode is fine. Rough is fine.
  - You are pattern-matching against the ONE worked example (__add__) below.
  - The formula you need is written right there in each comment. You're not summoning
    anything from memory — you're TYPING it and reasoning about why it's shaped that way.
  - When you've taken a swing at all of them, tell Claude "verify my worksheet".

The shape repeats every time (this is the closure pattern):
    1. compute `out` = the forward math, right now
    2. define `_backward()` = a saved recipe that pushes blame into the inputs
    3. staple it on:  out._backward = _backward

Every op differs ONLY in the one formula line inside _backward. That's it.
"""


# =============================================================================
# WORKED EXAMPLE — study this one. Every line explained. Your template.
# =============================================================================

def add_backward_EXAMPLE(self, other, out):
    """
    Forward was:  out.data = self.data + other.data     (e.g. 3 + 4 = 7)

    Question backward answers: given out's blame (out.grad), how much blame
    goes to `self`, and how much to `other`?

    Addition is a PASSTHROUGH. Bump self by 0.001 -> out moves by exactly 0.001.
    So self's sensitivity is 1. Same for other. Blame flows through unchanged.
    """
    self.grad  += 1 * out.grad     # the "1" is the local sensitivity; often just written: += out.grad
    other.grad += 1 * out.grad
    # WHY +=, not = ?  Because self might be used elsewhere too, and all its
    # blame must ADD UP. Overwriting would erase the other contributions.


# =============================================================================
# YOUR TURN. Fill the `self.grad += ...` lines. Formula is in each docstring.
# =============================================================================

def mul_backward(self, other, out):
    """
    Forward was:  out.data = self.data * other.data     (e.g. 3 * 4 = 12)

    Multiplication is the SWITCHER: each input's sensitivity is the OTHER
    input's value. If other = 4, bumping self by 0.001 moves out by 0.004.

    Formula:  self.grad  += other.data * out.grad
              other.grad += self.data  * out.grad
    """
    self.grad  += other.data * out.grad
    other.grad += self.data * out.grad
    pass


def pow_backward(self, k, out):
    """
    Forward was:  out.data = self.data ** k     (k is a constant, e.g. 2 or 3)

    Power rule: derivative of x**k is k * x**(k-1).

    Formula:  self.grad += (k * self.data**(k-1)) * out.grad
    """
    # ---- your code here ----
    self.grad +=(k * self.data**(k-1)) * out.grad
    pass


def exp_backward(self, out):
    """
    Forward was:  out.data = exp(self.data)      (e to the power self)

    The slope of exp is its OWN OUTPUT value. So the sensitivity is out.data itself.

    Formula:  self.grad += out.data * out.grad
    """
    # ---- your code here ----
    self.grad += out.data * out.grad
    pass


def log_backward(self, out):
    """
    Forward was:  out.data = log(self.data)      (natural log)

    Slope of log(x) is 1/x.

    Formula:  self.grad += (1 / self.data) * out.grad
    """
    # ---- your code here ----
    self.grad += (1 / self.data) * out.grad
    pass


def tanh_backward(self, out):
    """
    Forward was:  out.data = tanh(self.data)     (squashes into range -1..+1)

    Slope of tanh, written using its own output:  1 - out**2

    Formula:  self.grad += (1 - out.data**2) * out.grad

    After you write it: notice that when out.data is near +1 or -1, (1 - out^2)
    is ~0, so almost no blame flows back. That's the vanishing gradient problem.
    """
    # ---- your code here ----
    self.grad += (1 - out.data**2) * out.grad
    pass


# =============================================================================
# THE BIG ONE — backward(). Don't write Python. Write ENGLISH / pseudocode.
# We'll turn it into real code together.
# =============================================================================

def backward_PLAN(final_node):
    """
    Goal: fill in .grad on EVERY node in the graph that produced final_node.

    You have all the little _backward recipes stapled on the nodes already.
    You just need to fire them in the right ORDER.

    Answer these three in plain English in the space below:

    STEP 1 — ORDER:
       In what order must we visit the nodes, and why can't we just visit them
       in any random order? (Hint: to give a node its blame, what must be true
       about the nodes it feeds into?)

    STEP 2 — SEED:
       Before walking, we set final_node.grad to one specific number. What number,
       and why that one and not, say, 0?

    STEP 3 — WALK:
       Then we go through the nodes in ___ order and call ___ on each. Fill blanks.
    """
    # ---- write your plain-English answers here ----
    #
    # STEP 1 (order):
    #
    # STEP 2 (seed value + why):
    #
    # STEP 3 (walk):
    #
    1. Using final_node, do mul_backward
    2. While walking to visit do , just do add_backward_EXAMPLE
    3. Iterate till you reach node 0.
    
    pass
