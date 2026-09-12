# Neural Network Basics — Recap

*Steps 1–3 of my from-scratch LLM course. Code: `engine.py`, `train_neuron.py`, `nn.py`, `train_xor.py`.*

---

## 1. What a Neural Network Is

A neural network is a **giant math function with millions of adjustable knobs, plus a
procedure for tuning those knobs until it does what you want.** Nothing more mystical
than that.

- The **knobs** are the *weights* and *biases* — just numbers.
- **Training** = tuning the knobs until the outputs get good.
- The only hard question is: *which way do I turn each of a million knobs?* →
  that's what backpropagation answers.

### Neurons, layers, activations

- A network is made of **layers of neurons**. A neuron is basically a container for a
  single number called its **activation**.
- Neurons connect to each other through **weights** (the strength of each connection).
- **Forward pass (one neuron):** take the previous layer's activations `A0, A1, ... An`,
  multiply each by its weight, add them up, add a **bias**, then squash with an
  **activation function**:

  ```
  output = activation_fn( A0*W0 + A1*W1 + ... + An*Wn + bias )
  ```

- The **activation function** (e.g. sigmoid, tanh) decides the neuron's final output.
  Sigmoid/tanh squash the sum into a bounded range. It also adds **non-linearity** —
  without it, stacking layers would collapse to a single straight line.
- The **bias** shifts the threshold — it lets a neuron fire only once the weighted sum
  crosses some point, independent of the inputs.

### The size ladder (what's made of what)

```
network  →  layers  →  neurons  →  operations (+, *, tanh)  →  numbers (the weights & activations)
```

A single neuron is already several operations. A "weight × input" is just one multiply.

---

## 2. Backpropagation (computing the gradients)

**Backpropagation is the algorithm that computes, for every weight and bias, how much it
contributed to the total error (loss).** It works *backwards* from the output.

Mental model: **backprop = distributed tracing for blame.** The loss is an "outage";
the forward pass is a request flowing through a call graph; backprop propagates blame
backward through the graph until every weight knows its share.

### The one invariant

> **`X.grad` = the derivative of the FINAL node (the loss `L`) with respect to `X`.**
> i.e. "if I nudge X a little, how much does the loss move?"

Always measured against the loss `L`, never against the immediate output.

### The chain rule, in code

For `out = self * other` (say `12 = 3 * 4`):

```
self.grad  =  d(out)/d(self)  ×  dL/d(out)
           =    other.data     ×    out.grad
```

- `d(out)/d(self) = other.data` — the **local** derivative (for a product, each input's
  sensitivity is the *other* input's value).
- `dL/d(out) = out.grad` — the blame handed down from everything downstream.
- Multiply them (chain rule) → `self.grad` = the blame for `self`, all the way to the loss.

The recipe every operation runs (note `+=`, because a value used in many places must
**accumulate** blame from all of them):

```python
def _backward():
    self.grad  += other.data * out.grad
    other.grad += self.data  * out.grad
```

### The seed: why `final_node.grad = 1`

Backward starts by setting the loss's own gradient to **1**, because `dL/dL = 1`
(anything's sensitivity to itself is 1). It's the **spark**: for nodes feeding straight
into the loss, `out.grad` *is* this seed. Seed 0 instead and every product becomes
`0 × something = 0` — blame never starts flowing.

### Order matters

Walk the graph in **reverse topological order** — a node's `out.grad` must be finished
before you compute its inputs' grads. (The node closer to the loss gets its gradient first.)

---

## 3. Gradient Descent (using the gradients)

**Backprop and gradient descent are two different steps:**

| | what it does |
|---|---|
| **Backpropagation** | the *measurement* — computes `.grad` for every weight. Changes no weights. |
| **Gradient descent** | the *action* — uses `.grad` to update the weights. Computes no gradients. |

`p.grad` (the gradient) is the handoff between them — output of backprop, input of
gradient descent.

### The update rule

```python
p.data -= LEARNING_RATE * p.grad
```

- **Minus**, because the gradient points *uphill* (toward higher loss); we step the
  opposite way, downhill.
- `p.grad` gives the **direction** (which way is downhill) and **steepness**, but *not*
  how far to step.

### Learning rate = the step size

The learning rate is the throttle that converts "downhill" into "a step of *this* size."

- **Too small** → converges, but crawls (wasted steps).
- **Too big** → overshoots the valley bottom, bounces, may diverge.
- **Just right** → fast descent that still settles.

I saw this live: `lr=0.1` converged smoothly and the weights *froze* once loss hit 0
(because grad → 0 → update → 0). `lr=5.0` bounced forever and never settled.

---

## 4. Why Depth? (XOR)

A **single neuron can only draw one straight line** — it splits the input space into two
halves. Some problems (like **XOR**) can't be separated by any single straight line
(the two classes sit at opposite corners).

Stacking neurons into layers (an **MLP**) lets the network combine several straight-line
pieces into a **bent, curved boundary** — solving what one neuron can't. Each hidden
neuron still draws just a line; the output neuron *combines* them into the bend.

The profound part: going from 3 parameters to 17, from one neuron to a network, the
**learning machinery didn't change one character** — same `backward()`, same update loop.
Scaling is "same algorithm, bigger graph." (GPT = this same loop, billions of parameters.)

The trained network **is an equation** — a big `tanh(tanh(...) ...)` with fitted
coefficients. Training didn't write XOR logic; it molded a flexible equation's
coefficients until it computed XOR. Gradient descent is a surface-shaping process.

---

## The Loop (all of it, in one place)

```
initialize weights ONCE (small, random, symmetric around 0)
repeat many steps:
    FORWARD:   run the network → compute the loss
    ZERO:      reset every .grad to 0
    BACKWARD:  loss.backward()  → fills every .grad   (backpropagation)
    UPDATE:    p.data -= lr * p.grad  on every weight  (gradient descent)
```

Every neural network on earth — including GPT — is this loop. The next file
(`02_language_model.md`) applies it to predicting text.
