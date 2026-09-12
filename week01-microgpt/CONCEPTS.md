# Step 1 — Backprop, from zero

No ML background assumed. No calculus you need to recall.

Read this once, close it, then write the code.

---

## Part 1 — What is a neural network, actually?

Strip the mystique. A neural network is:

> **A giant math function with millions of adjustable knobs, and a procedure for
> automatically turning the knobs until the function does what you want.**

That's the whole thing.

- The **knobs** are called *weights* or *parameters*. Just numbers. GPT-4 has ~1.7 trillion of them.
- The **function** takes an input (some text) and produces an output (a guess at the next word).
- **Training** = turning the knobs until the guesses get good.

The only hard question is: **which way do I turn each of a trillion knobs?**

That question is the entire field. Backprop is the answer.

---

## Part 2 — Loss: a single number that says how wrong we are

You show the model `"the cat sat on the"` and it should say `"mat"`.

It says `"banana"`. Bad. We compute a number — the **loss** — that is big when the model is
wrong and small when it's right. Say loss = 8.2.

Now the entire goal of training collapses to one sentence:

> **Make that number go down.**

Everything from here is mechanics.

---

## Part 3 — Gradient = sensitivity (this is the only "math" idea you need)

Take one knob, `w`, currently set to `3.0`. Loss is currently `8.2`.

Nudge it: set `w = 3.001`. Recompute the loss. It becomes `8.195`.

The loss went **down** by `0.005` when we nudged `w` **up** by `0.001`. So:

    sensitivity of loss to w  =  -0.005 / 0.001  =  -5

That number, `-5`, is **the gradient of the loss with respect to `w`**. Written `dL/dw`.

**That's all a gradient is.** It answers exactly one question:

> *"If I wiggle this knob a tiny bit up, how much — and in which direction — does the
> loss move?"*

And it tells you what to do:

- Gradient is **negative** (`-5`) → nudging `w` up made loss go **down** → **increase `w`**.
- Gradient is **positive** → nudging `w` up made loss go **up** → **decrease `w`**.

So the update rule is literally: **step each knob in the direction opposite its gradient.**

    w = w - learning_rate * w.grad

That's gradient descent. That's training. You now know how every model on earth is trained.

Magnitude matters too: gradient of `-5` means this knob is influential (loss moves 5× as fast
as the knob). A gradient of `-0.0001` means this knob barely matters — leave it alone.

### So why not just do exactly what I described?

You could! Nudge a knob, recompute the loss, measure the change. That works and it's called
finite differences — **it's literally what `test_engine.py` uses as ground truth.**

But: it takes one full forward pass **per knob**. With 1.7 trillion knobs that's 1.7 trillion
forward passes to take **one** training step. Heat death of the universe.

**Backprop computes the gradient for ALL knobs in ONE backward pass.** That is the entire
reason it exists. It is a performance optimization — an unbelievably good one — and nothing more.

---

## Part 4 — Backprop is distributed tracing for blame

Here's the framing that should click for you.

Your loss is an **outage**: latency is 8.2 seconds, and it should be 0.

The forward pass is a **request flowing through a call graph of services**. Each service does
a small computation and passes its result downstream. `+`, `*`, `tanh` — those are your services.

Now you want the root cause: **how much did each service contribute to the 8.2 seconds?**

You do what you'd do at Amazon: **propagate blame backward through the call graph.**

    "I'm the final node. I own 100% of the blame."
      → "I got my blame from above. Given how I combined my inputs, here's how much
         of it belongs to each input. Passing it down."
        → ...and so on, backward, until every leaf knows its share.

That's backprop. Blame propagation over a DAG. You've debugged this exact shape a hundred times.

### The local rule

Every node follows the *same* rule, and it doesn't know or care what network it's in:

```
child.grad += (how sensitive I am to this child) * (my own blame)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^     ^^^^^^^^^^^^^^
              LOCAL — computable from my own          handed to me
              inputs alone                            from above
```

**That one line is backpropagation.** Every op you're about to write is that template with a
different "how sensitive am I" term.

The locality is the profound part: a `*` node has no idea it lives inside an attention head
inside GPT. It knows multiplication. It knows its local rule. That's what lets you compose a
trillion of them and still get exact gradients.

---

## Part 5 — The six local rules (I'm giving you these; don't derive them)

For each op: *if my output's blame is `out.grad`, how much goes to each input?*

### `out = a + b`  → addition is a **blame router**

    a.grad += 1 * out.grad          i.e.   a.grad += out.grad
    b.grad += 1 * out.grad          i.e.   b.grad += out.grad

Why 1? Bump `a` by 0.001 and `out` moves by exactly 0.001. Perfect passthrough. So `+` just
**copies blame to both inputs, unchanged.**

### `out = a * b`  → multiplication is a **blame switcher**

    a.grad += b.data * out.grad
    b.grad += a.data * out.grad

Why? If `b = 10`, then bumping `a` by 0.001 moves `out` by 0.01 — ten times as much. `a`'s
sensitivity *is* `b`'s value. **Each input's sensitivity is the OTHER input's value.**

Note this needs `b`'s value at backward time — which is why every op closes over its inputs.
The forward pass has to remember what it saw.

### `out = a ** k`   (k is a constant, like 2 or 3)

    a.grad += (k * a.data**(k-1)) * out.grad

(The power rule. `a**2` → `2*a`. `a**3` → `3*a**2`. Just apply the formula.)

### `out = exp(a)`   (e to the power a)

    a.grad += out.data * out.grad

The sensitivity of `exp` is **its own output**. Neat, cheap, and it shows up again in softmax.

### `out = log(a)`   (natural log)

    a.grad += (1 / a.data) * out.grad

You'll meet this again inside the loss function itself.

### `out = tanh(a)`   (squashes any number into the range −1 to +1)

    a.grad += (1 - out.data**2) * out.grad

**Stare at this one for a second.** When `tanh` saturates — output near `+1` or `−1` — then
`1 - out²` is nearly **zero**. So it multiplies the incoming blame by ~0, and *no blame reaches
anything upstream.* Learning stops dead.

That is the **vanishing gradient problem**, and you just watched it happen in one line of
arithmetic. It's why deep networks abandoned `tanh` for `relu`, and it's the kind of thing
that sounds like jargon until you see the multiply-by-zero yourself.

---

## Part 6 — The two things that will actually bite you

These are graph problems, not math problems. This is your part.

### (a) Blame ACCUMULATES. `+=`, never `=`.

What if one node feeds **two** downstream consumers? Say `L = a*b + a*c`. Node `a` is used twice.

Both paths independently blame `a`. Neither path knows the other exists (locality!). So `a`'s
true total blame is the **sum** of what both paths deposit.

    a.grad += ...     ✅ each consumer adds its share
    a.grad  = ...     ❌ the second consumer silently ERASES the first

This is not an edge case — reuse is the *norm*. In a transformer, the residual stream feeds
into attention *and* skips around it. Every input feeds every layer. Get this wrong and your
gradients are quietly half-right, which is the worst possible bug: no crash, just a model that
trains badly for reasons you can't see.

*(Bonus: you now understand why PyTorch makes you call `optimizer.zero_grad()`. Blame
accumulates — so if you don't reset it between batches, last batch's blame keeps piling into
this one. Forgetting it is the single most common bug in deep learning.)*

### (b) REVERSE TOPOLOGICAL ORDER.

You cannot compute a node's blame until **every consumer of that node has already reported in.**

Same as service-level blame attribution: you can't total up a shared service's contribution
until every caller has been accounted for.

So: process the final node first, then walk backward, never visiting a node until everything
downstream of it is done. That ordering is exactly **reverse topological order**.

Topological sort = DFS post-order + a visited set. You've written this before, in dependency
resolution. It's the same algorithm.

Get the order wrong and you read a `.grad` that isn't finished yet. You get a number, not a
crash. Silent wrongness again.

### (c) The seed

`backward()` has to start somewhere: it sets the final node's own blame before walking.

To what value? The final node's blame *with respect to itself*. "If I wiggle the loss by 1,
how much does the loss change?" It's not a convention — it's forced. You'll see it.

---

## What "I understand this" actually means

Not "that made sense while reading." The bar is these four:

1. You can state the blame rule — `child.grad += local_sensitivity * out.grad` — cold.
2. You can say why `+=` not `=`, and name a place in a transformer where it matters.
3. You can say why reverse-topological, and what kind of bug you get if you skip it.
4. You can explain, from the `tanh` formula, why deep networks stopped using `tanh`.

---

## Now go write it

Close this. Open `engine.py`. Seven spots.

**Six of them are copy-the-rule-from-Part-5** — genuinely one line each. Don't overthink them.
The point isn't that they're hard; it's that typing them yourself makes them stick.

**The seventh — `backward()` — is the real exercise.** Topological sort, seed the gradient,
walk in reverse. That's the graph problem, and that's the one you should actually sweat.

Stuck for 20 minutes on any one spot? Come back and ask. Stuck is expected; grinding for two
hours is waste.
