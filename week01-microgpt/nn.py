"""
Step 3 — Building blocks: Neuron -> Layer -> MLP.

All built from your engine's Value. A network is just a bigger graph of Values,
so your backward() already knows how to train it. Nothing new to learn about
learning — we're only wiring more neurons together.

YOUR JOB: one method — Neuron.forward (marked YOUR CODE HERE). It's the weighted
sum you hardcoded in Step 2 (w1*x1 + w2*x2 + b), generalized to any number of
inputs. Everything else is scaffolding.
"""

import random

from engine import Value

random.seed(1337)   # so your run matches mine


class Neuron:
    """One neuron: n weights + a bias. output = tanh(sum(w_i * x_i) + b)."""

    def __init__(self, n_inputs):
        # one weight per input, plus one bias — all Values, all trainable knobs
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(random.uniform(-1, 1))

    def forward(self, x):
        """
        x is a list of inputs (plain numbers or Values), same length as self.w.
        Return the neuron's output Value: tanh( w0*x0 + w1*x1 + ... + b ).

        In Step 2 you wrote this for exactly 2 inputs:
            act = (w1 * x1 + w2 * x2 + b).tanh()
        Now do it for ANY number of inputs, by looping over the pairs.
        """
        # ------------------------- YOUR CODE HERE -------------------------
        # Plan (fill it in):
        #   1. start a running total at the bias:      total = self.b
        #   2. for each (weight, input) pair, add w*x: total = total + w * x
        #      (use zip(self.w, x) to walk the pairs together)
        #   3. squash it and return:                   return total.tanh()
        total_value = self.b
        for weight, value in zip(self.w, x):
            total_value += weight * value
        return total_value.tanh()
        # ------------------------------------------------------------------

    def parameters(self):
        return self.w + [self.b]


class Layer:
    """A row of neurons, all fed the same inputs. Outputs one value per neuron."""

    def __init__(self, n_inputs, n_neurons):
        self.neurons = [Neuron(n_inputs) for _ in range(n_neurons)]

    def forward(self, x):
        outs = [n.forward(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    """Multi-Layer Perceptron: layers stacked, each feeding the next."""

    def __init__(self, n_inputs, layer_sizes):
        sizes = [n_inputs] + layer_sizes
        self.layers = [Layer(sizes[i], sizes[i + 1]) for i in range(len(layer_sizes))]

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)   # output of one layer becomes input to the next
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
