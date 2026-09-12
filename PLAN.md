# LLM Internals — 12 Week Plan

**Goal:** Understand LLMs from the metal up, well enough that the non-obvious business
opportunity becomes visible. Not to ship a product. Not to publish. To *see*.

**Why this and not a startup right now:** My unfair advantage (10y distributed systems,
2y LLM voice at Alexa) is real, but the business ideas I can generate today are surface
pattern-matches on what's visible in the market. Depth is the missing map. Depth also
compounds and doesn't expire.

**Capacity:** Nights + weekends, ~8-10 hrs/week. No monetization pressure for 12 weeks.
**Hardware:** M4, 10 cores, 16GB unified. Local for Phases 0/1/3. Cloud GPU (~$100) for Phase 2.

---

## The Learning Protocol (non-negotiable)

The generation effort IS the learning. Reading code you understand and writing code you
understand feel identical from the inside and are not. 10 years of pattern-matching makes
me *more* vulnerable to this, not less — everything will look obvious, and I won't notice
that I couldn't have produced it.

**The rule:** I write the code where the concept lives. AI writes everything else.

### I write by hand, from a blank file (~300 lines across 12 weeks)
- The backward pass
- Attention (single-head, then multi-head)
- Positional encoding
- The sampling loop
- The KV cache
- The quantization math

### AI writes (delegate freely, zero concept lives here)
- Data loaders, tokenizer plumbing, plotting, arg parsing
- Config, checkpointing, training-loop scaffolding
- Eval harnesses, test rigs, boilerplate

### The five loops (AI as examiner, not author)
1. **I write → AI critiques.** Generation effect + instant expert review.
2. **AI deletes → I reconstruct.** Core function hollowed out; I fill the blank body. Repeat 1 week later.
3. **AI injects a bug → I hunt.** Softmax on the wrong axis, missing causal mask, off-by-one in
   positional encoding. Best test of real understanding there is.
4. **Predict before running.** Tensor shapes, loss curve, what breaks if I drop the causal mask.
   Then run. Prediction error = the learning signal.
5. **I explain back → AI probes for holes.** Tireless Socratic examiner.

### The self-check (run it cold, any time)
Blank file, 20 minutes, implement multi-head attention from memory.
Can't do it → don't know it. Regardless of how many videos watched or how obvious it felt.

---

## Phase 0 — Foundations by hand (Week 1)

**Resource:** [microgpt](https://karpathy.github.io/2026/02/12/microgpt/) — 200 lines, pure Python, zero deps.

Type it out. Do not clone it. No PyTorch to hide behind — you see every gradient.

- [ ] Autograd from scratch: build the graph, implement backward
- [ ] Attention by hand, blank file
- [ ] Train it on tiny text, watch loss fall
- [ ] **Gate:** explain backprop through attention to the AI without notes; survive the probing

## Phase 1 — The canonical path (Weeks 2–4)

**Resources:** [Zero to Hero](https://karpathy.ai/zero-to-hero.html) → nanoGPT.
[Raschka, *Build an LLM (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch) as the systematic reference.

- [ ] micrograd → makemore (bigram → MLP → the whole ladder)
- [ ] "Let's build GPT" — multi-head attention, residuals, layernorm, blocks
- [ ] Tokenization properly (BPE — where most people wave their hands)
- [ ] **Gate:** cold multi-head attention from memory in 20 min. Plus: find 3 injected bugs.

## Phase 2 — The full pipeline (Weeks 5–8)

**Resource:** [nanochat](https://github.com/karpathy/nanochat) — ~8k lines readable PyTorch,
entire pipeline, single GPU node, ~$100 in credits.

This didn't exist three years ago. Train a real (small) ChatGPT end to end with every stage visible.

- [ ] Tokenizer → pretraining → SFT → eval → inference → chat UI
- [ ] Rent the GPU node. Run the speedrun. Then go back and understand each stage.
- [ ] Break each stage deliberately. Learn what each one is actually load-bearing for.
- [ ] **Gate:** explain what every stage contributes, and what the model looks like without it.

## Phase 3 — The differentiator (Weeks 9–12) ← this is MY lane

Everyone in this cohort learns to train. Almost nobody learns to **serve fast and reliably
under load** — it needs distributed-systems instincts they don't have and I spent 10 years
acquiring. This is also exactly what makes a local model on an edge device viable.

M4 + Metal is genuinely the right machine for this.

- [ ] Quantize my model by hand — understand the math, not just the flag (GGUF, AWQ, GPTQ)
- [ ] KV cache: implement it, then profile it. Where does the memory actually go?
- [ ] Profile inference end to end. Where does the time actually go? Predict first, then measure.
- [ ] Batching, continuous batching, and why throughput and latency fight
- [ ] Read llama.cpp and vLLM. Understand *why they are shaped the way they are*.
- [ ] **Gate:** take a real model, get it running locally at a latency I'd actually ship,
      and be able to explain every millisecond.

---

## What I am explicitly NOT doing

- **Not building another website.** Fynater taught me that lesson cheaply. Commodity category,
  no moat, none of my advantage used.
- **Not building a hardware device.** Capital, supply chain, firmware, slow feedback loops.
  Kills a nights-and-weekends bet dead.
- **Not inventing full-duplex voice.** That layer is being commoditized by labs with far more
  compute than me, on a timeline of months (GPT-Live shipped July 2026; NVIDIA PersonaPlex is
  MIT-licensed; ByteDance Seeduplex). Do not get run over.
- **Not monetizing for 12 weeks.** If a business appears, good. If not, I'm a categorically
  more dangerous engineer and I enjoyed it — which matters, because the fun was gone.

## The bet

In 12 weeks: model internals + 10 years of systems reliability. That combination is rare,
and it's where the non-obvious opportunity actually shows up — the one I can't see today.
