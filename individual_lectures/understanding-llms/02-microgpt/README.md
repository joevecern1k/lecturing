# microgpt

A minimal, working GPT — the same kind of model that powers ChatGPT — implemented in about 200 lines of code. The goal is not speed or scale, but clarity: every part of the algorithm is visible and readable, with no framework magic hiding the details.

The original Python version was created by [Andrej Karpathy](https://karpathy.ai/microgpt.html). This folder contains ports to Rust and TypeScript as well, each with teaching-focused comments.

---

## What problem does a language model solve?

Imagine you are reading a sentence and the last word is covered up:

> "The cat sat on the ___"

You can guess "mat" or "floor" or "sofa" — words that fit the statistical patterns of English. A language model does exactly this, but for any kind of text: code, names, stories, conversations.

The insight behind GPT and similar models is that this single task — predicting the next word — turns out to be surprisingly general. A model that becomes very good at predicting the next word must, in the process, develop an implicit understanding of grammar, facts, tone, context, and even reasoning. It has no other choice: the only way to predict well is to understand well.

---

## What does this program actually do?

microgpt trains on a list of 32 000 first names (Emma, Olivia, Ava, …) and learns to generate new, plausible-sounding names that were never in the training data:

```
kamon, ann, karai, jaire, vialan, karia, yeran …
```

The names are not stored anywhere. The model has no lookup table. What it stores are **patterns** — statistical regularities about which letters tend to follow which other letters in a name. The generated names are the model's imagination drawing on those patterns.

---

## The three-phase process

### 1. Reading the data (dataset + tokenizer)

Before anything can be learned, the raw text must be converted to numbers. Neural networks operate on numbers, not characters. So every unique character in the dataset is assigned an integer:  `a=0`, `b=1`, `c=2`, …, `z=25`, and one special marker called BOS (Beginning of Sequence) gets id 26.

The name "emma" becomes `[26, 4, 12, 12, 0, 26]` — BOS at both ends to tell the model where names begin and end.

### 2. Learning (the training loop)

The model starts with thousands of random numbers called **parameters** (or weights). They encode nothing useful yet. Training is the process of nudging them, step by step, towards values that are actually useful.

Each training step works like this:

**Forward pass** — the model reads a name one character at a time and, at each position, makes a prediction: "what character is likely to come next?" This prediction is a probability distribution over all 27 possible tokens. The model starts off essentially guessing randomly.

**Measuring the mistake** — we compare the model's prediction to what actually came next and compute a number called the **loss**. A high loss means the model was surprised. A low loss means it predicted confidently and correctly.

**Backward pass** — using calculus (the chain rule), the program works out: for each of the thousands of parameters, "if I had nudged this number slightly higher, would the loss have gone up or down?" This answer is called the **gradient**.

**Update** — each parameter is nudged slightly in the direction that reduces the loss. The nudge is small and careful, using an algorithm called Adam that learns from past nudges to take smarter steps.

This cycle repeats 1 000 times. Each time, the loss drops a little. By the end, the model's random numbers have become a compact description of what names look like.

### 3. Generating (inference)

Once training is done, we can ask the model to imagine new names. We give it the BOS token — "start a new name" — and then ask it repeatedly: "what comes next?" We sample from the probability distribution it produces, feed that character back in as input, and repeat until it produces BOS again — "the name is done."

The result is a name the model invented, shaped by the patterns it absorbed from the real names it trained on.

---

## The architecture: how the model works internally

The model is a **Transformer**, a specific architecture invented by Google in 2017. Inside each layer are two alternating operations:

**Attention** — the communication step. Each character position is allowed to look back at all previous positions and decide which ones are relevant to predicting what comes next. In "emma", when the model is at the second `m`, it might learn to look back at the `e` (because vowels and consonants alternate in many names). Attention is the only place where information flows between different positions.

**MLP (feed-forward network)** — the computation step. After gathering context from other positions, each position processes that context independently. Two layers of simple arithmetic with a non-linear activation function in between.

These two operations alternate, with a shortcut connection (residual) that lets information — and gradients during training — skip over the block entirely. This makes the whole structure much more stable to train.

---

## Why does any of this work?

The short answer is: error correction at scale.

The model has thousands of adjustable numbers. The training loop measures how wrong it is and adjusts all of them slightly to be less wrong. Repeat this thousands of times across thousands of examples, and the parameters converge to values that capture the statistical structure of the data.

There is no explicit rule that says "names often have alternating consonants and vowels" or "names frequently end in -a or -on". The model discovers these patterns on its own, because encoding them makes its predictions better, and better predictions mean lower loss, and lower loss means those parameter values survive.

---

## What is the connection to ChatGPT?

ChatGPT is this same process, scaled up enormously:

| | microgpt | GPT-4 class model |
|---|---|---|
| Training data | 32 000 names | Trillions of words from the internet |
| Parameters | 4 192 numbers | ~100 billion numbers |
| Training time | ~1 minute | Months on thousands of GPUs |
| What it learns | name patterns | Language, facts, reasoning, tone… |

The core loop — predict the next token, measure surprise, adjust weights — is identical. Everything else is efficiency, scale, and post-training refinement (the part that turns a "document completer" into a "helpful assistant").

---

## Implementations in this folder

| Folder | Language | Notes |
|---|---|---|
| `python/` | Python 3 | Original; most readable; no dependencies |
| `rust/` | Rust | ~8× faster; zero-dependency; explicit memory |
| `typescript/` | TypeScript | Runs on Node.js; zero runtime dependencies |

`input.txt` (32 000 names, ~300 KB) is committed to the repository at this folder's root and shared by all three implementations. No download is needed.

All three produce the same output from the same random seed. Each implementation saves its trained weights to `microgpt_weights.json` inside its own subfolder; re-running after a successful training run skips training and goes straight to inference.

---

## Are LLMs actually deterministic? Yes — all the way down

Running all three implementations with the same random seed produces **bit-identical output**: the same weights after training, the same names at inference. This is not a coincidence or a lucky alignment. It is a direct consequence of what LLMs actually are.

### The model is a pure mathematical function

A transformer has no hidden state, no memory between calls, no randomness inside the forward pass. Given the same weights and the same input tokens, it computes the exact same output logits every single time. Stripped to its essence:

```
logits = f(tokens, weights)
```

`f` is a large composition of matrix multiplications, additions, and a handful of non-linear functions (softmax, ReLU). Deterministic arithmetic. Same inputs → same outputs. Always.

### Where the apparent randomness comes from

There is exactly one stochastic step in the whole pipeline, and it is not the model.

After the model produces logits, you roll a weighted die to pick the next token. That die roll — controlled by `temperature`, `top-p`, and a random seed — is the only source of variety. Replace it with greedy decoding (always pick the highest-probability token) and the output becomes completely deterministic end-to-end. OpenAI exposes a `seed` parameter in their API for exactly this reason.

### Training is also deterministic, in principle

Training is the same forward pass, repeated thousands of times, with gradients flowing back and weights nudged after each step. Pure math. The apparent unpredictability of training outcomes comes from three engineering choices, none of them fundamental:

- **Weight initialisation** — which random numbers you start with
- **Data order** — which examples the model sees first
- **GPU non-determinism** — parallel threads racing to sum floats; different execution orders produce slightly different rounding

Fix all three (as microgpt does, with a hand-rolled LCG and scalar arithmetic) and two training runs in different programming languages produce identical weights. The three implementations here demonstrate this: one seed, three languages, one result.

### Why this matters

The "intelligence" in an LLM is not magic. It is a very large but fully legible mathematical object — a compressed statistical description of its training data, encoded as floating-point numbers. The model does not think. It evaluates a function. The output feels creative because:

1. The learned distribution is genuinely rich — shaped by enormous amounts of human text
2. Sampling introduces variety
3. Human cognition is wired to perceive intent and meaning in structured output

But underneath: deterministic math, all the way down.

This is what makes microgpt valuable as a learning tool. The architecture that generates "kamon" and "darina" is structurally identical to the one behind ChatGPT. The difference is three orders of magnitude in parameter count and twelve orders of magnitude in training data — not a different kind of thing. Read the 200 lines, and you have read the algorithm.

---

## So if we understand it — why do we call it a black box?

This is the tension worth sitting with: we wrote every line, we understand every operation, and yet the model still surprises us. How?

**The mechanism is a white box. The behaviour is a black box. Both are true at the same time.**

At microgpt's size — 4 192 parameters trained on names — you could in principle inspect every weight and trace exactly why the model generated "kamon". At 100 billion parameters trained on the entire internet, that inspection is no longer feasible. The math is identical. The scale is not.

### Three things we do not understand, even though we wrote the code

**Why particular weights encode particular things.** After training, we know the weights work. We do not know which ones encode "Paris is the capital of France", which handle sarcasm, or which make the model refuse a harmful request. The knowledge is there — diffused and entangled across the entire weight matrix — but there is no row you can point to.

**Why scaling produces qualitative jumps.** At some threshold of size and data, models suddenly gain capabilities they did not have before — things they simply could not do at smaller scale. We call these emergent capabilities. We discovered them empirically. We cannot reliably predict which capabilities will emerge at which scale, or derive why the jump happens.

**Why it fails when it fails.** The model states wrong things confidently, hallucinates citations, misapplies reasoning. We can observe these failures but we cannot look at the weights and predict exactly when and where they will occur. The failure modes have structure — they are not random noise — but that structure is not yet well understood.

### The brain analogy

We understand how a neuron works — action potentials, synaptic weights. We could simulate one perfectly. But nobody can look at a connectome and read out a memory, predict a decision, or explain a personality. LLMs are the same thing, but man-made and therefore even more legible at the component level. The gap is not between knowing and not knowing the math. The gap is between "we can describe every computation" and "we can explain every behaviour that emerges from billions of them interacting."

There is an entire field — mechanistic interpretability, led largely by Anthropic — dedicated to reverse-engineering what trained networks are actually computing. Researchers have found structures like induction heads that implement in-context learning, and feature neurons that respond to specific concepts. Progress is real. A complete map does not exist yet.

Scale is what creates the gap. The math is a white box. The behaviour is a black box. Both remain true.
