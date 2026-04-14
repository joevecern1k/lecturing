# Module 01 — The Magic Moment: One-shot Prompt

## What the code does

```bash
npx tsx ask.ts "Write about molecular biology in the style of Terry Pratchett as a long poem"
```

Twenty-two lines of TypeScript. You press enter. A few seconds later — something that would have seemed like witchcraft in 2015 appears in your terminal.

But what actually happened?

---

## What happens when you hit send

### 1. The HTTP request

Your code calls `client.chat.completions.create(...)`. Under the hood, the OpenAI SDK fires an **HTTPS POST** request to:

```
POST https://api.openai.com/v1/chat/completions
Authorization: Bearer sk-...
Content-Type: application/json

{
  "model": "gpt-4o",
  "messages": [{ "role": "user", "content": "your prompt" }]
}
```

It's a plain web request — the same thing your browser does when you load a page. There is no magic in the wire. The magic is in what OpenAI's servers do with it.

---

### 2. Authentication and load balancing

The request lands on OpenAI's API gateway. It:

- Validates your API key
- Checks your rate limits and quota
- Routes the request to the appropriate inference cluster (OpenAI runs datacenters across multiple regions)

Then the request reaches the **router** — and this is where it gets interesting.

---

### 3. The Router — GPT-5's traffic controller

Modern OpenAI models are not a single monolithic model. GPT-5 (released August 2025) introduced a publicly acknowledged **unified routing system**: a real-time dispatcher that decides, in milliseconds, which underlying model should handle your request.

There are three core components:

| Component | Role |
|---|---|
| `gpt-5-main` | Fast, efficient model — handles ~80% of queries |
| `gpt-5-thinking` | Deep reasoning engine — activated for complex tasks |
| **The Router** | Analyzes your prompt and picks which one to use |

The router evaluates:

- **Complexity** — is this a simple factual question or a multi-step reasoning problem?
- **Conversational context** — what's the history of the conversation so far?
- **Tool needs** — does this require web browsing, code execution, etc.?
- **Explicit intent** — phrases like *"think hard about this"* are a direct signal to the router

This routing happens transparently. You never see it. You just get the best answer for the query, delivered in the most efficient way.

The router is also **continuously trained** — it learns from real usage signals: which model users preferred, where outputs were incorrect, and explicit user feedback.

---

### 4. Mixture of Experts (MoE)

One level deeper: even within a single model like `gpt-5-main`, the architecture is not monolithic. It almost certainly uses **Mixture of Experts (MoE)**.

**The old way — dense models:**
Every query activates the entire neural network. Every parameter fires, regardless of what the task is. Computing "what is 2+2?" and "analyze the geopolitical implications of the 2025 trade war" costs the same compute. This is wildly inefficient.

**The MoE way:**
The model is split into many smaller **expert networks** — each specialised in different patterns (reasoning, code, language translation, creative writing…). A **gating network** (another small neural net) looks at your input and decides which experts to activate.

Only a small fraction of the total parameters fire for any given request. This is called **sparse activation**.

Benefits:
- You can have a model with trillions of parameters without paying trillions in compute per request
- Specialised experts outperform generalists on their domains
- Dramatically lower cost per query (GPT-5 was reportedly ~100x cheaper than comparable alternatives at launch)

Google's Gemini, Mistral's Mixtral, and GPT-4 all use MoE. It is the dominant architecture for frontier models today.

---

### 5. Tokenization — your text becomes numbers

Before the model sees your prompt, it goes through **tokenization**.

LLMs do not read text. They read numbers.

A tokenizer (OpenAI uses a variant of **Byte-Pair Encoding / BPE**) splits your text into tokens — subword chunks:

```
"unhappiness" → ["un", "happiness"]  (2 tokens)
"molecular"   → ["mol", "ecular"]    (2 tokens)
"the"         → ["the"]              (1 token)
```

Each token is mapped to an integer ID from a vocabulary of 50,000–128,000 tokens. Your prompt becomes a sequence of integers — say, `[1234, 567, 890, ...]`.

**Why tokens and not words?**
- Handles any language, code, emojis, made-up words
- More efficient than character-by-character
- Consistent vocabulary size

**Practical implications:**
- You pay per token, not per word
- Context limits (e.g. 128K tokens for GPT-4o) are measured in tokens
- ~1 token ≈ 4 characters ≈ 0.75 words in English

---

### 6. Embeddings — numbers become meaning

Each token ID gets converted into a **high-dimensional vector** — an embedding. A real embedding in GPT-4 class models has thousands of dimensions.

These vectors encode **semantic meaning**. Tokens with similar meanings end up with similar vectors. "King" and "queen" are close in embedding space. "Cat" and "automobile" are far apart.

The model also adds **positional encodings** — additional numbers that tell the model where in the sequence each token sits. Transformers process all tokens in parallel, so without this, the model would have no sense of order.

---

### 7. The Transformer — a deep dive

Your sequence of vectors passes through a stack of **transformer layers**. These are the actual neural networks doing the work.

Before going further: **layers and attention heads are not the same thing.** This confuses almost everyone. Let's be precise.

---

#### 7a. What is a transformer layer?

A transformer layer is a **block of computation** that takes in a sequence of vectors (one per token) and outputs a new sequence of vectors of the same shape — but richer, more contextually aware.

Each layer has two sub-components:

```
Input
  ↓
[Layer Norm]
  ↓
[Multi-Head Self-Attention]  ← heads live here
  ↓
[Residual connection: add input back in]
  ↓
[Layer Norm]
  ↓
[Feed-Forward Network (FFN)]
  ↓
[Residual connection: add input back in]
  ↓
Output (same shape as input)
```

These layers are **stacked**. The output of layer 1 is the input to layer 2, and so on.

**Concrete numbers from real models:**

| Model | Layers | d_model | Attention heads | Head dim | FFN dim | Parameters |
|---|---|---|---|---|---|---|
| GPT-2 Small | 12 | 768 | 12 | 64 | 3,072 | 117M |
| GPT-2 XL | 48 | 1,600 | 25 | 64 | 6,400 | 1.5B |
| GPT-3 | 96 | 12,288 | 96 | 128 | 49,152 | 175B |
| LLaMA-7B | 32 | 4,096 | 32 | 128 | 11,008 | 7B |
| LLaMA-70B | 80 | 8,192 | 64 | 128 | 28,672 | 70B |
| GPT-4 (leaked est.) | 120 | — | — | — | — | ~1.8T (MoE) |

GPT-3 has **96 layers**. Each layer sees the output of the previous one. Early layers build surface representations (character patterns, syntax), later layers build abstract reasoning (intent, coreference, multi-step logic).

---

#### 7b. Layers are neural networks — yes, literally

The transformer layer is composed of two distinct neural networks, both fully standard:

**1. The attention sub-network**

This is a set of learned **linear projections** (matrix multiplications with trained weights). No activation function in the core attention path — just matrix multiplications and a softmax. It is a neural network in the sense that its weights are learned during training, but it has no hidden layers or non-linearities of its own.

**2. The feed-forward sub-network (FFN)**

This is a classic **two-layer neural network** with a non-linearity in the middle:

```
FFN(x) = activation( x · W1 + b1 ) · W2 + b2
```

Where:
- `W1` projects from `d_model` up to `d_ff` (typically 4× wider — 49,152 in GPT-3)
- An activation function is applied (ReLU historically, now usually SwiGLU/GELU)
- `W2` projects back down to `d_model`

This is the "expand and contract" shape — the model expands each token's representation into a much higher-dimensional space, applies non-linearity, then compresses it back. This expansion is where the model's capacity to represent complex, non-linear relationships lives.

**Why is the FFN so big?**

The FFN accounts for roughly **two-thirds of a transformer's parameters**. Research has shown that the FFN layers act as a kind of **key-value memory store** — the first weight matrix (`W1`) acts like keys that pattern-match against the input, and the second matrix (`W2`) acts like values that retrieve associated information. Lower FFN layers store surface patterns; upper layers store semantic knowledge and factual associations.

In plain terms: factual knowledge ("the capital of France is Paris") is largely encoded in the FFN weights. Reasoning and context-sensitivity happens in attention. They work together.

---

#### 7c. Self-attention — what actually happens

Self-attention lets every token look at every other token and decide what to focus on.

For each token vector `x`, three linear projections are learned:

```
Q = x · W_Q    (Query  — "what am I looking for?")
K = x · W_K    (Key    — "what do I contain?")
V = x · W_V    (Value  — "what information do I provide?")
```

To compute how much token A should attend to token B:

```
attention_score(A, B) = softmax( Q_A · K_B^T / √d_head )
```

Then the output for token A is the weighted sum of all Value vectors:

```
output_A = Σ attention_score(A, B) · V_B   (for all B in sequence)
```

The division by `√d_head` (square root of head dimension) prevents the dot products from getting too large and pushing softmax into near-zero gradients.

The result: each token's output vector is a **blend of all other tokens**, weighted by how relevant each one is. "The trophy wouldn't fit in the suitcase because **it** was too big" — attention is the mechanism that resolves what "it" refers to, by attending heavily from "it" toward "trophy."

---

#### 7d. Attention heads — not layers

**Layers and heads are two different dimensions of the architecture.**

- A **layer** is a full processing block (attention + FFN). You stack them vertically.
- **Heads** are parallel attention operations running *inside a single layer's attention sub-block*.

In a model with `n_heads = 96` (like GPT-3), the attention sub-block of each layer runs **96 attention operations in parallel**, each with its own independent Q, K, V weight matrices. The head dimension is `d_model / n_heads = 12288 / 96 = 128` per head.

Each head operates on a lower-dimensional slice of the full embedding. They all run at the same time on the same input. Their outputs are concatenated and projected back to `d_model`.

```
MultiHead(x) = concat(head_1(x), head_2(x), ..., head_96(x)) · W_O
```

**Why multiple heads?**

A single attention operation can only ask one "question" at a time — e.g., "which token is grammatically related to mine?" Multiple heads ask different questions simultaneously:

- Head 1 might track grammatical subject-verb agreement
- Head 2 might track coreference ("it" → "trophy")
- Head 3 might attend to the previous sentence for context
- Head 4 might look for negation words that flip meaning
- Head 5 might attend heavily to the start of the sequence (so-called "attention sinks")

Importantly: **we don't program this**. These patterns emerge from training. The model discovers that allocating different heads to different relational patterns leads to better predictions.

In practice, interpretability research shows most heads are **polysemantic** — a single head handles multiple unrelated patterns. At least 90% of heads in GPT-2 have multiple roles. This is called **superposition**: the model packs more concepts into its parameters than it has dimensions, using near-orthogonal directions in high-dimensional space.

---

#### 7e. Residual connections — why deep models train at all

After each sub-block (attention and FFN), the input is **added back** to the output:

```
h = x + Attention(LayerNorm(x))
y = h + FFN(LayerNorm(h))
```

This is a **residual connection** (skip connection). Without it, gradients vanish as they travel backward through 96 layers during training — the signal becomes too small to update early layers usefully.

With residual connections, there is always a direct path from input to output. The model learns *corrections* rather than full transformations at each step. You can think of each layer as saying: "take what you had, and adjust it slightly in these directions."

---

#### 7f. Layer normalisation — keeping vectors well-behaved

Before each sub-block, **Layer Norm** is applied. It rescales and recentres the vector values so their distribution doesn't drift wildly as they pass through 96 layers. Without this, the numbers would either explode or vanish — both of which make training unstable.

---

#### 7g. What the stack of layers actually builds

Putting it together: a forward pass through 96 layers is 96 rounds of:

1. Every token attends to every other token (96 parallel heads per layer)
2. Each token's vector is updated based on what it attended to
3. Each vector is then transformed through a two-layer neural network (FFN)
4. Residual connections carry the original signal forward
5. Layer norms keep everything numerically stable

Early layers (1–20): surface patterns — character n-grams, common phrases, part-of-speech
Middle layers (20–60): syntax, named entities, coreference resolution
Late layers (60–96): semantics, reasoning, task-specific behaviour, factual retrieval

By the time your prompt reaches the final layer, each token's vector contains information from the entire context — transformed by 96 rounds of cross-token attention and non-linear projection. That final representation is what gets used to predict the next token.

---

### 8. The KV Cache — not recomputing what it already knows

During generation, the model processes your prompt once (the **prefill phase**) — computing K and V tensors for every token and storing them in the **KV Cache** in GPU memory.

When generating the response, each new token only needs to compute a new **Q** vector and look up the cached K and V. The model does not re-read your entire prompt for every single token it generates.

This is critical for performance. Without it, generating a 500-token response from a 2000-token prompt would mean 500 full forward passes over 2000 tokens each.

---

### 9. Token generation — the autoregressive loop

At the end of the final transformer layer, the model produces a **probability distribution** over its entire vocabulary (~50,000–128,000 tokens).

```
"Write about molecular biology in the style of..." → P("Terry"=0.32, "the"=0.18, "a"=0.12, ...)
```

The model picks the next token (using temperature and sampling settings to control randomness), appends it to the sequence, and repeats.

This is the autoregressive loop:

```
prompt → token 1 → token 1+2 → token 1+2+3 → ...
```

The model has no idea what the full response will be before it starts. It is predicting one token at a time, each token conditioning the next. There is no planning ahead — just an extraordinarily well-trained next-token predictor.

This is also why LLMs can "run off" or "hallucinate" — once they commit to a direction, each subsequent token is conditioned on previous (potentially wrong) tokens.

---

### 10. The response comes back

Generated tokens are **detokenized** back into text and streamed (or batched) back over HTTPS to your code. The SDK deserializes the JSON response, and `response.choices[0].message.content` contains the text your terminal prints.

From the outside: you typed a sentence, you got a poem. Twenty-two lines of code.

From the inside: HTTP → auth → router → MoE gating → tokenization → embeddings → 96 transformer layers of self-attention → KV cache → autoregressive token generation → detokenization → HTTP response.

---

## The "improved autocomplete" framing

The cleanest mental model for what you just witnessed:

> An LLM is an **extremely sophisticated autocomplete** — trained on most of human text ever written, that has learned to complete sequences in ways that are coherent, factual (mostly), creative, and contextually appropriate.

It is not thinking. It is not planning. It is not reasoning in the way humans reason.

It is a statistical pattern machine of almost incomprehensible scale — and it turns out that at sufficient scale, this is enough to produce outputs that look indistinguishable from thought.

That is the magic. And now you understand the trick.

---

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — the original transformer paper (2017)
- [Andrej Karpathy — MicroGPT](https://karpathy.github.io/2026/02/12/microgpt/) — building a minimal GPT from scratch
- [Let's build GPT (Karpathy, YouTube)](https://www.youtube.com/watch?v=kCc8FmEb1nY) — the best ~2h intro to how it actually works
- [OpenAI Tokenizer](https://platform.openai.com/tokenizer) — see your text become tokens in real time
- [Transformer Feed-Forward Layers Are Key-Value Memories](https://anthology.aclweb.org/2021.emnlp-main.446/) — the paper that showed FFNs are factual memory stores
- [Transformer Architecture Hyperparameters (interactive)](https://mbrenndoerfer.com/writing/transformer-architecture-hyperparameters-design-guide) — depth, width, heads, FFN — the full design guide with math
