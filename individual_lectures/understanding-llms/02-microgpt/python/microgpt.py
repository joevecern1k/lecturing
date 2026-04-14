"""
The most atomic way to train and run inference for a GPT in pure, dependency-free Python.
This file is the complete algorithm.
Everything else is just efficiency.

@karpathy
"""

# ─── Imports ─────────────────────────────────────────────────────────────────
# Nothing beyond the standard library. This is intentional: we want to see
# every piece of the algorithm, not hide it behind a framework.

import os       # os.path.exists
import json     # json.dump, json.load
import math     # math.log, math.exp
import random   # random.seed, random.choices, random.gauss, random.shuffle
random.seed(42) # Fix the seed so every run produces the same results (reproducibility)

# ─── Dataset ──────────────────────────────────────────────────────────────────
# A "dataset" is just a list of strings (documents). Here each document is a
# single name: "emma", "olivia", etc. For ChatGPT, each document would be a
# web page. The algorithm is identical regardless of the document content.

# Let there be a Dataset `docs`: list[str] of documents (e.g. a list of names)
input_path = os.path.join(os.path.dirname(__file__), '..', 'input.txt')
docs = [line.strip() for line in open(input_path) if line.strip()]
random.shuffle(docs)  # Shuffle so the model doesn't see names in alphabetical order every time
print(f"num docs: {len(docs)}")

# ─── Tokenizer ────────────────────────────────────────────────────────────────
# Neural networks work with numbers, not text. A tokenizer converts characters
# to integers (token ids) and back.
#
# We use the simplest possible tokenizer: one integer per unique character.
# Production models (like GPT-4) use subword tokenizers (BPE) where common
# words become single tokens, but the principle is the same.
#
# We also define one special token: BOS (Beginning of Sequence). It marks the
# boundary between names, telling the model "a new name starts here" and
# "this name is done". During training: [BOS, e, m, m, a, BOS].

# Let there be a Tokenizer to translate strings to sequences of integers ("tokens") and back
uchars = sorted(set(''.join(docs))) # unique characters → token ids 0..n-1
BOS = len(uchars)                   # BOS gets the next id after all real characters
vocab_size = len(uchars) + 1        # total vocabulary size (+1 for BOS)
print(f"vocab size: {vocab_size}")

# ─── Autograd ─────────────────────────────────────────────────────────────────
# To train a neural network we need to know: "if I tweak parameter X by a tiny
# amount, does the error go up or down?" This is the gradient.
#
# Instead of computing gradients by hand (which is error-prone), we build a
# computation graph automatically. Every Value node records:
#   - its current numeric value (.data)
#   - how much the final loss changes if we nudge this value (.grad)
#   - which nodes it was computed from (_children) and the local rate-of-change
#     for each child (_local_grads)
#
# The chain rule from calculus lets us combine local rates-of-change to get
# the global influence of any parameter on the final loss. That's backprop.

# Let there be Autograd to recursively apply the chain rule through a computation graph
class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads') # Python optimization for memory usage

    def __init__(self, data, children=(), local_grads=()):
        self.data = data                # scalar value of this node calculated during forward pass
        self.grad = 0                   # derivative of the loss w.r.t. this node, calculated in backward pass
        self._children = children       # children of this node in the computation graph
        self._local_grads = local_grads # local derivative of this node w.r.t. its children

    # Each operation records its inputs and how to differentiate through itself.
    # The local gradient for addition is always 1 for both inputs: d(a+b)/da = 1.
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    # For multiplication: d(a*b)/da = b, d(a*b)/db = a  (swap the operands)
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    # d(a^n)/da = n * a^(n-1)  — standard power rule
    def __pow__(self, other): return Value(self.data**other, (self,), (other * self.data**(other-1),))
    # d(ln a)/da = 1/a
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    # d(e^a)/da = e^a  (the exponential is its own derivative)
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    # ReLU gradient: 1 if input was positive, 0 if input was negative (dead neuron)
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        # Step 1: sort all nodes so that parents always come after children
        # (topological order). This guarantees we process nodes in the right
        # sequence during the backward pass.
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        # Step 2: the loss node's gradient with respect to itself is trivially 1
        # (d(loss)/d(loss) = 1). This seeds the backprop.
        self.grad = 1

        # Step 3: walk backwards, applying chain rule at each node.
        # child.grad += local_grad * parent.grad  (chain rule: multiply rates)
        # The += is critical: a node used in multiple places accumulates
        # gradients from all those paths (multivariable chain rule).
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# ─── Parameters ───────────────────────────────────────────────────────────────
# Parameters are the "knowledge" of the model — a large collection of floating-
# point numbers that start random and get nudged towards useful values during
# training. The set of all parameters is called the "state dict" (borrowing
# PyTorch's naming convention).
#
# Architecture shape:
#   wte      (vocab_size × n_embd): token embedding table
#   wpe      (block_size × n_embd): position embedding table
#   attn_wq/k/v/o: query, key, value, output projections for attention
#   mlp_fc1/fc2:   two-layer feed-forward network inside each transformer block
#   lm_head  (vocab_size × n_embd): final projection to vocabulary logits

# Initialize the parameters, to store the knowledge of the model
n_layer = 1     # depth of the transformer neural network (number of layers)
n_embd = 16     # width of the network (embedding dimension)
block_size = 16 # maximum context length of the attention window (note: the longest name is 15 characters)
n_head = 4      # number of attention heads
head_dim = n_embd // n_head # derived dimension of each head

# Small random initialisation (std=0.08) avoids vanishing/exploding gradients at the start.
# If weights start too large, activations saturate; too small, and gradients vanish.
matrix = lambda nout, nin, std=0.08: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]
state_dict = {'wte': matrix(vocab_size, n_embd), 'wpe': matrix(block_size, n_embd), 'lm_head': matrix(vocab_size, n_embd)}
for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc1'] = matrix(4 * n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4 * n_embd)
params = [p for mat in state_dict.values() for row in mat for p in row] # flatten params into a single list[Value]
print(f"num params: {len(params)}")

# ─── Model architecture ───────────────────────────────────────────────────────
# Three building blocks, then the GPT function that assembles them.

# Define the model architecture: a function mapping tokens and parameters to logits over what comes next
# Follow GPT-2, blessed among the GPTs, with minor differences: layernorm -> rmsnorm, no biases, GeLU -> ReLU

def linear(x, w):
    # Matrix-vector multiply: for each output neuron (row of w), compute the
    # dot product with x. This is the fundamental learned transformation.
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    # Convert raw scores (logits) into a valid probability distribution.
    # Subtracting max_val before exp() is a numerical stability trick:
    # it prevents overflow without changing the result (e^(x-c) / sum(e^(y-c)) = e^x / sum(e^y)).
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    # Normalise the vector so its root-mean-square equals ~1.
    # This keeps activations from growing unboundedly as they pass through layers,
    # which makes training more stable. A simpler version of LayerNorm.
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5  # 1e-5 epsilon avoids division by zero
    return [xi * scale for xi in x]

def gpt(token_id, pos_id, keys, values):
    # ── Embeddings ──────────────────────────────────────────────────────────
    # The model can't process raw integers — it needs continuous vectors.
    # We look up a learned vector for the token (wte) and a learned vector
    # for its position in the sequence (wpe), then add them together.
    # This gives the model: "what character is this, and where is it?"
    tok_emb = state_dict['wte'][token_id] # token embedding
    pos_emb = state_dict['wpe'][pos_id] # position embedding
    x = [t + p for t, p in zip(tok_emb, pos_emb)] # joint token and position embedding
    x = rmsnorm(x) # note: not redundant due to backward pass via the residual connection

    for li in range(n_layer):
        # ── Attention block ─────────────────────────────────────────────────
        # Attention is the communication mechanism: each token can look back at
        # all previous tokens and decide which ones are relevant to it right now.
        #
        # Three projections per token:
        #   Q (query):  "what am I looking for?"
        #   K (key):    "what do I contain?"
        #   V (value):  "what do I offer if selected?"
        #
        # We use the KV cache to store keys and values from all past positions.
        # At each new position, we compute attention scores (Q·K / sqrt(d)),
        # turn them into weights with softmax, then take a weighted sum of values.
        # This is the ONLY place a token can "see" earlier tokens.
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, state_dict[f'layer{li}.attn_wq'])
        k = linear(x, state_dict[f'layer{li}.attn_wk'])
        v = linear(x, state_dict[f'layer{li}.attn_wv'])
        keys[li].append(k)    # cache key for this position
        values[li].append(v)  # cache value for this position
        x_attn = []
        for h in range(n_head):
            # Multi-head attention: split the embedding into n_head independent
            # "subspaces". Each head can specialise in a different kind of
            # relationship (e.g., one head notices vowels, another notices
            # consonant pairs). Their outputs are concatenated at the end.
            hs = h * head_dim
            q_h = q[hs:hs+head_dim]
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]
            # Divide by sqrt(head_dim) to prevent dot products from growing so
            # large that softmax saturates (all weight on one token → vanishing grad)
            attn_logits = [sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5 for t in range(len(k_h))]
            attn_weights = softmax(attn_logits)
            head_out = [sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h))) for j in range(head_dim)]
            x_attn.extend(head_out)
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        # Residual connection: add the block's output to its input.
        # This lets gradients flow directly to early layers, enabling deeper models.
        x = [a + b for a, b in zip(x, x_residual)]

        # ── MLP block ───────────────────────────────────────────────────────
        # After the attention block has gathered context from other tokens,
        # the MLP block "thinks" about that context at a single position.
        # It's a two-layer network: expand to 4× width, apply ReLU, compress back.
        # The expansion gives the model capacity to represent complex patterns.
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])
        x = [xi.relu() for xi in x]     # ReLU introduces non-linearity; without it the whole model is just linear algebra
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]  # residual connection again

    # ── Output projection ───────────────────────────────────────────────────
    # Project the final hidden state to vocab_size scores (logits).
    # Higher score = model thinks that token is more likely to come next.
    logits = linear(x, state_dict['lm_head'])
    return logits

# ─── Optimizer setup ──────────────────────────────────────────────────────────
# Adam is a smarter version of plain gradient descent. It keeps a running
# average of past gradients (momentum, m) and past squared gradients
# (adaptive scaling, v). This lets it move faster on shallow slopes and
# slower on steep ones, adapting the effective learning rate per parameter.

# Let there be Adam, the blessed optimizer and its buffers
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
m = [0.0] * len(params) # first moment buffer  (exponential moving average of gradients)
v = [0.0] * len(params) # second moment buffer (exponential moving average of squared gradients)

# ─── Weights persistence ──────────────────────────────────────────────────────
# If we already trained once, load the saved weights and skip training.
# This lets us re-run the script to just do inference without re-training.

# Load saved weights if available; skip training if found
weights_path = 'microgpt_weights.json'
if os.path.exists(weights_path):
    with open(weights_path) as f:
        saved = json.load(f)
    for p, val in zip(params, saved):
        p.data = val
    print(f"loaded {len(params)} params from {weights_path}, skipping training")
else:
    # ─── Training loop ────────────────────────────────────────────────────────
    # The core learning algorithm in four steps, repeated for every training example:
    #   1. Forward pass: run the model, build the computation graph, compute loss
    #   2. Backward pass: propagate gradients from loss back to every parameter
    #   3. Optimizer step: nudge each parameter in the direction that lowers loss
    #   4. Zero gradients: reset .grad so they don't accumulate across steps

    # Repeat in sequence
    num_steps = 1000 # number of training steps
    for step in range(num_steps):

        # ── Tokenise the document ────────────────────────────────────────────
        # Wrap the name with BOS on both sides. The first BOS teaches the model
        # "a name starts now"; the last BOS teaches "the name just ended".
        doc = docs[step % len(docs)]
        tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
        n = min(block_size, len(tokens) - 1)

        # ── Forward pass ─────────────────────────────────────────────────────
        # Process one token at a time, building the KV cache as we go.
        # At each position, the model predicts what comes next.
        # Cross-entropy loss = -log(probability assigned to the correct next token).
        # Perfect prediction → loss ≈ 0. Total confusion → loss ≈ log(vocab_size) ≈ 3.3
        keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
        losses = []
        for pos_id in range(n):
            token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
            logits = gpt(token_id, pos_id, keys, values)
            probs = softmax(logits)
            loss_t = -probs[target_id].log()  # cross-entropy loss for this position
            losses.append(loss_t)
        loss = (1 / n) * sum(losses) # final average loss over the document sequence. May yours be low.

        # ── Backward pass ────────────────────────────────────────────────────
        # One call traverses the entire computation graph and fills in .grad
        # for every Value node — including all parameters in state_dict.
        loss.backward()

        # ── Adam update ──────────────────────────────────────────────────────
        # lr_t decays linearly: we take bigger steps early (when far from optimum)
        # and smaller steps late (when fine-tuning near convergence).
        lr_t = learning_rate * (1 - step / num_steps) # linear learning rate decay
        for i, p in enumerate(params):
            # m: exponential moving average of the gradient (momentum)
            m[i] = beta1 * m[i] + (1 - beta1) * p.grad
            # v: exponential moving average of the squared gradient (adaptive scale)
            v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2
            # Bias correction: m and v are initialised to 0, so early estimates are
            # biased towards zero. Dividing by (1 - beta^t) corrects for this.
            m_hat = m[i] / (1 - beta1 ** (step + 1))
            v_hat = v[i] / (1 - beta2 ** (step + 1))
            # The actual update: step in the direction of -gradient, scaled by
            # how reliable the gradient signal is (v_hat keeps the step size in check)
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
            p.grad = 0  # zero gradient for next step

        print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f}", end='\r')

    print() # newline after training progress

    # Save the trained weights so we can reload them without re-training
    with open(weights_path, 'w') as f:
        json.dump([p.data for p in params], f)
    print(f"saved {len(params)} params to {weights_path}")


# ─── Inference ────────────────────────────────────────────────────────────────
# Training is over; the parameters now encode the statistical patterns of names.
# We generate new names by starting with BOS and repeatedly asking the model:
# "given everything so far, what token is likely to come next?"
# We sample from that probability distribution (rather than always picking the
# top token) so the outputs are diverse, not always the same.
#
# Temperature controls randomness:
#   < 1.0 → sharper distribution → more predictable, conservative outputs
#   = 1.0 → sample directly from the model's learned distribution
#   > 1.0 → flatter distribution → more creative but potentially nonsensical

# Inference: may the model babble back to us
temperature = 0.5 # in (0, 1], control the "creativity" of generated text, low to high
print("\n--- inference (new, hallucinated names) ---")
for sample_idx in range(20):
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    token_id = BOS  # seed the generation with BOS: "start a new name"
    sample = []
    for pos_id in range(block_size):
        logits = gpt(token_id, pos_id, keys, values)
        # Divide logits by temperature before softmax to sharpen or flatten probabilities
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:  # BOS appearing as output means "end of name"
            break
        sample.append(uchars[token_id])
    print(f"sample {sample_idx+1:2d}: {''.join(sample)}")
