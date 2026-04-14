# microgpt — Python

The original implementation by [@karpathy](https://karpathy.ai/microgpt.html). A complete GPT — dataset loading, tokenizer, autograd engine, transformer architecture, Adam optimizer, training loop, and inference — in a single file of pure Python with zero dependencies.

## How to run

```bash
cd python
python microgpt.py
```

No `pip install` needed. `input.txt` is included in the repository at `02-microgpt/input.txt` — no download required. Training takes about 1–2 minutes.

After training completes, `microgpt_weights.json` is written to the current directory. Re-running the script detects this file and skips training, going straight to inference.

## What the file contains

The script is structured as a linear narrative — read it top to bottom:

| Section | What it does |
|---|---|
| **Dataset** | Downloads ~32 000 first names; each name is one "document" |
| **Tokenizer** | Assigns an integer to each unique character (a–z = 0–25, BOS = 26) |
| **`Value` class** | Scalar autograd engine — records operations and runs backpropagation |
| **Parameters** | Initialises all weight matrices with small Gaussian noise |
| **`linear` / `softmax` / `rmsnorm`** | The three primitive building blocks of the transformer |
| **`gpt` function** | One forward pass: embeddings → attention → MLP → logits |
| **Training loop** | Forward → backward → Adam update, 1 000 times |
| **Inference** | Sample new names from the trained model using temperature |

## Key concepts illustrated

**Autograd from scratch.** The `Value` class is the heart of the file. Every arithmetic operation (`+`, `*`, `log`, `exp`, `relu`) creates a new `Value` that remembers its inputs and its local derivative. Calling `.backward()` on the loss node walks the graph in reverse topological order and fills in `.grad` for every node via the chain rule. This is exactly what PyTorch's `loss.backward()` does — just on scalars instead of tensors.

**Why the KV cache appears during training.** Production code hides the key-value cache inside a vectorised attention kernel. Here, because we process one token at a time, we build it explicitly. The cached tensors are live nodes in the computation graph, so gradients flow through them normally.

**Cross-entropy loss.** At each position the model outputs 27 scores (logits). Softmax turns them into probabilities. The loss is `-log(P(correct next token))`. When the model is randomly guessing, loss ≈ log(27) ≈ 3.3. After 1 000 steps it reaches about 2.4.

**Adam.** Plain gradient descent would move each parameter by `lr * grad`. Adam is smarter: it maintains a running average of the gradient (momentum, `m`) and a running average of the squared gradient (adaptive scale, `v`). This lets it take bigger steps when the gradient is consistently pointing one way, and smaller steps when it is noisy.

## Tweaks to try

- Increase `num_steps` to 5 000 for noticeably better names.
- Increase `n_embd = 32` and `n_layer = 2` for a bigger model.
- Replace `input.txt` with any newline-separated list of short strings.
- Change `temperature` at inference time: `0.1` for very safe names, `1.5` for chaotic ones.
