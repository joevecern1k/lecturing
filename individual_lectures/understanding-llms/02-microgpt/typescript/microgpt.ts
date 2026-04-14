/**
 * microgpt — pure TypeScript, zero runtime dependencies
 * Trains and inferences a tiny GPT on a list of names.
 * Same algorithm as the Python/Rust originals by @karpathy.
 *
 * Run:  npm install && npm run build && npm start
 *
 * This is a faithful port of the Python version. TypeScript-specific choices
 * are explained in comments where they differ from the Python approach.
 */

import * as fs from "fs";
import * as path from "path";

// ─── Hyper-parameters ────────────────────────────────────────────────────────
// These numbers define the shape and capacity of the model.
// All three implementations use the same values so results are comparable.

const N_LAYER     = 1;    // how many transformer blocks to stack
const N_EMBD      = 16;   // size of each token's representation vector
const N_HEAD      = 4;    // number of parallel attention heads (N_EMBD must be divisible by this)
const BLOCK_SIZE  = 16;   // maximum sequence length the attention window covers
const HEAD_DIM    = N_EMBD / N_HEAD;  // each head operates in this many dimensions
const NUM_STEPS   = 1000; // training iterations (one document per step)
const LR          = 0.01; // base learning rate for Adam
const BETA1       = 0.85; // Adam: how much the gradient's direction is smoothed over time
const BETA2       = 0.99; // Adam: how much the gradient's magnitude is smoothed over time
const EPS_ADAM    = 1e-8; // prevents division by zero in Adam's denominator
const TEMPERATURE = 0.5;  // inference: lower = safer names, higher = wilder names
const WEIGHTS_PATH = "microgpt_weights.json";
// input.txt is committed to the repo at 02-microgpt/input.txt.
// __dirname at runtime is typescript/dist/, so ../../ resolves to 02-microgpt/.
const INPUT_PATH   = path.join(__dirname, "..", "..", "input.txt");

// ─── Autograd tape ───────────────────────────────────────────────────────────
// We need to know, for every parameter: "if I nudge this number, does the
// loss go up or down, and by how much?" That's the gradient.
//
// To compute gradients automatically we build a computation graph: every
// arithmetic operation records its inputs and its local derivative.
// After the forward pass, one call to backward() applies the chain rule
// backwards through the entire graph and fills in .grad for every node.
//
// TypeScript/JavaScript-specific choice: we use a flat array of Node objects
// (an "arena") instead of object references. Node indices (number) are passed
// around instead of object handles. This avoids GC pressure in the tight loop
// and lets us "free" temporary nodes cheaply by shrinking the array.

interface Node {
  data: number;       // current numeric value (computed during forward pass)
  grad: number;       // d(loss)/d(this node), computed during backward pass
  children: number[]; // indices of nodes this one was computed from
  localGrads: number[]; // d(this node)/d(children[i]) — local chain-rule factors
}

class Tape {
  nodes: Node[] = [];

  /// Create a leaf node. Parameters and constants are always leaves —
  /// they have no children and receive gradients from their consumers.
  val(data: number): number {
    this.nodes.push({ data, grad: 0, children: [], localGrads: [] });
    return this.nodes.length - 1;
  }

  private op(data: number, children: number[], localGrads: number[]): number {
    this.nodes.push({ data, grad: 0, children, localGrads });
    return this.nodes.length - 1;
  }

  // d(a+b)/da = 1, d(a+b)/db = 1
  add(a: number, b: number): number {
    return this.op(this.nodes[a].data + this.nodes[b].data, [a, b], [1, 1]);
  }

  // d(a*b)/da = b, d(a*b)/db = a  — note: we swap the operands for the local grads
  mul(a: number, b: number): number {
    const da = this.nodes[a].data, db = this.nodes[b].data;
    return this.op(da * db, [a, b], [db, da]);
  }

  /// Multiply by a plain number (constant, not a node).
  scale(a: number, s: number): number {
    return this.op(this.nodes[a].data * s, [a], [s]);
  }

  // d(a^n)/da = n * a^(n-1)
  pow(a: number, exp: number): number {
    const da = this.nodes[a].data;
    return this.op(Math.pow(da, exp), [a], [exp * Math.pow(da, exp - 1)]);
  }

  // d(ln a)/da = 1/a
  ln(a: number): number {
    const da = this.nodes[a].data;
    return this.op(Math.log(da), [a], [1 / da]);
  }

  // d(e^a)/da = e^a  (the exponential function is its own derivative)
  expNode(a: number): number {
    const ea = Math.exp(this.nodes[a].data);
    return this.op(ea, [a], [ea]);
  }

  // ReLU: pass positive values, kill negatives.
  // Gradient: 1 if input was positive, 0 otherwise ("dead neuron").
  relu(a: number): number {
    const da = this.nodes[a].data;
    return this.op(Math.max(0, da), [a], [da > 0 ? 1 : 0]);
  }

  /// Chain-add a list of nodes into one sum.
  sumNodes(ids: number[]): number {
    let acc = ids[0];
    for (let i = 1; i < ids.length; i++) acc = this.add(acc, ids[i]);
    return acc;
  }

  /**
   * Backpropagation — fills .grad for every node in the graph.
   *
   * Steps:
   *  1. Topological sort: visit children before parents.
   *  2. Seed the root (the loss) with grad = 1 (d(loss)/d(loss) = 1).
   *  3. Walk in reverse topological order, applying:
   *       child.grad += localGrad * parent.grad      (chain rule)
   *     The += matters: a node used in multiple places gets contributions
   *     from all those paths summed together.
   */
  backward(root: number): void {
    const n = this.nodes.length;
    const visited = new Uint8Array(n); // typed array: faster than bool[]
    const topo: number[] = [];
    const buildTopo = (v: number) => {
      if (visited[v]) return;
      visited[v] = 1;
      for (const c of this.nodes[v].children) buildTopo(c);
      topo.push(v);
    };
    buildTopo(root);
    this.nodes[root].grad = 1;
    for (let i = topo.length - 1; i >= 0; i--) {
      const v = topo[i];
      const g = this.nodes[v].grad;
      const { children, localGrads } = this.nodes[v];
      for (let j = 0; j < children.length; j++) {
        this.nodes[children[j]].grad += localGrads[j] * g;
      }
    }
  }
}

// ─── Model helpers ───────────────────────────────────────────────────────────

/**
 * Matrix-vector multiply: one dot product per row of w.
 * The core learned transformation in every neural network.
 */
function linear(tape: Tape, x: number[], w: number[][]): number[] {
  return w.map(row => {
    const prods = row.map((wi, i) => tape.mul(wi, x[i]));
    return tape.sumNodes(prods);
  });
}

/**
 * Convert raw scores (logits) into a probability distribution.
 * Subtracting max before exp() is a numerical stability trick —
 * it prevents overflow while leaving the result mathematically unchanged.
 */
function softmax(tape: Tape, logits: number[]): number[] {
  const maxVal = Math.max(...logits.map(l => tape.nodes[l].data));
  const exps = logits.map(l => {
    const maxNode = tape.val(-maxVal);
    const shifted = tape.add(l, maxNode);
    return tape.expNode(shifted);
  });
  const total = tape.sumNodes(exps);
  // Multiply by total^(-1) rather than dividing, so the division is differentiable.
  return exps.map(e => tape.mul(e, tape.pow(total, -1)));
}

/**
 * Root Mean Square Normalisation.
 * Rescales the vector so its RMS is approximately 1, stabilising
 * activations as they flow through multiple transformer blocks.
 */
function rmsnorm(tape: Tape, x: number[]): number[] {
  const n = x.length;
  const sq = x.map(xi => tape.mul(xi, xi));
  const sumSq = tape.sumNodes(sq);
  const ms = tape.scale(sumSq, 1 / n);
  const epsNode = tape.val(1e-5); // epsilon: avoids scale → ∞ when all activations ≈ 0
  const msEps = tape.add(ms, epsNode);
  const scale = tape.pow(msEps, -0.5);
  return x.map(xi => tape.mul(xi, scale));
}

// ─── State dict ───────────────────────────────────────────────────────────────
// All trainable parameters, organised into named matrices.
// Each matrix is a 2-D array of node indices (not the actual floats).

interface LayerWeights {
  attnWq: number[][];  // query projection  (N_EMBD × N_EMBD)
  attnWk: number[][];  // key projection    (N_EMBD × N_EMBD)
  attnWv: number[][];  // value projection  (N_EMBD × N_EMBD)
  attnWo: number[][];  // output projection (N_EMBD × N_EMBD)
  mlpFc1: number[][];  // MLP expansion     (4*N_EMBD × N_EMBD)
  mlpFc2: number[][];  // MLP compression   (N_EMBD × 4*N_EMBD)
}

interface StateDict {
  wte: number[][];     // token embedding table    (vocabSize × N_EMBD)
  wpe: number[][];     // position embedding table (BLOCK_SIZE × N_EMBD)
  lmHead: number[][];  // output projection        (vocabSize × N_EMBD)
  layers: LayerWeights[];
}

function makeMatrix(tape: Tape, nout: number, nin: number, rng: Lcg): number[][] {
  // Small Gaussian init (std=0.08): avoids saturated activations at start of training.
  return Array.from({ length: nout }, () =>
    Array.from({ length: nin }, () => tape.val(rng.gauss(0, 0.08)))
  );
}

function initStateDict(tape: Tape, vocabSize: number, rng: Lcg): { sd: StateDict; params: number[] } {
  const wte    = makeMatrix(tape, vocabSize, N_EMBD, rng);
  const wpe    = makeMatrix(tape, BLOCK_SIZE, N_EMBD, rng);
  const lmHead = makeMatrix(tape, vocabSize, N_EMBD, rng);
  const layers: LayerWeights[] = [];
  for (let i = 0; i < N_LAYER; i++) {
    layers.push({
      attnWq: makeMatrix(tape, N_EMBD, N_EMBD, rng),
      attnWk: makeMatrix(tape, N_EMBD, N_EMBD, rng),
      attnWv: makeMatrix(tape, N_EMBD, N_EMBD, rng),
      attnWo: makeMatrix(tape, N_EMBD, N_EMBD, rng),
      mlpFc1: makeMatrix(tape, 4 * N_EMBD, N_EMBD, rng),
      mlpFc2: makeMatrix(tape, N_EMBD, 4 * N_EMBD, rng),
    });
  }

  // Flatten all matrices into a single list for the optimizer and save/load code.
  const params: number[] = [];
  const flatMat = (m: number[][]) => m.forEach(row => row.forEach(p => params.push(p)));
  flatMat(wte); flatMat(wpe); flatMat(lmHead);
  for (const l of layers) {
    [l.attnWq, l.attnWk, l.attnWv, l.attnWo, l.mlpFc1, l.mlpFc2].forEach(flatMat);
  }

  return { sd: { wte, wpe, lmHead, layers }, params };
}

// ─── GPT forward pass ─────────────────────────────────────────────────────────
/**
 * Process one token and return logits for the next token.
 *
 * The KV cache (keys, values) accumulates key/value vectors from all
 * previous positions. The attention block uses them to let the current
 * position "look back" at everything that came before.
 *
 * Data flow per layer:
 *   embed → rmsnorm → attention (with KV cache) → residual
 *                  → rmsnorm → MLP → residual
 *   → lm_head → logits
 */
function gpt(
  tape: Tape,
  sd: StateDict,
  tokenId: number,
  posId: number,
  keys: number[][][],
  values: number[][][],
): number[] {
  // Embeddings: look up learned vector for this token and position, then add them.
  const tokEmb = sd.wte[tokenId];
  const posEmb = sd.wpe[posId];
  let x = tokEmb.map((t, i) => tape.add(t, posEmb[i]));
  x = rmsnorm(tape, x);

  for (let li = 0; li < N_LAYER; li++) {
    // ── Attention block ──────────────────────────────────────────────────────
    // Three projections from the current position:
    //   Q: "what am I looking for?"
    //   K: "what do I contain?"
    //   V: "what will I contribute if attended to?"
    //
    // Attention score = softmax(Q · K / sqrt(head_dim))
    // Output = attention scores · V   (weighted sum of values)
    const xResidual = x;
    x = rmsnorm(tape, x);
    const q = linear(tape, x, sd.layers[li].attnWq);
    const k = linear(tape, x, sd.layers[li].attnWk);
    const v = linear(tape, x, sd.layers[li].attnWv);
    keys[li].push(k);   // cache for future positions
    values[li].push(v); // cache for future positions

    const xAttn: number[] = [];
    for (let h = 0; h < N_HEAD; h++) {
      // Each head attends to a different HEAD_DIM-sized slice of the embedding,
      // allowing heads to specialise in different types of patterns.
      const hs = h * HEAD_DIM;
      const qH = q.slice(hs, hs + HEAD_DIM);
      const kH = keys[li].map(ki => ki.slice(hs, hs + HEAD_DIM));
      const vH = values[li].map(vi => vi.slice(hs, hs + HEAD_DIM));
      // Scale dot products by 1/sqrt(HEAD_DIM) to prevent softmax from saturating
      // (all weight concentrating on one token → near-zero gradients elsewhere).
      const scale = 1 / Math.sqrt(HEAD_DIM);
      const attnLogits = kH.map(kt => {
        const dots = qH.map((qi, j) => tape.mul(qi, kt[j]));
        return tape.scale(tape.sumNodes(dots), scale);
      });
      const attnWeights = softmax(tape, attnLogits);
      for (let j = 0; j < HEAD_DIM; j++) {
        const terms = attnWeights.map((w, t) => tape.mul(w, vH[t][j]));
        xAttn.push(tape.sumNodes(terms));
      }
    }
    x = linear(tape, xAttn, sd.layers[li].attnWo);
    // Residual connection: output = block_output + block_input.
    // Lets gradients bypass the block, crucial for training deeper models.
    x = x.map((a, i) => tape.add(a, xResidual[i]));

    // ── MLP block ─────────────────────────────────────────────────────────────
    // Two-layer feed-forward network. Expand to 4× width, apply ReLU,
    // compress back. This is where the model "processes" the attended context.
    // Without the non-linearity (ReLU) the whole model would collapse to a
    // single linear transformation regardless of depth.
    const xResidual2 = x;
    x = rmsnorm(tape, x);
    x = linear(tape, x, sd.layers[li].mlpFc1);
    x = x.map(xi => tape.relu(xi));
    x = linear(tape, x, sd.layers[li].mlpFc2);
    x = x.map((a, i) => tape.add(a, xResidual2[i]));
  }

  // Project to vocabulary size. Higher logit = model thinks that token more likely.
  return linear(tape, x, sd.lmHead);
}

// ─── LCG random number generator ─────────────────────────────────────────────
// A Linear Congruential Generator — the simplest possible RNG, no external deps.
//
// TypeScript-specific note: JavaScript's `number` type is a 64-bit float,
// which only has 53 bits of integer precision. A 64-bit LCG would lose bits
// on every step due to silent rounding. We use `bigint` for the internal state
// to get exact 64-bit wraparound arithmetic, then convert to number only when
// we need a float. This makes the RNG output bit-identical to the Rust version.

class Lcg {
  private state: bigint;
  constructor(seed: bigint = 42n) { this.state = seed; }

  nextU64(): bigint {
    // LCG update: multiply + add, wrapping at 2^64
    this.state = (this.state * 6364136223846793005n + 1442695040888963407n) & 0xFFFFFFFFFFFFFFFFn;
    return this.state;
  }

  nextF64(): number {
    // Use top 53 bits to fill the mantissa of a double-precision float in [0, 1)
    return Number(this.nextU64() >> 11n) / (2 ** 53);
  }

  /**
   * Box-Muller transform: converts two uniform [0,1) samples
   * into one standard normal (Gaussian) sample.
   */
  gauss(mean: number, std: number): number {
    const u1 = Math.max(this.nextF64(), 1e-10); // clamp away from 0 to avoid log(0)
    const u2 = this.nextF64();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return mean + std * z;
  }

  /// Sample an index proportionally to the provided weights array.
  weightedChoice(weights: number[]): number {
    const total = weights.reduce((a, b) => a + b, 0);
    let r = this.nextF64() * total;
    for (let i = 0; i < weights.length; i++) {
      r -= weights[i];
      if (r <= 0) return i;
    }
    return weights.length - 1;
  }
}

// ─── Main ─────────────────────────────────────────────────────────────────────

function main() {
  const rng = new Lcg(42n); // fixed seed → same model init and shuffle as Python/Rust

  // ── Dataset ────────────────────────────────────────────────────────────────
  // input.txt is part of the repository — no download needed.
  if (!fs.existsSync(INPUT_PATH)) {
    console.error(`input.txt not found at ${INPUT_PATH}`);
    console.error("It should be present in the repository at 02-microgpt/input.txt");
    process.exit(1);
  }
  const raw = fs.readFileSync(INPUT_PATH, "utf8");
  const docs = raw.split("\n").map(l => l.trim()).filter(Boolean);
  // Fisher-Yates shuffle: avoids the model learning patterns from document order.
  for (let i = docs.length - 1; i > 0; i--) {
    const j = Number(rng.nextU64() % BigInt(i + 1));
    [docs[i], docs[j]] = [docs[j], docs[i]];
  }
  console.log(`num docs: ${docs.length}`);

  // ── Tokenizer ──────────────────────────────────────────────────────────────
  // Character-level: each unique character is one token.
  // BOS is the delimiter that wraps each name: [BOS, e, m, m, a, BOS].
  const charSet = new Set<string>();
  for (const doc of docs) for (const ch of doc) charSet.add(ch);
  const uchars = [...charSet].sort();
  const BOS = uchars.length; // BOS gets the last id (after all real characters)
  const vocabSize = uchars.length + 1;
  const charToId = new Map(uchars.map((c, i) => [c, i]));
  console.log(`vocab size: ${vocabSize}`);

  // ── Parameters ─────────────────────────────────────────────────────────────
  // All parameter nodes live at indices 0..params.length in the tape.
  // Each training step appends temporary nodes after them, then we truncate
  // back with `tape.nodes.length = startLen` — cheap O(1) deallocation.
  const tape = new Tape();
  const { sd, params } = initStateDict(tape, vocabSize, rng);
  console.log(`num params: ${params.length}`);

  // ── Load or train ──────────────────────────────────────────────────────────
  if (fs.existsSync(WEIGHTS_PATH)) {
    const saved: number[] = JSON.parse(fs.readFileSync(WEIGHTS_PATH, "utf8"));
    if (saved.length !== params.length) throw new Error("weights file size mismatch");
    for (let i = 0; i < params.length; i++) tape.nodes[params[i]].data = saved[i];
    console.log(`loaded ${params.length} params from ${WEIGHTS_PATH}, skipping training`);
  } else {
    // ── Training loop ────────────────────────────────────────────────────────
    // Adam moment buffers — one entry per parameter, persisted across steps.
    const mBuf = new Float64Array(params.length); // gradient direction (momentum)
    const vBuf = new Float64Array(params.length); // gradient magnitude (variance)

    for (let step = 0; step < NUM_STEPS; step++) {
      // Zero gradients: parameter nodes are reused each step, so we must
      // clear stale grads from the previous step before the forward pass.
      for (const pi of params) tape.nodes[pi].grad = 0;

      // Tokenise: name → [BOS, ...char ids..., BOS]
      const doc = docs[step % docs.length];
      const tokens = [BOS, ...[...doc].map(c => charToId.get(c)!), BOS];
      const n = Math.min(BLOCK_SIZE, tokens.length - 1);

      const startLen = tape.nodes.length; // tape position before this step's nodes
      const keys: number[][][] = Array.from({ length: N_LAYER }, () => []);
      const values: number[][][] = Array.from({ length: N_LAYER }, () => []);
      const lossTerms: number[] = [];

      // Forward pass: process each position, accumulate cross-entropy loss.
      // -log(P(correct)) = 0 when P=1 (perfect), = ∞ when P→0 (totally wrong).
      // Starting loss ≈ log(27) ≈ 3.3 (random guess across 27 tokens).
      for (let posId = 0; posId < n; posId++) {
        const tokenId  = tokens[posId];
        const targetId = tokens[posId + 1];
        const logits = gpt(tape, sd, tokenId, posId, keys, values);
        const probs  = softmax(tape, logits);
        const negLog = tape.ln(probs[targetId]);
        lossTerms.push(tape.scale(negLog, -1)); // negate: we minimise loss
      }

      const sumLoss = tape.sumNodes(lossTerms);
      const loss    = tape.scale(sumLoss, 1 / n); // average over all positions

      // Backward pass: one call fills .grad for every node in the graph.
      tape.backward(loss);
      const lossVal = tape.nodes[loss].data; // save before truncation

      // ── Adam update ────────────────────────────────────────────────────────
      // lr_t decays linearly: large steps early, small steps near the end.
      const lrT = LR * (1 - step / NUM_STEPS);
      for (let i = 0; i < params.length; i++) {
        const g = tape.nodes[params[i]].grad;
        mBuf[i] = BETA1 * mBuf[i] + (1 - BETA1) * g;           // momentum (direction)
        vBuf[i] = BETA2 * vBuf[i] + (1 - BETA2) * g * g;       // variance (magnitude)
        const mHat = mBuf[i] / (1 - Math.pow(BETA1, step + 1)); // bias-corrected direction
        const vHat = vBuf[i] / (1 - Math.pow(BETA2, step + 1)); // bias-corrected magnitude
        // Step: move in gradient direction, scaled by reliability (vHat keeps big steps in check)
        tape.nodes[params[i]].data -= lrT * mHat / (Math.sqrt(vHat) + EPS_ADAM);
      }

      // Tape recycling: shrink the array back to just the parameter nodes.
      // Without this the array grows ~50k entries per step → heap explosion.
      tape.nodes.length = startLen;

      process.stdout.write(`\rstep ${String(step + 1).padStart(4)} / ${NUM_STEPS} | loss ${lossVal.toFixed(4)}`);
    }
    process.stdout.write("\n");

    // Persist weights as a plain JSON array so they can be reloaded without re-training.
    const weights = params.map(pi => tape.nodes[pi].data);
    fs.writeFileSync(WEIGHTS_PATH, JSON.stringify(weights));
    console.log(`saved ${params.length} params to ${WEIGHTS_PATH}`);
  }

  // ── Inference ──────────────────────────────────────────────────────────────
  // Generate names by seeding with BOS and repeatedly asking the model:
  // "given everything so far, what token is most likely next?"
  // We sample (not argmax) so output is varied across runs.
  console.log("\n--- inference (new, hallucinated names) ---");
  for (let sampleIdx = 0; sampleIdx < 20; sampleIdx++) {
    const keys: number[][][] = Array.from({ length: N_LAYER }, () => []);
    const values: number[][][] = Array.from({ length: N_LAYER }, () => []);
    const infStart = tape.nodes.length; // mark tape for cleanup after this sample
    let tokenId = BOS;
    const sample: string[] = [];

    for (let posId = 0; posId < BLOCK_SIZE; posId++) {
      const logits = gpt(tape, sd, tokenId, posId, keys, values);
      // Divide by temperature before softmax: sharpens or flattens the distribution.
      // TEMPERATURE=0.5 halves the logits → probabilities peak more strongly
      // on the top candidates → more "conservative" looking names.
      const scaled  = logits.map(l => tape.scale(l, 1 / TEMPERATURE));
      const probs   = softmax(tape, scaled);
      const weights = probs.map(p => tape.nodes[p].data);
      tokenId = rng.weightedChoice(weights);
      if (tokenId === BOS) break; // model signals "end of name" by predicting BOS
      sample.push(uchars[tokenId]);
    }

    tape.nodes.length = infStart; // discard this sample's temporary nodes
    console.log(`sample ${String(sampleIdx + 1).padStart(2)}: ${sample.join("")}`);
  }
}

main();
