//! microgpt — pure Rust, zero dependencies
//! Trains and inferences a tiny GPT on a list of names.
//! Same algorithm as the Python original by @karpathy.
//!
//! This is a line-by-line port of the Python version, written to make the
//! algorithm's structure as visible as possible. Where Rust differs from
//! Python, comments explain the trade-off.

use std::collections::HashSet;
use std::fs;
use std::io::{self, Write};

// ─── Hyper-parameters ────────────────────────────────────────────────────────
// These numbers define the shape and capacity of the model.
// Try increasing N_LAYER, N_EMBD, or NUM_STEPS to get better names.

const N_LAYER: usize = 1;      // how many transformer blocks to stack
const N_EMBD: usize = 16;      // size of the vector representing each token (embedding dim)
const N_HEAD: usize = 4;       // number of attention heads; N_EMBD must be divisible by this
const BLOCK_SIZE: usize = 16;  // maximum sequence length the model can attend over
const HEAD_DIM: usize = N_EMBD / N_HEAD; // each head operates in this many dimensions
const NUM_STEPS: usize = 1000; // training iterations (one document per step)
const LEARNING_RATE: f64 = 0.01;
const BETA1: f64 = 0.85;       // Adam momentum (how much past gradient direction matters)
const BETA2: f64 = 0.99;       // Adam variance (how much past gradient magnitude matters)
const EPS_ADAM: f64 = 1e-8;    // small constant to prevent division by zero in Adam
const TEMPERATURE: f64 = 0.5;  // inference creativity: lower = safer, higher = wilder
const WEIGHTS_PATH: &str = "microgpt_weights.json";

// ─── Autograd ────────────────────────────────────────────────────────────────
// Every computation in the forward pass is recorded here so we can run
// backpropagation afterwards.
//
// Design choice — arena instead of Rc<RefCell<...>>:
//   In Python, every Value is a heap object with reference counting.
//   In Rust, that would require Rc<RefCell<Node>>, which is verbose and slow.
//   Instead we use a flat Vec<Node> (an "arena") and pass around usize indices.
//   This is cache-friendly, simple to truncate, and avoids borrow-checker fights.

/// One node in the computation graph.
/// Leaf nodes (parameters, constants) have empty children/local_grads.
/// Interior nodes record where they came from and the local derivative.
#[derive(Clone)]
struct Node {
    data: f64,
    grad: f64,
    children: Vec<usize>,   // indices of the nodes this one was computed from
    local_grads: Vec<f64>,  // d(this node)/d(child[i]) — the local contribution
}

/// The tape holds all nodes created since the last truncation.
/// After each training step we call `tape.nodes.truncate(start_len)` to
/// discard the temporary computation graph and keep only the parameter nodes.
struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    fn new() -> Self {
        Tape { nodes: Vec::new() }
    }

    /// Create a leaf node (no parents, no gradient sources).
    /// Parameters and constants are always created this way.
    fn val(&mut self, data: f64) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(Node { data, grad: 0.0, children: vec![], local_grads: vec![] });
        idx
    }

    // ── Differentiable operations ────────────────────────────────────────────
    // Each method records the forward value AND the local gradient(s).
    // d(a+b)/da = 1, d(a+b)/db = 1
    fn add(&mut self, a: usize, b: usize) -> usize {
        let data = self.nodes[a].data + self.nodes[b].data;
        let idx = self.nodes.len();
        self.nodes.push(Node { data, grad: 0.0, children: vec![a, b], local_grads: vec![1.0, 1.0] });
        idx
    }

    // d(a*b)/da = b, d(a*b)/db = a  — multiply by the OTHER operand
    fn mul(&mut self, a: usize, b: usize) -> usize {
        let da = self.nodes[a].data;
        let db = self.nodes[b].data;
        let idx = self.nodes.len();
        self.nodes.push(Node { data: da * db, grad: 0.0, children: vec![a, b], local_grads: vec![db, da] });
        idx
    }

    /// Multiply by a compile-time constant (no second node needed).
    fn scale(&mut self, a: usize, s: f64) -> usize {
        let data = self.nodes[a].data * s;
        let idx = self.nodes.len();
        self.nodes.push(Node { data, grad: 0.0, children: vec![a], local_grads: vec![s] });
        idx
    }

    // d(a^n)/da = n * a^(n-1)
    fn pow(&mut self, a: usize, exp: f64) -> usize {
        let da = self.nodes[a].data;
        let data = da.powf(exp);
        let local = exp * da.powf(exp - 1.0);
        let idx = self.nodes.len();
        self.nodes.push(Node { data, grad: 0.0, children: vec![a], local_grads: vec![local] });
        idx
    }

    // d(ln a)/da = 1/a
    fn ln(&mut self, a: usize) -> usize {
        let da = self.nodes[a].data;
        let idx = self.nodes.len();
        self.nodes.push(Node { data: da.ln(), grad: 0.0, children: vec![a], local_grads: vec![1.0 / da] });
        idx
    }

    // d(e^a)/da = e^a  (the exponential function is its own derivative)
    fn exp_node(&mut self, a: usize) -> usize {
        let ea = self.nodes[a].data.exp();
        let idx = self.nodes.len();
        self.nodes.push(Node { data: ea, grad: 0.0, children: vec![a], local_grads: vec![ea] });
        idx
    }

    // ReLU: pass positive values through, kill negatives.
    // Gradient: 1 if input > 0, 0 if input ≤ 0 (the "dead neuron" case).
    fn relu(&mut self, a: usize) -> usize {
        let da = self.nodes[a].data;
        let idx = self.nodes.len();
        self.nodes.push(Node {
            data: da.max(0.0),
            grad: 0.0,
            children: vec![a],
            local_grads: vec![if da > 0.0 { 1.0 } else { 0.0 }],
        });
        idx
    }

    /// Reduce a slice of nodes to a single sum node by chaining add() calls.
    fn sum_nodes(&mut self, ids: &[usize]) -> usize {
        assert!(!ids.is_empty());
        let mut acc = ids[0];
        for &id in &ids[1..] {
            acc = self.add(acc, id);
        }
        acc
    }

    /// Backpropagation: compute d(loss)/d(node) for every node in the graph.
    ///
    /// Algorithm:
    ///   1. Build topological order (children before parents).
    ///   2. Seed the root with grad = 1.0 (d(loss)/d(loss) = 1).
    ///   3. Walk in reverse topo order: push each node's gradient down to its
    ///      children using the chain rule: child.grad += local_grad * node.grad
    ///
    /// The += accumulates gradients from multiple paths (e.g., a parameter
    /// used in many dot products receives contributions from all of them).
    fn backward(&mut self, root: usize) {
        let n = self.nodes.len();
        let mut visited = vec![false; n];
        let mut topo = Vec::with_capacity(n);
        self.build_topo(root, &mut visited, &mut topo);
        self.nodes[root].grad = 1.0;
        for &v in topo.iter().rev() {
            let g = self.nodes[v].grad;
            let children: Vec<usize> = self.nodes[v].children.clone();
            let local_grads: Vec<f64> = self.nodes[v].local_grads.clone();
            for (child, lg) in children.into_iter().zip(local_grads) {
                self.nodes[child].grad += lg * g;
            }
        }
    }

    fn build_topo(&self, v: usize, visited: &mut Vec<bool>, topo: &mut Vec<usize>) {
        if visited[v] { return; }
        visited[v] = true;
        for &child in &self.nodes[v].children {
            self.build_topo(child, visited, topo);
        }
        topo.push(v);
    }
}

// ─── Model helpers ───────────────────────────────────────────────────────────

/// Matrix-vector multiply: one dot product per row of w.
/// This is the fundamental building block — a learned linear transformation.
fn linear(tape: &mut Tape, x: &[usize], w: &[Vec<usize>]) -> Vec<usize> {
    w.iter().map(|row| {
        let products: Vec<usize> = row.iter().zip(x.iter())
            .map(|(&wi, &xi)| tape.mul(wi, xi))
            .collect();
        tape.sum_nodes(&products)
    }).collect()
}

/// Convert raw scores to a probability distribution.
/// We subtract max first (numerical stability) then apply e^x / sum(e^x).
fn softmax(tape: &mut Tape, logits: &[usize]) -> Vec<usize> {
    let max_val = logits.iter().map(|&l| tape.nodes[l].data).fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<usize> = logits.iter().map(|&l| {
        let max_node = tape.val(-max_val);
        let shifted = tape.add(l, max_node);
        tape.exp_node(shifted)
    }).collect();
    let total_node = tape.sum_nodes(&exps);
    exps.iter().map(|&e| {
        let inv = tape.pow(total_node, -1.0);
        tape.mul(e, inv)
    }).collect()
}

/// Root-mean-square normalisation.
/// Rescales the vector so its RMS ≈ 1, stabilising activations across layers.
fn rmsnorm(tape: &mut Tape, x: &[usize]) -> Vec<usize> {
    let n = x.len() as f64;
    let sq: Vec<usize> = x.iter().map(|&xi| tape.mul(xi, xi)).collect();
    let sum_sq = tape.sum_nodes(&sq);
    let ms = tape.scale(sum_sq, 1.0 / n);
    let eps_node = tape.val(1e-5); // epsilon prevents scale from blowing up when all activations ≈ 0
    let ms_eps = tape.add(ms, eps_node);
    let scale = tape.pow(ms_eps, -0.5);
    x.iter().map(|&xi| tape.mul(xi, scale)).collect()
}

/// One forward pass of the GPT model.
///
/// Processes a single token at position `pos_id` and returns logits (raw scores)
/// over the next token. The KV cache (`keys`, `values`) carries forward the
/// context from all previous positions — this is what lets the model attend
/// to the whole sequence even though we process one token at a time.
fn gpt(
    tape: &mut Tape,
    state_dict: &StateDict,
    token_id: usize,
    pos_id: usize,
    keys: &mut [Vec<Vec<usize>>],
    values: &mut [Vec<Vec<usize>>],
) -> Vec<usize> {
    // Embeddings: look up the learned vector for this token and position, add them.
    let tok_emb = state_dict.wte[token_id].clone();
    let pos_emb = state_dict.wpe[pos_id].clone();
    let mut x: Vec<usize> = tok_emb.iter().zip(pos_emb.iter()).map(|(&t, &p)| tape.add(t, p)).collect();
    x = rmsnorm(tape, &x);

    for li in 0..N_LAYER {
        // ── Attention block ──────────────────────────────────────────────────
        // Project the current position into Q, K, V.
        // Append K and V to the cache so future positions can attend to them.
        // Compute attention weights as softmax(Q·K / sqrt(head_dim)).
        // The output is a weighted sum of V vectors.
        let x_residual = x.clone();
        x = rmsnorm(tape, &x);
        let q = linear(tape, &x, &state_dict.layers[li].attn_wq);
        let k = linear(tape, &x, &state_dict.layers[li].attn_wk);
        let v = linear(tape, &x, &state_dict.layers[li].attn_wv);
        keys[li].push(k);
        values[li].push(v);

        let mut x_attn: Vec<usize> = Vec::with_capacity(N_EMBD);
        for h in 0..N_HEAD {
            // Each head operates on a HEAD_DIM-sized slice of the embedding.
            // Independent heads can specialise in different patterns.
            let hs = h * HEAD_DIM;
            let q_h = &q[hs..hs + HEAD_DIM];
            let k_h: Vec<&[usize]> = keys[li].iter().map(|ki| &ki[hs..hs + HEAD_DIM]).collect();
            let v_h: Vec<&[usize]> = values[li].iter().map(|vi| &vi[hs..hs + HEAD_DIM]).collect();
            // Scaling by 1/sqrt(HEAD_DIM) keeps dot products in a reasonable range,
            // preventing softmax from collapsing to a one-hot distribution early on.
            let scale = 1.0 / (HEAD_DIM as f64).sqrt();
            let attn_logits: Vec<usize> = k_h.iter().map(|kti| {
                let dots: Vec<usize> = q_h.iter().zip(kti.iter()).map(|(&qi, &ki)| tape.mul(qi, ki)).collect();
                let dot = tape.sum_nodes(&dots);
                tape.scale(dot, scale)
            }).collect();
            let attn_weights = softmax(tape, &attn_logits);
            for j in 0..HEAD_DIM {
                let terms: Vec<usize> = attn_weights.iter().zip(v_h.iter())
                    .map(|(&w, vti)| tape.mul(w, vti[j]))
                    .collect();
                x_attn.push(tape.sum_nodes(&terms));
            }
        }
        x = linear(tape, &x_attn, &state_dict.layers[li].attn_wo);
        // Residual connection: x = attention_output + input_to_block.
        // Allows gradients to bypass the block entirely during backprop.
        x = x.iter().zip(x_residual.iter()).map(|(&a, &b)| tape.add(a, b)).collect();

        // ── MLP block ────────────────────────────────────────────────────────
        // Position-wise feed-forward network: expand → ReLU → compress.
        // This is where the model "reasons" locally within a single token's context.
        let x_residual = x.clone();
        x = rmsnorm(tape, &x);
        x = linear(tape, &x, &state_dict.layers[li].mlp_fc1);
        x = x.iter().map(|&xi| tape.relu(xi)).collect(); // non-linearity: without this the whole thing collapses to a linear function
        x = linear(tape, &x, &state_dict.layers[li].mlp_fc2);
        x = x.iter().zip(x_residual.iter()).map(|(&a, &b)| tape.add(a, b)).collect();
    }

    // Project to vocabulary size → one logit per possible next token.
    linear(tape, &x, &state_dict.lm_head)
}

// ─── State dict ──────────────────────────────────────────────────────────────
// Stores all learnable parameters as matrices of node indices.
// The indices point into the Tape arena; updating tape.nodes[idx].data
// is how we change the model's knowledge.

struct LayerWeights {
    attn_wq: Vec<Vec<usize>>, // query projection  (N_EMBD × N_EMBD)
    attn_wk: Vec<Vec<usize>>, // key projection    (N_EMBD × N_EMBD)
    attn_wv: Vec<Vec<usize>>, // value projection  (N_EMBD × N_EMBD)
    attn_wo: Vec<Vec<usize>>, // output projection (N_EMBD × N_EMBD)
    mlp_fc1: Vec<Vec<usize>>, // MLP expansion     (4*N_EMBD × N_EMBD)
    mlp_fc2: Vec<Vec<usize>>, // MLP compression   (N_EMBD × 4*N_EMBD)
}

struct StateDict {
    wte: Vec<Vec<usize>>,     // token embedding table     (vocab_size × N_EMBD)
    wpe: Vec<Vec<usize>>,     // position embedding table  (BLOCK_SIZE × N_EMBD)
    lm_head: Vec<Vec<usize>>, // final output projection   (vocab_size × N_EMBD)
    layers: Vec<LayerWeights>,
}

fn make_matrix(tape: &mut Tape, nout: usize, nin: usize, rng: &mut Lcg) -> Vec<Vec<usize>> {
    // Initialise weights with small Gaussian noise (std=0.08).
    // Too large → activations saturate and gradients vanish.
    // Too small → gradients are tiny and learning is very slow.
    (0..nout).map(|_| {
        (0..nin).map(|_| tape.val(rng.gauss(0.0, 0.08))).collect()
    }).collect()
}

fn init_state_dict(tape: &mut Tape, vocab_size: usize, rng: &mut Lcg) -> (StateDict, Vec<usize>) {
    let wte = make_matrix(tape, vocab_size, N_EMBD, rng);
    let wpe = make_matrix(tape, BLOCK_SIZE, N_EMBD, rng);
    let lm_head = make_matrix(tape, vocab_size, N_EMBD, rng);
    let mut layers = Vec::new();
    for _ in 0..N_LAYER {
        layers.push(LayerWeights {
            attn_wq: make_matrix(tape, N_EMBD, N_EMBD, rng),
            attn_wk: make_matrix(tape, N_EMBD, N_EMBD, rng),
            attn_wv: make_matrix(tape, N_EMBD, N_EMBD, rng),
            attn_wo: make_matrix(tape, N_EMBD, N_EMBD, rng),
            mlp_fc1: make_matrix(tape, 4 * N_EMBD, N_EMBD, rng),
            mlp_fc2: make_matrix(tape, N_EMBD, 4 * N_EMBD, rng),
        });
    }
    // Flatten all parameter matrices into a single ordered list.
    // The optimizer and save/load code only need to iterate over this list.
    let mut params: Vec<usize> = Vec::new();
    for row in &wte { params.extend(row); }
    for row in &wpe { params.extend(row); }
    for row in &lm_head { params.extend(row); }
    for l in &layers {
        for m in [&l.attn_wq, &l.attn_wk, &l.attn_wv, &l.attn_wo, &l.mlp_fc1, &l.mlp_fc2] {
            for row in m { params.extend(row); }
        }
    }
    (StateDict { wte, wpe, lm_head, layers }, params)
}

// ─── LCG random number generator ─────────────────────────────────────────────
// A Linear Congruential Generator gives us reproducible pseudo-random numbers
// with no external crates. Using the same seed (42) produces the same model
// initialisation and shuffled dataset as the Python/TypeScript versions.

struct Lcg { state: u64 }

impl Lcg {
    fn new(seed: u64) -> Self { Lcg { state: seed } }

    /// LCG formula: state = state * A + C  (mod 2^64, wrapping arithmetic)
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.state
    }

    /// Uniform float in [0, 1) using the top 53 bits (full f64 mantissa precision).
    fn next_f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 }

    /// Box-Muller transform: converts two uniform samples to one Gaussian sample.
    fn gauss(&mut self, mean: f64, std: f64) -> f64 {
        let u1 = self.next_f64().max(1e-10); // clamp to avoid log(0)
        let u2 = self.next_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        mean + std * z
    }

    /// Sample an index proportionally to weights (alias for multinomial sampling).
    fn weighted_choice(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut r = self.next_f64() * total;
        for (i, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 { return i; }
        }
        weights.len() - 1
    }
}

// ─── Weight persistence ───────────────────────────────────────────────────────
// Serialize/deserialize the flat parameter list as a JSON array.
// No serde needed: we write the array manually and parse it with split/parse.

fn save_weights(tape: &Tape, params: &[usize], path: &str) -> io::Result<()> {
    // Use full precision (17 significant digits) so the round-trip is lossless.
    let parts: Vec<String> = params.iter().map(|&i| format!("{:.17e}", tape.nodes[i].data)).collect();
    let json = format!("[{}]", parts.join(","));
    fs::write(path, json)
}

fn load_weights(path: &str) -> io::Result<Vec<f64>> {
    let raw = fs::read_to_string(path)?;
    let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let vals: Vec<f64> = inner.split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse::<f64>().expect("bad float in weights file"))
        .collect();
    Ok(vals)
}

// ─── Main ─────────────────────────────────────────────────────────────────────

fn main() {
    let mut rng = Lcg::new(42); // fixed seed → reproducible results

    // ── Dataset ──────────────────────────────────────────────────────────────
    // input.txt lives in the parent folder (02-microgpt/) and is committed to
    // the repository — all three implementations share one copy of the dataset.
    // CARGO_MANIFEST_DIR is the rust/ folder at compile time, so ../input.txt
    // always resolves to 02-microgpt/input.txt regardless of the working directory.
    let input_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../input.txt");
    if !input_path.exists() {
        eprintln!("input.txt not found at {}", input_path.display());
        eprintln!("It should be present in the repository at 02-microgpt/input.txt");
        std::process::exit(1);
    }
    let raw = fs::read_to_string(&input_path).expect("cannot read input.txt");
    let mut docs: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    // Fisher-Yates shuffle: ensures each training step sees documents in a
    // different order, avoiding the model learning sequential position biases.
    for i in (1..docs.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        docs.swap(i, j);
    }
    println!("num docs: {}", docs.len());

    // ── Tokenizer ────────────────────────────────────────────────────────────
    // Collect every unique character and assign it an integer id.
    // BOS (Beginning of Sequence) gets the last id, acting as a sentence delimiter.
    let mut char_set: HashSet<char> = HashSet::new();
    for doc in &docs { for ch in doc.chars() { char_set.insert(ch); } }
    let mut uchars: Vec<char> = char_set.into_iter().collect();
    uchars.sort(); // sort for a deterministic id assignment
    let bos: usize = uchars.len();
    let vocab_size = uchars.len() + 1;
    println!("vocab size: {}", vocab_size);

    let char_to_id: std::collections::HashMap<char, usize> =
        uchars.iter().enumerate().map(|(i, &c)| (c, i)).collect();

    // ── Parameters ───────────────────────────────────────────────────────────
    // All parameter nodes live at the front of the tape (indices 0..params.len()).
    // Temporary nodes created during each forward pass are appended after them
    // and then truncated away at the end of each step.
    let mut tape = Tape::new();
    let (state_dict, params) = init_state_dict(&mut tape, vocab_size, &mut rng);
    println!("num params: {}", params.len());

    let weights_exist = std::path::Path::new(WEIGHTS_PATH).exists();

    if weights_exist {
        // Skip training entirely and jump straight to inference.
        let saved = load_weights(WEIGHTS_PATH).expect("failed to load weights");
        assert_eq!(saved.len(), params.len(), "weights file size mismatch");
        for (&pi, val) in params.iter().zip(saved) {
            tape.nodes[pi].data = val;
        }
        println!("loaded {} params from {}, skipping training", params.len(), WEIGHTS_PATH);
    } else {
        // ── Training loop ─────────────────────────────────────────────────────
        // Adam momentum and variance buffers, one entry per parameter.
        let mut m_buf = vec![0.0f64; params.len()];
        let mut v_buf = vec![0.0f64; params.len()];

        for step in 0..NUM_STEPS {
            // Zero gradients before the forward pass.
            // (We reuse the same parameter nodes each step, so grads accumulate
            //  if we don't clear them.)
            for &pi in &params { tape.nodes[pi].grad = 0.0; }

            // Tokenise: wrap the name with BOS on both sides.
            // [BOS, e, m, m, a, BOS] teaches the model both how names begin and end.
            let doc = docs[step % docs.len()];
            let mut tokens: Vec<usize> = vec![bos];
            tokens.extend(doc.chars().map(|c| char_to_id[&c]));
            tokens.push(bos);
            let n = BLOCK_SIZE.min(tokens.len() - 1);

            // Record where the tape ends before this step so we can truncate after.
            let start_len = tape.nodes.len();
            let mut keys: Vec<Vec<Vec<usize>>> = vec![vec![]; N_LAYER];
            let mut values_kv: Vec<Vec<Vec<usize>>> = vec![vec![]; N_LAYER];
            let mut loss_terms: Vec<usize> = Vec::new();

            // Forward pass: process each position, compute cross-entropy loss.
            // Cross-entropy = -log(P(correct next token))
            //   Perfect prediction (P=1.0) → loss = 0
            //   Random guess (P=1/27)       → loss ≈ 3.3
            for pos_id in 0..n {
                let token_id = tokens[pos_id];
                let target_id = tokens[pos_id + 1];
                let logits = gpt(&mut tape, &state_dict, token_id, pos_id, &mut keys, &mut values_kv);
                let probs = softmax(&mut tape, &logits);
                let neg_log = tape.ln(probs[target_id]);
                let neg = tape.scale(neg_log, -1.0); // negate because we minimise loss
                loss_terms.push(neg);
            }

            let sum_loss = tape.sum_nodes(&loss_terms);
            let loss = tape.scale(sum_loss, 1.0 / n as f64); // average over positions

            // Backward pass: fill in .grad for every node, including all params.
            tape.backward(loss);

            // Save loss value before we truncate the tape.
            let loss_val = tape.nodes[loss].data;

            // Adam update: smarter gradient descent with adaptive per-parameter rates.
            let lr_t = LEARNING_RATE * (1.0 - step as f64 / NUM_STEPS as f64); // linear decay
            for (i, &pi) in params.iter().enumerate() {
                let g = tape.nodes[pi].grad;
                m_buf[i] = BETA1 * m_buf[i] + (1.0 - BETA1) * g;           // gradient direction (momentum)
                v_buf[i] = BETA2 * v_buf[i] + (1.0 - BETA2) * g * g;       // gradient magnitude (variance)
                let m_hat = m_buf[i] / (1.0 - BETA1.powi(step as i32 + 1)); // bias correction
                let v_hat = v_buf[i] / (1.0 - BETA2.powi(step as i32 + 1));
                tape.nodes[pi].data -= lr_t * m_hat / (v_hat.sqrt() + EPS_ADAM);
            }

            // Tape recycling: drop all temporary nodes, keep only the 4192 param nodes.
            // Without this, the tape would grow by ~50k nodes per step → OOM.
            tape.nodes.truncate(start_len);

            print!("\rstep {:4} / {:4} | loss {:.4}", step + 1, NUM_STEPS, loss_val);
            let _ = io::stdout().flush();
        }
        println!();

        save_weights(&tape, &params, WEIGHTS_PATH).expect("failed to save weights");
        println!("saved {} params to {}", params.len(), WEIGHTS_PATH);
    }

    // ── Inference ─────────────────────────────────────────────────────────────
    // Generate names by feeding BOS as the first token, then repeatedly
    // sampling the next token from the model's probability distribution.
    // We stop when the model produces BOS (it learned that BOS ends a name).
    println!("\n--- inference (new, hallucinated names) ---");
    for sample_idx in 0..20 {
        let mut keys: Vec<Vec<Vec<usize>>> = vec![vec![]; N_LAYER];
        let mut values_kv: Vec<Vec<Vec<usize>>> = vec![vec![]; N_LAYER];
        let mut token_id = bos;
        let mut sample: Vec<char> = Vec::new();
        let inf_start = tape.nodes.len(); // mark tape so we can clean up after each sample

        for pos_id in 0..BLOCK_SIZE {
            let logits = gpt(&mut tape, &state_dict, token_id, pos_id, &mut keys, &mut values_kv);
            // Divide logits by temperature before softmax.
            // Low temperature → probabilities concentrate on the top token (conservative).
            // High temperature → probabilities flatten out (creative/random).
            let scaled: Vec<usize> = logits.iter().map(|&l| tape.scale(l, 1.0 / TEMPERATURE)).collect();
            let probs = softmax(&mut tape, &scaled);
            let weights: Vec<f64> = probs.iter().map(|&p| tape.nodes[p].data).collect();
            token_id = rng.weighted_choice(&weights);
            if token_id == bos { break; }
            sample.push(uchars[token_id]);
        }
        tape.nodes.truncate(inf_start); // clean up this sample's temporary nodes
        println!("sample {:2}: {}", sample_idx + 1, sample.iter().collect::<String>());
    }
}
