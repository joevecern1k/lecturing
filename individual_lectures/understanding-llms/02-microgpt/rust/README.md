# microgpt — Rust

A line-by-line port of the Python microgpt to Rust. Zero external crates — only the standard library. The algorithm is identical; the differences are all about how Rust requires you to express the same ideas.

## How to run

```bash
cd rust
cargo run --release
```

`input.txt` is included in the repository at `02-microgpt/input.txt` — no download required.

Release mode matters: debug builds are roughly 10× slower due to bounds checks and no optimisation. Training completes in about 7–8 seconds in release mode.

After training, `microgpt_weights.json` is written. Re-running will load it and skip training.

## Why a Rust port?

The Python version is the clearest expression of the algorithm. The Rust version answers the question: "what does this algorithm look like without a garbage collector, without dynamic typing, and with explicit memory management?"

A few things become visible in Rust that Python hides:

**The arena/tape design.** Python's `Value` objects are heap-allocated and garbage-collected. In Rust, `Rc<RefCell<Node>>` would be correct but noisy. Instead, all nodes live in a single `Vec<Node>` (the `Tape`), and we pass around `usize` indices. This is cache-friendly and makes memory ownership trivial: the `Tape` owns everything.

**Tape recycling.** After each training step, we call `tape.nodes.truncate(start_len)` to shrink the Vec back to just the parameter nodes. This is O(1) and means the program's memory footprint stays flat regardless of how many steps are run.

**No implicit integer overflow.** The LCG random number generator uses `wrapping_mul` and `wrapping_add` explicitly, making the intended overflow behaviour visible. Python's integers are arbitrary-precision and never overflow; JavaScript uses floats which lose precision silently.

## File structure

```
rust/
├── Cargo.toml        # project manifest (no dependencies listed)
├── src/
│   └── main.rs       # the entire implementation (~470 lines)
└── target/           # compiled output (created by cargo)
    └── release/
        └── rust.exe  # the compiled binary
```

## Sections of `main.rs`

| Section | Lines | Notes |
|---|---|---|
| Hyper-parameters | top constants | Same values as Python |
| `Node` / `Tape` | autograd arena | Index-based instead of object references |
| `linear` / `softmax` / `rmsnorm` | model helpers | Identical math, Rust syntax |
| `gpt` | forward pass | Same structure as Python `gpt()` |
| `StateDict` / `LayerWeights` | parameter structs | Named matrices of node indices |
| `Lcg` | random number generator | Box-Muller for Gaussian; bigint-equivalent via `u64` |
| `save_weights` / `load_weights` | persistence | Hand-rolled JSON (no serde) |
| `main` | orchestration | Dataset → params → train or load → infer |

## Performance

| Step | Python | Rust (release) |
|---|---|---|
| 1 000 training steps | ~60 s | ~7 s |
| Reason | Pure Python objects, GC | Flat Vec, no allocator pressure |

The algorithm is the same. The speedup comes entirely from lower per-operation overhead, not from a different approach.
