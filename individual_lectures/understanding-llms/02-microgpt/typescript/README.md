# microgpt — TypeScript

A port of the Python microgpt to TypeScript, running on Node.js with zero runtime dependencies. The `devDependencies` (`typescript`, `@types/node`) are compile-time only — the compiled JavaScript runs with plain `node`.

## How to run

```bash
cd typescript
npm install          # installs typescript + type definitions (dev only)
npm run build        # compiles microgpt.ts → dist/microgpt.js
npm start            # node dist/microgpt.js
```

`input.txt` is included in the repository at `02-microgpt/input.txt` — no download required. Training takes about 7–8 seconds.

After training, `microgpt_weights.json` is written. Re-running loads it and skips training.

## TypeScript-specific notes

### Why `bigint` for the random number generator

The LCG random number generator needs 64-bit unsigned integer arithmetic with deliberate wraparound at 2^64. JavaScript's `number` type is a 64-bit IEEE float, which only gives 53 bits of integer precision. Using plain numbers, the LCG state would silently lose bits on every step, producing a completely different sequence from the Python/Rust versions.

`bigint` gives exact arbitrary-precision integers. We keep the state as `bigint`, perform the LCG step with `& 0xFFFFFFFFFFFFFFFFn` to simulate 64-bit wraparound, then convert to `number` only when we need a float. This makes the output bit-identical to the Rust version.

### Tape recycling

After each training step:

```typescript
tape.nodes.length = startLen;
```

This is the JavaScript equivalent of Rust's `Vec::truncate`. It drops the ~50 000 temporary computation-graph nodes created per step, keeping only the 4 192 parameter nodes. Without it, the array grows by ~50 000 entries per step and memory use climbs without bound.

### Arena vs object references

The `Tape` class stores all nodes in a flat array. Functions pass around `number` indices rather than object references. This avoids GC pressure from creating and collecting thousands of short-lived objects in the inner training loop. It also mirrors the Rust design, making the two implementations easy to compare.

## File structure

```
typescript/
├── package.json      # scripts + devDependencies only
├── tsconfig.json     # strict TypeScript, compiles to dist/
├── microgpt.ts       # the entire implementation (~300 lines)
├── dist/             # compiled output (created by tsc)
│   └── microgpt.js
└── .gitignore        # excludes node_modules/, dist/, weights, input.txt
```

## Sections of `microgpt.ts`

| Section | Notes |
|---|---|
| Hyper-parameters | Same values as Python/Rust |
| `Node` interface + `Tape` class | Autograd arena; flat `Node[]` + index handles |
| `linear` / `softmax` / `rmsnorm` | Model building blocks |
| `StateDict` interface + init | Parameter matrices as `number[][]` |
| `gpt` function | Forward pass: embed → attention → MLP → logits |
| `Lcg` class | `bigint` state for exact 64-bit LCG |
| `main` (async) | Dataset → params → train/load → infer |
