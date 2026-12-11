# Lean 4 Formal Proof Suite for `blosc-decode` SIMD Invariants

Pure Lean 4 (`v4.36.0`, zero external dependencies / no Mathlib) machine-checked proofs for the unbounded pointer-arithmetic, bit-buffer, FSE-table, Huffman-batching, and wild-copy safety invariants across:

- `src/shuffle/simd.rs` & `src/shuffle.rs` → [`BloscProofs/Shuffle.lean`](BloscProofs/Shuffle.lean)
- `src/zlib/simd.rs` & `src/zlib.rs` → [`BloscProofs/Zlib.lean`](BloscProofs/Zlib.lean)
- `src/zstd/simd.rs` & `src/zstd.rs` (FSE & sequence reload) → [`BloscProofs/ZstdFse.lean`](BloscProofs/ZstdFse.lean)
- `src/zstd/simd.rs` & `src/zstd.rs` (4X1/4X2 Huffman & wild-copy) → [`BloscProofs/ZstdHufAndSeq.lean`](BloscProofs/ZstdHufAndSeq.lean)

This directory is intentionally excluded from `Cargo.toml`'s `include` list so the published `crates.io` tarball stays minimal.

## Building & Verifying

With Lean 4.36.0 (`elan` / `lake`) installed:

```bash
cd proofs/lean
lake build
lake env lean check_axioms.lean
```

Every theorem compiles with zero `sorry`s, zero warnings, and zero custom axioms (only standard Lean core axioms `propext`, `Classical.choice`, `Quot.sound`, or no axioms at all for kernel-checked `decide` proofs).
