# Lean 4 Proofs for `blosc-decode`

Pure Lean 4 (`v4.36.0`, zero external dependencies) proofs of the unbounded arithmetic invariants behind the `unsafe` SIMD kernels:

- `src/shuffle/simd.rs` & `src/shuffle.rs` → [`BloscProofs/Shuffle.lean`](BloscProofs/Shuffle.lean)
- `src/zlib/simd.rs` & `src/zlib.rs` → [`BloscProofs/Zlib.lean`](BloscProofs/Zlib.lean)
- `src/zstd/simd.rs` & `src/zstd.rs` (FSE & sequence reload) → [`BloscProofs/ZstdFse.lean`](BloscProofs/ZstdFse.lean)
- `src/zstd/simd.rs` & `src/zstd.rs` (4X1/4X2 Huffman & wild-copy) → [`BloscProofs/ZstdHufAndSeq.lean`](BloscProofs/ZstdHufAndSeq.lean)
- `src/{shuffle,zlib,zstd}/simd_neon.rs` (ARM64 NEON 16-element shuffle/bitshuffle, Adler-32, and wild-copy) → [`BloscProofs/Neon.lean`](BloscProofs/Neon.lean)
- `src/{shuffle,zlib,zstd}/simd_wasm128.rs` (WebAssembly `simd128` 32-bit `usize` non-overflow, tile bounds, and `u8x16_swizzle` wild-copy) → [`BloscProofs/Wasm128.lean`](BloscProofs/Wasm128.lean)

Excluded from `Cargo.toml`'s `include` list so the published crate tarball stays minimal.

## Scope & trust boundary

- **What this proves:** 111 named theorems (`0 sorry`, zero custom axioms) covering the arithmetic behind the `unsafe` SIMD kernels — wild-copy slack margins, FSE state transitions, Huffman sentinel/bit budgets, shuffle plane offsets, `u32` modulo-64 DEFLATE bit counters, and 32-bit/64-bit wrapping distance guards — for **all** input sizes, without Kani's finite buffer/unwind bounds.
- **What this does not prove:** these files model the invariants directly in Lean; there is **no mechanical extraction or refinement proof** linking them to the Rust source, and neither Kani nor fuzzing compares Lean definitions against Rust. Kani ([`src/kani_proofs.rs`](../../src/kani_proofs.rs)) and differential fuzzing under AddressSanitizer provide independent checks on the compiled Rust implementation itself.

## Building & checking axioms

With Lean 4.36.0 (`elan` / `lake`) installed:

```sh
cd proofs/lean
lake build
lake env lean check_axioms.lean
```

Every theorem compiles with zero `sorry`s, zero warnings, and only standard Lean core axioms (`propext`, `Classical.choice`, `Quot.sound`, or none for kernel-checked `decide` proofs).
