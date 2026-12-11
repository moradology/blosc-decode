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

- **What this proves:** 108 theorems (`0 sorry`, zero custom axioms) proving that the modeled arithmetic — wild-copy slack margins, FSE state transitions, Huffman bit budgets, shuffle plane offsets, and modulo-64 bit counters — holds for **all** input sizes, without Kani's finite buffer/unwind bounds.
- **What this does not prove:** these files model the invariants directly in Lean; there is **no mechanical extraction or refinement proof** linking them to the Rust source. Correspondence with the actual `unsafe` Rust code is checked separately by [Kani](../../src/kani_proofs.rs) (bounded symbolic execution of the real kernels via `#[cfg(kani)]` memory shims) and by differential fuzzing under AddressSanitizer.

## Building & checking axioms

With Lean 4.36.0 (`elan` / `lake`) installed:

```sh
cd proofs/lean
lake build
lake env lean check_axioms.lean
```

Every theorem compiles with zero `sorry`s, zero warnings, and only standard Lean core axioms (`propext`, `Classical.choice`, `Quot.sound`, or none for kernel-checked `decide` proofs).
