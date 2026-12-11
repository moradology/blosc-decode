# `blosc-decode`

[![CI](https://github.com/moradology/blosc-decode/actions/workflows/ci.yml/badge.svg)](https://github.com/moradology/blosc-decode/actions/workflows/ci.yml)
[![Lean 4 Proofs](https://img.shields.io/badge/Lean%204-87%20theorems%20(0%20sorry)-blueviolet)](proofs/lean/)
[![Kani MIR Proofs](https://img.shields.io/badge/Kani-21%20harnesses-brightgreen)](src/kani_proofs.rs)

**Pure-Rust decoder for Blosc 1.x containers** (`#![forbid(unsafe_code)]` by default; optional `simd` feature for runtime-dispatched AVX2) (the format written by `c-blosc`, `numcodecs.Blosc`, and Zarr v2/v3 `blosc` codecs). No C toolchain required; builds for `wasm32-unknown-unknown`. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io.

## What it does

- **Compressors:** `blosclz` (in-crate), `lz4` / `lz4hc` (vendored safe block decoder matching `lz4` 1.10.0 acceptance rules, except that it rejects the spec-invalid zero match offset that `LZ4_decompress_safe` decodes as zeros), `zlib` (in-crate 1-shot RFC 1950/1951 decoder), and `zstd` (in-crate 1-shot RFC 8878 decoder).
- **Filters:** byte `shuffle` and `bitshuffle` (split and non-split blocks), also exposed directly in `shuffle::*`.
- **Hostile-input bounds:** before allocating, checks the declared output size (default cap 128 MiB) and an upper-bound estimate of total working memory — output, one block of filter scratch, and sub-codec workspace such as the zstd window (default cap 256 MiB) — against `DecodeLimits`, and validates the whole block-offset/stream table. zstd frames may not declare a window larger than their stream needs.
- **c-blosc version policy:** like c-blosc 1.x, non-empty buffers must carry format version 2 and compressed buffers sub-codec version 1; anything else is `Error::Unsupported`.
- **Partial reads:** `Chunk` decodes individual blocks, and `Chunk::open_prefix` opens a chunk from a prefix of it, saying exactly how many bytes it needs (`PrefixOpen::NeedMore { min_len }`) when the prefix is too short.
- **Standalone codecs:** `blosc_decode::zstd` (RFC 8878 frames, including concatenated and skippable frames) and `blosc_decode::zlib` (RFC 1950 streams) expose the in-crate decoders directly, with reusable allocation-free scratch workspaces, for formats such as Parquet, Zarr or TIFF that use these codecs without Blosc.
- **Structured errors:** `Error`, `HeaderError` and `Unsupported` are `Copy`, allocation-free enums to match on; `lz4::Error` tells a malformed block from one that does not fit the output.

## Cargo features

| Feature | Default | Effect |
|---------|---------|--------|
| `std`   | yes     | Link `std`. Without it the crate is `no_std + alloc`. |
| `zlib`  | yes     | `zlib` sub-codec (in-crate RFC 1950/1951 decoder; works without `std`). |
| `zstd`  | yes     | `zstd` sub-codec (in-crate RFC 8878 decoder; works without `std`). |
| `simd`  | no      | Runtime-dispatched AVX2 SIMD on `x86_64` for `shuffle`, `bitshuffle`, and `zlib` Adler-32 (opt-in `unsafe`). Without `std`, requires `-C target-feature=+avx2` at compile time (otherwise falls back to portable code). |

`blosclz`, `lz4`/`lz4hc` and both shuffle filters are always built. A WASM build that only needs `lz4`/`blosclz` can use `default-features = false`. Buffers that need a disabled sub-codec fail with `Error::Unsupported(Unsupported::CodecDisabled(_))`.

MSRV: Rust 1.88. CI covers stable, 1.88, `ubuntu-24.04-arm`, `wasm32-unknown-unknown` and a bare-metal `no_std` target.

## Example

```rust
use blosc_decode::{Chunk, DecodeLimits, Error, Header, PrefixOpen, Scratch, decompress, decompress_with};

fn main() -> Result<(), Error> {
    let mut buf = vec![2u8, 1, 0x02, 1]; // version, versionlz, MEMCPYED, typesize
    buf.extend_from_slice(&3u32.to_le_bytes()); // nbytes
    buf.extend_from_slice(&3u32.to_le_bytes()); // blocksize
    buf.extend_from_slice(&19u32.to_le_bytes()); // cbytes
    buf.extend_from_slice(b"abc");

    // Whole-buffer decoding, with default or explicit limits.
    assert_eq!(decompress(&buf)?, b"abc");
    assert_eq!(decompress_with(&buf, DecodeLimits::new(1 << 20))?, b"abc");

    // Reuse a `Scratch` across chunks for zero steady-state allocations.
    let mut scratch = Scratch::new();
    let mut out = [0u8; 3];
    for chunk_bytes in [&buf, &buf] {
        let n = scratch.decompress_into(chunk_bytes, &mut out)?;
        assert_eq!(&out[..n], b"abc");
    }
    scratch.shrink_to(1 << 20); // cap retained block staging memory while keeping codec tables

    // Inspect the header without decoding.
    let header = Header::parse(&buf[..Header::LEN])?;
    assert_eq!((header.nbytes(), header.nblocks()), (3, 1));

    // Block-by-block decoding from a prefix of a chunk.
    match Chunk::open_prefix(&buf[..8], buf.len(), DecodeLimits::default())? {
        PrefixOpen::NeedMore { min_len } => assert_eq!(min_len, Header::LEN),
        PrefixOpen::Ready(_) => unreachable!(),
    }
    let chunk = Chunk::open(&buf, DecodeLimits::default())?;
    chunk.decode_block_into(0, &mut out, &mut scratch)?;
    assert_eq!(&out, b"abc");
    Ok(())
}
```

## Standalone zstd and zlib

With the default `zstd` feature:

```rust,ignore
use blosc_decode::zstd::{self, ZstdScratch};

fn main() -> Result<(), zstd::Error> {
    // A frame declaring a 5-byte content size: a raw block "hi", then an RLE block "!!!".
    let frame = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 5, 0x10, 0, 0, b'h', b'i', 0x1B, 0, 0, b'!'];
    const MAX_WINDOW: usize = 8 << 20; // reject frames that declare a larger window

    let size = zstd::validate_frame_header(&frame, MAX_WINDOW)?.content_size().unwrap_or(0);
    let mut out = vec![0u8; size as usize];
    let mut scratch = ZstdScratch::new(); // reuse across frames: no allocations once warm
    let n = zstd::decompress_into(&frame, &mut out, MAX_WINDOW, &mut scratch)?;
    assert_eq!(&out[..n], b"hi!!!");
    Ok(())
}
```

`zstd::decompress_frames_into` accepts concatenated frames and skips skippable frames; `zlib::decompress_into` takes a `zlib::ZlibScratch` and `zlib::adler32` exposes the checksum. Both error types are `#[non_exhaustive]`, `Copy`, `Hash` and implement `core::error::Error`; `ZstdScratch::shrink_to` caps its retained memory like `Scratch::shrink_to`.

## What this is not

- **Decode-only, Blosc 1.x only.** No encoder, no Blosc2, no `snappy` sub-codec, and the reserved `BLOSC_DODELTA` flag is rejected with an error.
- **Single-threaded decode only.** Enable the opt-in `simd` feature on `x86_64` for runtime-dispatched AVX2 `shuffle`, `bitshuffle`, and `zlib` Adler-32 kernels (matching or beating single-threaded `c-blosc` in portable builds; in `no_std` builds, compile with `-C target-feature=+avx2` to enable AVX2); if you need encoding, multi-threaded decoding, or Blosc2, wrap `c-blosc2`.
- **No Zarr `scientific` filters** (`fixedscaleoffset`, `quantize`, `bitround`, etc.) — kept out to avoid pulling in Zarr metadata/dtype conventions.

## Formal verification & testing scope

By default (`--no-default-features` or default features), the crate compiles with `#![forbid(unsafe_code)]`. Opting into `--features simd` enables `unsafe` x86_64 AVX2/BMI1/BMI2 kernels in `src/shuffle/simd.rs`, `src/zlib/simd.rs`, and `src/zstd/simd.rs` (64-bit x86_64 only).

Verification is layered with explicit boundaries:

- **Kani MIR model checking ([`src/kani_proofs.rs`](src/kani_proofs.rs)):** 21 harnesses run in CI via `cargo kani --all-features --output-format terse -j`. Under `#[cfg(kani)]`, [`src/simd_intrinsics.rs`](src/simd_intrinsics.rs) replaces x86_64 SIMD intrinsics with exact-width memory and alignment shims (`read_unaligned::<[u8; 32]>`, `write_unaligned::<[u8; 32]>`, `read_unaligned::<[u8; 16]>`, `write_unaligned::<[u8; 16]>`, 16-byte-aligned `read::<__m128i>`, and exact `_bzhi_u64` / `_mm_shuffle_epi8` / broadcast semantics), while non-Kani builds re-export `core::arch::x86_64::*` directly with zero wrapper overhead. Kani/CBMC symbolically executes every `unsafe` kernel across `shuffle::simd`, `zlib::simd`, and `zstd::simd` (plus pure table/packing helpers) and checks pointer bounds, alignment, slice indexing, and arithmetic overflow **within each harness's finite buffer sizes and loop unwind bounds**.
- **Lean 4 proofs ([`proofs/lean/`](proofs/lean/)):** 87 machine-checked theorems (`0 sorry`, axiom-audited in CI) proving **unbounded** arithmetic invariants — wild-copy margins, FSE state-table bounds, Huffman bit-budget bounds, and modulo-64 bit-counter equivalence — for all input sizes, beyond Kani's finite unwind bounds.
- **What Kani and Lean 4 do *not* prove:** Kani does not verify unbounded stream lengths beyond its per-harness buffer/unwind bounds, LLVM x86_64 machine-code generation, or CPU microarchitecture. Those layers are covered by differential unit/integration tests against `flate2`, `ruzstd`, and `lz4_flex`, plus continuous `libFuzzer` + AddressSanitizer fuzzing under `--features simd`.

## License

[MIT](LICENSE)
