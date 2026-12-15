# `blosc-decode`

[![CI](https://github.com/moradology/blosc-decode/actions/workflows/ci.yml/badge.svg)](https://github.com/moradology/blosc-decode/actions/workflows/ci.yml)
[![Lean 4](https://img.shields.io/badge/Lean%204-108%20theorems%20(0%20sorry)-blueviolet)](https://github.com/moradology/blosc-decode/tree/main/proofs/lean/)
[![Kani](https://img.shields.io/badge/Kani-53%20harnesses-brightgreen)](src/kani_proofs.rs)

Pure-Rust decoder for Blosc 1.x containers — the format written by `c-blosc`, `numcodecs.Blosc`, and Zarr v2/v3 `blosc` codecs. Zero runtime dependencies, `#![forbid(unsafe_code)]` by default, `no_std + alloc` compatible, and builds for `wasm32-unknown-unknown`. An opt-in `simd` feature adds `x86_64` AVX2/BMI1/BMI2, `aarch64` NEON, and `wasm32` `simd128` kernels.

**Built for untrusted, remote data:** `Chunk::open_prefix` returns `PrefixOpen::NeedMore { min_len }` so you can open a chunk from ranged object-storage reads (S3/GCS/HTTP) fetching exactly the bytes needed; `DecodeLimits` caps output *and* estimated working memory before anything is allocated; and short or undersized buffers produce errors, never panics or out-of-bounds access.

Useful wherever Blosc-compressed chunks need to be read without a C toolchain: Zarr readers, browser/WASM viewers for gridded geospatial and scientific data, and embedded or `no_std` targets.

Extracted from [cogzilla](https://github.com/moradology/cogzilla).

## Example

```toml
[dependencies]
blosc-decode = "0.2"
```

```rust
use blosc_decode::{Chunk, DecodeLimits, Error, PrefixOpen, Scratch, decompress};

// A 24-byte Blosc 1.x chunk: 16-byte header + 8 stored (MEMCPYED) bytes.
// Real chunks from c-blosc / numcodecs / Zarr work the same way.
const CHUNK: [u8; 24] = [
    2, 1, 0x02, 1,         // version, versionlz, flags (MEMCPYED), typesize
    8, 0, 0, 0,            // nbytes
    8, 0, 0, 0,            // blocksize
    24, 0, 0, 0,           // cbytes
    b'b', b'l', b'o', b's', b'c', b'-', b'r', b's',
];

fn main() -> Result<(), Error> {
    // 1. One-shot: allocates and returns the decoded bytes (default limits).
    assert_eq!(decompress(&CHUNK)?, b"blosc-rs");

    // 2. Reusable scratch + caller-owned output: no steady-state allocation.
    let mut scratch = Scratch::new();
    let mut out = [0u8; 8];
    let n = scratch.decompress_into(&CHUNK, &mut out)?;
    assert_eq!(&out[..n], b"blosc-rs");

    // 3. Block-level access to a chunk.
    let chunk = Chunk::open(&CHUNK, DecodeLimits::default())?;
    chunk.decode_block_into(0, &mut out, &mut scratch)?;
    assert_eq!(&out, b"blosc-rs");

    // 4. Ranged reads: open from only the bytes fetched so far. `NeedMore`
    //    reports the exact byte count to fetch next; no over-reading.
    let mut have = 4;
    loop {
        match Chunk::open_prefix(&CHUNK[..have], CHUNK.len(), DecodeLimits::default())? {
            PrefixOpen::NeedMore { min_len } => have = min_len, // ranged GET for `min_len` bytes
            PrefixOpen::Ready(_) => break, // header + block-offset table validated against limits
        }
    }
    // Fetch the blocks you need (here: the whole chunk), then decode them.
    let chunk = Chunk::open(&CHUNK, DecodeLimits::default())?;
    chunk.decode_block_into(0, &mut out, &mut scratch)?;
    assert_eq!(&out, b"blosc-rs");
    Ok(())
}
```

## Streaming input

Feed arbitrary fragments, including partial header and offset words. The sink
receives blocks in physical order. Use each decoded byte range to place its
data, since parallel writers can permute blocks.

```rust
use blosc_decode::{DecodeLimits, StreamingBloscDecoder};

let chunk = [2, 1, 2, 1, 8, 0, 0, 0, 4, 0, 0, 0, 24, 0, 0, 0,
             0, 1, 2, 3, 4, 5, 6, 7];
let mut decoder = StreamingBloscDecoder::new(
    DecodeLimits::new(1 << 30).with_max_working_bytes(8 << 20)
);
let mut window = [0; 3]; // keep only decoded bytes 3..6
for part in chunk.chunks(3) {
    let consumed = decoder.push(part, |range, bytes| {
        let lo = range.start.max(3);
        let hi = range.end.min(6);
        if lo < hi {
            window[lo-3..hi-3].copy_from_slice(&bytes[lo-range.start..hi-range.start]);
        }
        Ok(())
    })?;
    assert_eq!(consumed, part.len());
}
assert_eq!(decoder.finish()?, 8);
assert_eq!(window, [3, 4, 5]);
decoder.reset(); // reuse allocations for the next chunk
# Ok::<(), blosc_decode::Error>(())
```

Use `push_into` with a full caller-owned destination to skip the sink buffer.
Both methods stop at `cbytes` and return input consumed. Check `finish()` at EOF.
A later error leaves previously delivered blocks intact. Reset before retrying.

The working limit covers filter and built-in codec scratch, one block of sink
output, fragmented input (up to twice the decoded block length plus 64 bytes),
and 8 bytes per compressed block for the offset and index. Complete blocks
borrow input directly. Set the working limit explicitly for tight budgets,
especially for fragmented single-block chunks. For range reads with no internal
table, use `Header::block_compressed_range` and `Header::decode_block_slice_into`.

Implement `CodecProvider` to share a decoder with other formats. Pass it to
`push_with_codec` or `push_into_with_codec` from the first fragment. Return
`None` to fall back to the built-in codec. With Cargo features disabled, supply
the corresponding decoder yourself. For disjoint blocks, pair
`Header::parse_for_external_codec` with `Header::decode_block_slice_into_with_codec`.

## What it does

- **Compressors:** `blosclz`, `lz4` / `lz4hc` (matching `lz4` 1.10.0 acceptance rules, except that spec-invalid zero match offsets are rejected (C `LZ4_decompress_safe` 1.10.0 reads from the unwritten destination position)), `zlib` (1-shot RFC 1950/1951), and `zstd` (1-shot RFC 8878). All codecs are implemented in-crate with no C dependencies.
- **Filters:** byte `shuffle` and `bitshuffle` (split and non-split blocks), also exposed directly under `shuffle::*`.
- **Bounded work on untrusted input:** before allocating, checks the declared output size (default 128 MiB) and an upper-bound estimate of total working memory — output, one block of filter scratch, and sub-codec workspace such as the zstd window (default 256 MiB) — against `DecodeLimits`, and validates the full block-offset table. zstd frames may not declare a window larger than their stream needs.
- **c-blosc version policy:** like `c-blosc` 1.x, non-empty buffers must carry format version 2 and compressed buffers sub-codec version 1; anything else returns `Error::Unsupported`.
- **Partial reads:** `Chunk` decodes individual blocks, and `Chunk::open_prefix` opens a chunk from a prefix, returning `PrefixOpen::NeedMore { min_len }` with the exact minimum byte count when the prefix is too short.
- **Standalone codecs:** `blosc_decode::zstd` (RFC 8878, including concatenated and skippable frames) and `blosc_decode::zlib` (RFC 1950) expose the decoders directly with reusable scratch workspaces for formats such as Parquet, Zarr, or TIFF.
- **Structured errors:** `Error`, `HeaderError`, and `Unsupported` are `Copy`, allocation-free enums; `lz4::Error` distinguishes a malformed block from an undersized output buffer.

## Cargo features

| Feature | Default | Effect |
|---------|---------|--------|
| `std`   | yes     | Link `std`. Without it, the crate is `no_std + alloc`. |
| `zlib`  | yes     | In-crate RFC 1950/1951 `zlib` decoder (works without `std`). |
| `zstd`  | yes     | In-crate RFC 8878 `zstd` decoder (works without `std`). |
| `simd`  | no      | Opt-in `unsafe` SIMD kernels on 64-bit `x86_64` (AVX2/BMI1/BMI2), 64-bit `aarch64` (NEON), and `wasm32` (`simd128`) for `shuffle`, `bitshuffle`, `zlib` (Adler-32 and DEFLATE fastloop), and `zstd` (4-stream Huffman and sequence execution). On `x86_64`, uses runtime CPU detection with `std`, or `-C target-feature=+avx2` without `std` (falling back to portable code otherwise). On `aarch64`, NEON is baseline; on `wasm32`, `simd128` is activated with `-C target-feature=+simd128` (both work in `no_std`). |

`blosclz`, `lz4`/`lz4hc`, and both shuffle filters are always built. A WASM build that only needs `lz4`/`blosclz` can use `default-features = false`. Buffers requiring a disabled sub-codec fail with `Error::Unsupported(Unsupported::CodecDisabled(_))`.

MSRV: Rust 1.88. CI covers stable, 1.88, `ubuntu-24.04-arm`, `wasm32-unknown-unknown`, and `thumbv7em-none-eabihf` (`no_std + alloc`).

## Standalone `zstd` and `zlib`

With the default `zstd` feature:

```rust
# #[cfg(not(feature = "zstd"))]
# fn main() {}
# #[cfg(feature = "zstd")]
use blosc_decode::zstd::{self, ZstdScratch};

# #[cfg(feature = "zstd")]
fn main() -> Result<(), zstd::Error> {
    // A frame declaring a 5-byte content size: a raw block "hi", then an RLE block "!!!".
    let frame = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 5, 0x10, 0, 0, b'h', b'i', 0x1B, 0, 0, b'!'];
    const MAX_WINDOW: usize = 8 << 20; // reject frames that declare a larger window
    const MAX_OUTPUT: usize = 16 << 20; // limit output to 16 MiB

    let size = zstd::validate_frame_header(&frame, MAX_WINDOW)?.content_size().unwrap_or(0);
    let size = usize::try_from(size).ok().filter(|&n| n <= MAX_OUTPUT).ok_or(zstd::Error::OutputTooSmall)?;
    let mut out = vec![0u8; size];
    let mut scratch = ZstdScratch::new(); // reuse across frames: no allocations once warm
    let n = zstd::decompress_into(&frame, &mut out, MAX_WINDOW, &mut scratch)?;
    assert_eq!(&out[..n], b"hi!!!");
    Ok(())
}
```

`zstd::decompress_frames_into` accepts concatenated frames and skips skippable frames; `zlib::decompress_into` takes a `zlib::ZlibScratch` and `zlib::adler32` exposes the checksum. Both error types are `#[non_exhaustive]`, `Copy`, `Hash`, and implement `core::error::Error`. `ZstdScratch::shrink_to` caps retained memory like `Scratch::shrink_to`.

## Non-goals

- **Decode-only, Blosc 1.x only.** No encoder, no Blosc2, no `snappy` sub-codec, and the reserved `BLOSC_DODELTA` flag is rejected.
- **Single-threaded decode only.** If you need encoding, multi-threaded decoding, or Blosc2, use `c-blosc2`.
- **No Zarr `scientific` filters** (`fixedscaleoffset`, `quantize`, `bitround`, etc.) — kept out to avoid coupling to Zarr metadata and dtype conventions.

## Verification & trust boundaries

By default (and with `--no-default-features`), the library crate compiles with `#![forbid(unsafe_code)]`, so no `unsafe` is compiled. With `--features simd`, library `unsafe` appears in two places: the SIMD kernels themselves, on 64-bit `x86_64` (`src/shuffle/simd.rs`, `src/zlib/simd.rs`, `src/zstd/simd.rs`), 64-bit `aarch64` (`src/shuffle/simd_neon.rs`, `src/zlib/simd_neon.rs`, `src/zstd/simd_neon.rs`), and `wasm32` (`src/shuffle/simd_wasm128.rs`, `src/zlib/simd_wasm128.rs`, `src/zstd/simd_wasm128.rs`); and the `unsafe { ... }` blocks that dispatch to them from the portable code in `src/shuffle.rs`, `src/zlib.rs`, and `src/zstd.rs`. Dispatch sites document their safety requirements with `// SAFETY:` comments, and preconditions are established through runtime feature detection, bounds checks, construction invariants, and release-mode `assert!`s. Under `cfg(kani)` only, `src/kani_proofs.rs` (the proof harnesses) and the Kani intrinsic shims in `src/simd_intrinsics.rs` also contain `unsafe`; in normal `--features simd` builds `src/simd_intrinsics.rs` just re-exports `core::arch` and `src/kani_proofs.rs` is not compiled. (Separate from the library crate, `tests/zero_alloc.rs` and the fuzz targets use `unsafe` for `GlobalAlloc` / FFI oracle harnesses.)

The `simd` code is covered by three complementary checks, each with explicit limits:

### Kani ([`src/kani_proofs.rs`](src/kani_proofs.rs))
- **How it runs:** 53 harnesses run in CI via `cargo kani --all-features` (5 table/packing helpers + 16 `x86_64` AVX2/BMI2 harnesses + 16 `aarch64` NEON harnesses + 16 `wasm32` `simd128` harnesses). Under `#[cfg(kani)]`, [`src/simd_intrinsics.rs`](src/simd_intrinsics.rs) replaces `core::arch::x86_64`, `core::arch::aarch64`, and `core::arch::wasm32` intrinsics with exact-width memory and alignment shims (`read_unaligned`/`write_unaligned` on `[u8; 8]`, `[u8; 16]`, and `[u8; 32]`, 16-byte-aligned `read::<__m128i>` for `_mm_load_si128`, and exact `_bzhi_u64` / `_mm_shuffle_epi8` / `vqtbl1q_u8` / `u8x16_swizzle` / `u8x16_shuffle` / broadcast semantics). Non-Kani builds re-export `core::arch::x86_64::*`, `core::arch::aarch64::*`, and `core::arch::wasm32::*` directly with no wrapper.
- **What Kani proves:** absence of out-of-bounds pointer reads/writes, alignment violations, out-of-bounds slice indexing, panics, and integer overflow when symbolically executing the actual `unsafe` kernels across `shuffle`, `zlib`, and `zstd` (`x86_64` AVX2, `aarch64` NEON, and `wasm32` `simd128`) **within each harness's finite buffer sizes and loop unwind bounds**.
- **What Kani does not prove:** inputs larger than the per-harness buffer/unwind bounds, RFC/byte-for-byte functional equivalence of decoded output, LLVM `x86_64`/`aarch64`/`wasm32` code generation, or CPU microarchitecture.

### Lean 4 ([`proofs/lean/`](https://github.com/moradology/blosc-decode/tree/main/proofs/lean/))
- **How it runs:** 108 theorems (`0 sorry`, zero external dependencies, axiom-audited in CI with `lake build && lake env lean check_axioms.lean`).
- **What Lean proves:** unbounded mathematical invariants for arbitrary input sizes beyond Kani's finite unwind bounds — wild-copy slack margins, FSE state-table bounds, Huffman bit-budget bounds, shuffle plane arithmetic, and modulo-64 bit-counter equivalence.
- **What Lean does not prove:** **there is no mechanical extraction or refinement proof connecting the Lean model to the Rust source.** If the Rust implementation drifts from the modeled formulas, Lean alone will not detect it; Kani and differential testing cover the Rust code itself.

### Differential testing & fuzzing ([`fuzz/`](https://github.com/moradology/blosc-decode/blob/main/fuzz/README.md))
- Unit, integration, and oracle tests compare decoded output and rejection behavior against `c-blosc`, `libzstd`, `ruzstd`, `flate2`/`zlib`, and `lz4` 1.10.0.
- Nine `libFuzzer` + AddressSanitizer targets run in CI (`fuzz-smoke`), including differential fuzzing against C `libzstd`, `ruzstd`, `zlib`, `gzip`, `lz4`, and scalar `shuffle`/`bitshuffle` references under `--features simd`.

## Known oracle disagreements

Every intentional disagreement between `blosc-decode` and a C reference oracle is a case where the C decoder is more permissive and `blosc-decode` rejects (never the reverse):

| Case | Spec | `blosc-decode` | C oracle | Pinned by |
|------|------|----------------|----------|-----------|
| **LZ4 match offset `0`** | Invalid per LZ4 Block Format | `Err(lz4::Error::Malformed)` | C `LZ4_decompress_safe` (1.10.0) copies from the unwritten destination pointer `op` | `lz4::tests::malformed_zero_offset_fastloop_and_safe_path`, `tests/lz4_roundtrip_and_malformed.rs::zero_match_offset_is_rejected`, `fuzz/fuzz_targets/raw_lz4.rs` |
| **zstd 4-stream Huffman unconsumed trailing bits** | Invalid per RFC 8878 §4.2.2 | `Err(zstd::Error::Malformed)` (agrees with `ruzstd`) | C `libzstd` 1.5.7 `HUF_decompress4X{1,2}_usingDTable_internal_fast` omits `BIT_endOfDStream` (fixed upstream on `facebook/zstd` `dev`) | `zstd::tests::rejects_huf_4stream_unconsumed_trailing_bits`, `fuzz/fuzz_targets/zstd_diff.rs` |
| **zstd truncated FSE table (`previous0` rewind)** | Invalid per RFC 8878 §4.1.1 | `Err(zstd::Error::Malformed)` (agrees with `ruzstd`) | C `libzstd` 1.5.7 `FSE_readNCount_body` (`entropy_common.c:125`) masks `bitCount &= 31` when `ip == iend - 4`, rewinding 32 bits instead of rejecting | `fuzz/fuzz_targets/zstd_adversarial.rs`, `fuzz/fuzz_targets/zstd_diff.rs` |
| **zstd single-segment `fcs > max_window`** | `window_size == fcs` (RFC 8878 §3.1.1.1.1.2) | `Err(zstd::Error::WindowTooLarge)` whenever `window_size > max_window` | C `ZSTD_decompressStream` skips `ZSTD_d_windowLogMax` on single-segment frames when `dst.len() >= fcs` (no streaming ring buffer allocated) | `zstd::tests::rejects_single_segment_fcs_exceeding_max_window`, `fuzz/fuzz_targets/zstd_adversarial.rs` |
| **zstd match offset `> Window_Size`** | `Window_Size` bound (RFC 8878 §3.1.1.4; inclusive `<= Window_Size`) | `Err(zstd::Error::Malformed)` whenever `offset > match_start.min(window_size)` | C `ZSTD_decompressStream` allows `Window_Size < offset <= out_pos` when historical bytes remain in the output buffer or `windowSize + blockSizeMax` streaming ring buffer | `zstd::tests::rejects_offset_exceeding_window_size_per_rfc8878`, `fuzz/fuzz_targets/zstd_adversarial.rs` |

## License

[MIT](LICENSE). See [NOTICE](NOTICE) for attribution of the Blosc format (c-blosc, BSD-3-Clause).

Maintainers: see [RELEASING.md](https://github.com/moradology/blosc-decode/blob/main/RELEASING.md) for release verification.
