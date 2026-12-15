# `blosc-decode`

[![CI](https://github.com/moradology/blosc-decode/actions/workflows/ci.yml/badge.svg)](https://github.com/moradology/blosc-decode/actions/workflows/ci.yml)
[![Lean 4](https://img.shields.io/badge/Lean%204-111%20theorems%20(0%20sorry)-blueviolet)](https://github.com/moradology/blosc-decode/tree/main/proofs/lean/)
[![Kani](https://img.shields.io/badge/Kani-56%20harnesses-brightgreen)](src/kani_proofs.rs)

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

    // 2. Reusable scratch + caller-owned output: no steady-state allocation on ordered chunks.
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
            PrefixOpen::Ready(_) => break, // header + offset table present; per-block streams checked on decode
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
- **Bounded work on untrusted input:** before allocating, checks the declared output size (default 128 MiB) and an upper-bound estimate of total working memory — output, one block of filter scratch, and a fixed 256 KiB sub-codec workspace estimate (default 256.25 MiB) — against `DecodeLimits`, and validates the block-offset table bounds. zstd frames may not declare a window larger than their stream needs.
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
| `simd`  | no      | Opt-in `unsafe` SIMD kernels on 64-bit `x86_64` (AVX2/BMI1/BMI2), 64-bit `aarch64` (NEON), and `wasm32` (`simd128`) for `shuffle`, `bitshuffle`, `zlib` (Adler-32 and DEFLATE fastloop), and `zstd` (4-stream Huffman and sequence execution). On `x86_64`, uses runtime CPU detection with `std`, or `-C target-feature=+avx2` (shuffle/Adler-32), `+avx2,+bmi2` (DEFLATE fastloop), and `+avx2,+bmi1,+bmi2` (zstd) without `std` (falling back to portable code otherwise). On `aarch64`, NEON is baseline; on `wasm32`, `simd128` is activated with `-C target-feature=+simd128` (both work in `no_std`). |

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

## Verification & safety

By default (and with `--no-default-features`), the library crate compiles with `#![forbid(unsafe_code)]`, so no `unsafe` is compiled. Enabling `--features simd` adds `unsafe` SIMD kernels for `x86_64` (AVX2/BMI1/BMI2), `aarch64` (NEON), and `wasm32` (`simd128`), along with `unsafe` dispatch sites guarded by runtime feature detection, bounds checks, and `// SAFETY:` contracts. Under `cfg(kani)` only, [`src/kani_proofs.rs`](src/kani_proofs.rs) and the Kani intrinsic shims in [`src/simd_intrinsics.rs`](src/simd_intrinsics.rs) also contain `unsafe`; in normal `--features simd` builds `src/simd_intrinsics.rs` re-exports `core::arch` directly.

We verify the `simd` kernels with three complementary layers: Kani on the Rust code itself, Lean 4 on the unbounded bounds math, and differential fuzzing against reference C/Rust decoders.

### Kani proves ([`src/kani_proofs.rs`](src/kani_proofs.rs))

CI runs 56 Kani harnesses on the actual Rust code (with `#[cfg(kani)]` shims that preserve exact load/store widths, alignment, `bzhi`, byte-shuffle/swizzle, and broadcasts while stubbing out data-only vector arithmetic):

- **DEFLATE table entry packing:** for every valid literal/length symbol (`0..=285`), distance symbol (`0..=29`), and code length (`1..=15`), `make_litlen_entry` and `make_offset_entry` pack and unpack the expected flags, code lengths, extra-bit counts, and bounded match lengths (`3..=258`) / distances (`1..=32768`).
- **Short-distance copy tables:** for every match distance `1..=15` and lane `0..=15`, the `x86_64` zlib shuffle table selects `lane % distance`, and its step is the largest multiple of `distance` that fits in 16 bytes.
- **Zstd FSE lookup transitions:** for every supported table log (`0..=9`) and valid counter, indexing `FSE_NEXT_LUT` produces a next state strictly inside the table (`< 2^L`).
- **Zstd repeat-offset logic:** `resolve_offset` updates `[rep0, rep1, rep2]` per RFC 8878 for all valid offset codes (`0..=31`) and rejects offset `0` via `offset.wrapping_sub(1) < max_lookback`.
- **DEFLATE SIMD match copies & fastloops:** across all 3 SIMD backends, `copy_match_*` stays inside the output buffer and advances the cursor by `length` for every match length `3..=258` and distance `1..=out_pos` (up to 70 bytes of history); the DEFLATE fastloop harnesses execute the main decoding loop (single/double literals, subtable pointers, matches, EOB, and invalid-distance rejection) without out-of-bounds access or overflow.
- **Bounded memory safety on SIMD kernels:** within each harness's fixed buffer sizes and loop limits, byte-unshuffle (`2, 4, 8, 16`), bit-plane transpose, tiled bitshuffle (`2, 4`), Adler-32, exact-sized long literal copies (`32/64/96/128` B backing arrays), 2-sequence zstd execution (including the `> 31` long-bit path and tail fallback), and mixed-width 4-stream Huffman X1/X2 make no out-of-bounds reads/writes, misaligned loads, panics, or integer overflows.

**Kani limits:** all 56 harnesses run on 64-bit `x86_64` (so `wasm128` is not symbolically executed with 32-bit `usize`), buffers and loop counts are finite, and the fastloop/sequence harnesses use synthetic valid tables rather than running the full table builders.

### Lean 4 proves ([`proofs/lean/`](https://github.com/moradology/blosc-decode/tree/main/proofs/lean/))

We covered the bounds and arithmetic behind all `unsafe` SIMD kernels in Lean 4 (111 theorems, zero `sorry`s, zero external dependencies, only standard Lean axioms `propext`, `Classical.choice`, `Quot.sound`, audited in CI by `check_axioms.lean`). Many of those are straightforward tile/offset bookkeeping; the non-trivial proofs are:

- **DEFLATE bit-buffer & wild-copy margins:** `u32` wrapping subtraction of packed entries preserves the low-6-bit bit count (`(bits - entry) & 63 == (bits & 63) - (entry & 0xFF)`); every refill restores `56..=63` valid bits via `bits | 56` and advances by `((!bits) & 63) >> 3 <= 7` bytes; every modeled literal/length/distance path (including subtables) has enough bits without underflowing and keeps its post-match 8-byte refill load within 13 bytes of loop start (`<= 33`); and every match copy (including stores that overshoot the match length) stays inside the 354-byte output margin.
- **Adler-32 chunk overflow limits:** for chunks up to 5,504 bytes (172 × 32-byte or 344 × 16-byte blocks), the modeled prefix-sum accumulators, lane sums, horizontal sums, and unreduced `s2` stay below their 16-bit and 32-bit integer limits.
- **Zstd FSE table math:** for all 2,036 valid `(table_log, counter)` pairs (`0 <= L <= 9`), the packed `FSE_NEXT_LUT` formula matches the direct formula; starting from any valid state, any number of valid transitions stays `< 2^L` (so unmasked table reads stay in bounds); and the sequence backward-reload model preserves `br_bits <= 64` whenever another raw SIMD reload can run (`br_ptr >= 8`).
- **Zstd 4-stream Huffman sentinel bit:** in a 64-bit word initialized with `word | 1`, an initial shift `<= 7` followed by 5 table shifts `<= 11` keeps the sentinel bit below the 11-bit lookup window through step 4 (`51 < 53`) and inside the register through step 5 (`62 < 64`), so `trailing_zeros()` recovers the exact consumed bits and moves the input cursor back by at most 7 bytes.
- **Zstd & DEFLATE wrapping distance guards and overlapping copies:** `dist.wrapping_sub(1) < limit` on 64-bit and 32-bit unsigned integers is equivalent to `1 <= dist <= limit` (rejecting `dist == 0`); overlapping vector match reads stay within already-written bytes; and zstd literal/match wild copies stay inside the 64-byte output slack.
- **WebAssembly 32-bit `usize` non-overflow:** for slices up to `isize::MAX` (`2^31 - 1`), RFC 8878 sequence length additions (`lit_len <= 131,071`, `match_len <= 131,074`) and modeled SIMD offsets do not wrap a 32-bit `usize`.

**Lean limits:** Lean proves properties of standalone mathematical formulas, **not** the Rust source code directly. There is no mechanical extraction or refinement proof—if the Rust implementation drifts from a modeled formula, Lean will not detect it.

### What neither Kani nor Lean proves

- **Byte-for-byte decoding correctness:** neither proves that decoded output matches the Blosc, DEFLATE, Zstd, or Adler-32 specifications, or that every malformed input is rejected.
- **Full end-to-end safety:** neither proves that the Rust Huffman/FSE table builders always emit the table invariants assumed by the fastloops, or that every public API call upholds every internal precondition.
- **Compiler & hardware:** neither verifies LLVM codegen or CPU instruction execution.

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
