# `blosc-decode`

**Pure-Rust decoder for Blosc 1.x containers** (`#![forbid(unsafe_code)]` by default; optional `simd` feature for runtime-dispatched AVX2) (the format written by `c-blosc`, `numcodecs.Blosc`, and Zarr v2/v3 `blosc` codecs). No C toolchain required; builds for `wasm32-unknown-unknown`. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io.

## What it does

- **Compressors:** `blosclz` (in-crate), `lz4` / `lz4hc` (vendored safe block decoder matching `lz4` 1.10.0 acceptance rules, except that it rejects the spec-invalid zero match offset that `LZ4_decompress_safe` decodes as zeros), `zlib` (in-crate 1-shot RFC 1950/1951 decoder), and `zstd` (in-crate 1-shot RFC 8878 decoder).
- **Filters:** byte `shuffle` and `bitshuffle` (split and non-split blocks), also exposed directly in `shuffle::*`.
- **Hostile-input bounds:** before allocating, checks the declared output size (default cap 128 MiB) and an upper-bound estimate of total working memory — output, one block of filter scratch, and sub-codec workspace such as the zstd window (default cap 256 MiB) — against `DecodeLimits`, and validates the whole block-offset/stream table. zstd frames may not declare a window larger than their stream needs.
- **c-blosc version policy:** like c-blosc 1.x, non-empty buffers must carry format version 2 and compressed buffers sub-codec version 1; anything else is `Error::Unsupported`.
- **Partial reads:** `Chunk` decodes individual blocks, and `Chunk::open_prefix` opens a chunk from a prefix of it, saying exactly how many bytes it needs (`PrefixOpen::NeedMore { min_len }`) when the prefix is too short.
- **Structured errors:** `Error`, `HeaderError` and `Unsupported` are `Copy`, allocation-free enums to match on; `lz4::Error` tells a malformed block from one that does not fit the output.

## Cargo features

| Feature | Default | Effect |
|---------|---------|--------|
| `std`   | yes     | Link `std`. Without it the crate is `no_std + alloc`. |
| `zlib`  | yes     | `zlib` sub-codec (in-crate RFC 1950/1951 decoder; works without `std`). |
| `zstd`  | yes     | `zstd` sub-codec (in-crate RFC 8878 decoder; works without `std`). |
| `simd`  | no      | Runtime-dispatched AVX2 SIMD for `shuffle`/`bitshuffle` on `x86_64` (opt-in `unsafe`). |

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

    // Inspect the header without decoding.
    assert_eq!(Header::parse(&buf[..Header::LEN])?.nbytes(), 3);

    // Block-by-block decoding from a prefix of a chunk.
    match Chunk::open_prefix(&buf[..8], buf.len(), DecodeLimits::default())? {
        PrefixOpen::NeedMore { min_len } => assert_eq!(min_len, Header::LEN),
        PrefixOpen::Ready(_) => unreachable!(),
    }
    let chunk = Chunk::open(&buf, DecodeLimits::default())?;
    let mut out = [0u8; 3];
    chunk.decode_block_into(0, &mut out, &mut Scratch::new())?;
    assert_eq!(&out, b"abc");
    Ok(())
}
```

## What this is not

- **Decode-only, Blosc 1.x only.** No encoder, no Blosc2, no `snappy` sub-codec, and the reserved `BLOSC_DODELTA` flag is rejected with an error.
- **Single-threaded decode only.** Enable the opt-in `simd` feature on `x86_64` for runtime-dispatched AVX2 `shuffle`/`bitshuffle` kernels (matching or beating single-threaded `c-blosc` in portable builds); if you need encoding, multi-threaded decoding, or Blosc2, wrap `c-blosc2`.
- **No Zarr `scientific` filters** (`fixedscaleoffset`, `quantize`, `bitround`, etc.) — kept out to avoid pulling in Zarr metadata/dtype conventions.

## License

[MIT](LICENSE)
