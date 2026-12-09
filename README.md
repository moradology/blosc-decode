# `blosc-decode`

**Pure-Rust, `#![forbid(unsafe_code)]` decoder for Blosc 1.x containers** (the format written by `c-blosc`, `numcodecs.Blosc`, and Zarr v2/v3 `blosc` codecs). No C toolchain required; builds for `wasm32-unknown-unknown`. Extracted from [cogzilla](https://github.com/moradology/cogzilla).

Not yet published to crates.io.

## What it does

- **Compressors:** `blosclz` (in-crate), `lz4` / `lz4hc` (vendored safe block decoder matching `lz4` 1.10.0 acceptance rules), `zlib` (`flate2` with `zlib-rs`), and `zstd` (`ruzstd`).
- **Filters:** byte `shuffle` and `bitshuffle` (split and non-split blocks), also exposed directly in `shuffle::*`.
- **Hostile-input bounds:** checks the header's declared output size against an explicit cap (default `DEFAULT_MAX_DECODED_BYTES` = 128 MiB) before allocating.
- **Partial reads:** `BloscBlockDecoder` and `open_prefix` decode individual blocks from a prefix of a chunk.

## Example

```rust
use blosc_decode::{BloscError, decompress, decompress_with_limit};

fn main() -> Result<(), BloscError> {
    let mut buf = vec![2u8, 1, 0x02, 1]; // version, versionlz, MEMCPYED, typesize
    buf.extend_from_slice(&3u32.to_le_bytes()); // nbytes
    buf.extend_from_slice(&3u32.to_le_bytes()); // blocksize
    buf.extend_from_slice(&19u32.to_le_bytes()); // cbytes
    buf.extend_from_slice(b"abc");

    assert_eq!(decompress(&buf)?, b"abc");
    assert_eq!(decompress_with_limit(&buf, 1 << 20)?, b"abc");
    Ok(())
}
```

## What this is not

- **Decode-only, Blosc 1.x only.** No encoder, no Blosc2, no `snappy` sub-codec, and the reserved `BLOSC_DODELTA` flag is rejected with an error.
- **Slower than C SIMD.** If you are on native targets and want maximum throughput or encoding, wrap `c-blosc2`. Use this when you need to read Blosc chunks on `wasm32` or without a C build.
- **No Zarr `scientific` filters** (`fixedscaleoffset`, `quantize`, `bitround`, etc.) — kept out to avoid pulling in Zarr metadata/dtype conventions.

## License

[MIT](LICENSE)
