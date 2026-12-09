# blosc-decode

Pure-Rust, `#![forbid(unsafe_code)]` decoder for **Blosc 1.x** containers — the format written by
c-blosc, `numcodecs.Blosc`, and the Zarr v2/v3 `blosc` codecs. No C dependencies; compiles to
`wasm32-unknown-unknown`.

## Supported

| Kind        | Supported                                                         |
|-------------|-------------------------------------------------------------------|
| Compressors | `blosclz`, `lz4` / `lz4hc`, `zlib`, `zstd`                        |
| Filters     | byte `shuffle`, `bitshuffle` (split and non-split block layouts) |
| Not supported | `snappy` sub-codec, the reserved delta flag (rejected with an error) |

Implementation: `blosclz` in-crate; `lz4` via a vendored safe block decoder matching lz4 1.10.0
acceptance rules; `zlib` via [`flate2`](https://crates.io/crates/flate2) (`zlib-rs` backend);
`zstd` via [`ruzstd`](https://crates.io/crates/ruzstd).

Decoded output size is bounded by an explicit limit (default 128 MiB,
`DEFAULT_MAX_DECODED_BYTES`), checked against the header *before* allocating, so hostile
headers can't trigger huge allocations.

## Quickstart

```rust
use blosc_decode::{decompress, decompress_with_limit, BloscError};

fn main() -> Result<(), BloscError> {
    // A "memcpy'd" Blosc buffer: 16-byte header + raw payload.
    let mut buf = vec![2u8, 1, 0x02, 1]; // version, versionlz, MEMCPYED flag, typesize
    buf.extend_from_slice(&3u32.to_le_bytes()); // nbytes
    buf.extend_from_slice(&3u32.to_le_bytes()); // blocksize
    buf.extend_from_slice(&19u32.to_le_bytes()); // cbytes
    buf.extend_from_slice(b"abc");

    assert_eq!(decompress(&buf)?, b"abc");                  // default 128 MiB cap
    assert_eq!(decompress_with_limit(&buf, 1 << 20)?, b"abc"); // explicit cap
    Ok(())
}
```

## API

- `decompress(&[u8]) -> Result<Vec<u8>, BloscError>`
- `decompress_with_limit(&[u8], max_decoded_bytes) -> Result<Vec<u8>, BloscError>`
- `BloscHeader::parse`, `BloscBlockDecoder` / `BloscScratch` — decode individual blocks
  (useful for partial reads); `open_prefix` works from a compressed prefix of a chunk.
- `shuffle::{unshuffle_bytes[_into], unbitshuffle_bytes[_into]}` — standalone inverse filters
  (also numcodecs `Shuffle`/`BitShuffle`).
- `lz4::decompress_into` — raw LZ4 block decoder (`#![forbid(unsafe_code)]`, `core`-only).

## WASM

Everything is safe Rust with pure-Rust dependencies, so
`cargo check --target wasm32-unknown-unknown` works (verified in CI).

## Scope

The numcodecs `scientific` filters (`fixedscaleoffset`, `delta`, `astype`, `quantize`,
`bitround`, …) are intentionally **not** included: in the source project they are tied to Zarr
metadata (JSON codec configs, dtype parsing, chunk keys), so the crate stays focused on
Blosc + shuffle/bitshuffle.

## License

MIT. The LZ4 block decoder is vendored from `cogzilla-lz4` (same author, MIT).
