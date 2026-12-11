# Fuzzing `blosc-decode`

Requires nightly Rust and [`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz).

```sh
python3 -I fuzz/make_seeds.py            # build seed corpora from tests/fixtures
cd fuzz
cargo +nightly fuzz run frame_prefix corpus/frame_prefix
cargo +nightly fuzz run zstd_diff corpus/zstd_diff
```

(If your Cargo config sets a non-default build target, pass `--target x86_64-unknown-linux-gnu`.)

| Target | Input | Checks |
|--------|-------|--------|
| `frame_prefix` | 18-byte parameter header (limits, prefix cut, block order, dst tweak, canary) + Blosc frame | whole decode == block assembly; prefix blocks == whole-frame blocks; invalid indices and short destinations rejected without writes; canaries intact; working memory within `working_bytes_estimate()` and limits |
| `raw_lz4` | 4-byte LE `dst_capacity` + raw LZ4 block | acceptance, length, and output match C `LZ4_decompress_safe` (`lz4` 1.10.0) except spec-invalid zero offsets; guard bytes intact |
| `zstd_diff` | 6-byte parameter header + raw zstd frame | differential oracle against C `libzstd` (with `ruzstd` cross-check on known `libzstd` 1.5.7 fast-path trailing-bit leniency); safe vs. `simd` parity |
| `zstd_structured` | structured generator producing valid/near-valid zstd frames | deep coverage of FSE, 1-stream/4-stream Huffman (X1/X2), repcodes, and window bounds against C `libzstd` and `ruzstd` |
| `zstd_adversarial` | raw/mutated zstd frames | no panics, OOB, or excessive allocations on hostile headers, tables, and truncated bitstreams |
| `zlib_diff` | 4-byte LE `dst_capacity` + raw zlib stream | differential oracle against `flate2` / `zlib`; safe vs. `simd` parity |
| `zlib_structured` | structured generator producing valid/near-valid DEFLATE/zlib streams | deep coverage of stored, fixed, and dynamic Huffman blocks, subtables, and small-distance matches |

The fuzz crate has its own `[workspace]` and is excluded from the published package.
