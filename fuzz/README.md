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
| `frame_prefix` | 18-byte parameter header (limits, prefix cut, block order, dst tweak, canary) + Blosc frame | `Header::parse(&frame[..Header::LEN])`, `Scratch::decompress_into`, `Scratch::shrink_to`, whole decode == block assembly, prefix blocks == whole-frame blocks, invalid indices and short destinations rejected without writes, canaries intact, working memory within `working_bytes_estimate()` and limits |
| `raw_lz4` | 4-byte LE `dst_capacity` + raw LZ4 block | acceptance, length, and output match C `LZ4_decompress_safe` (`lz4` 1.10.0) except spec-invalid zero offsets; guard bytes intact |
| `shuffle_diff` | 2-byte parameter header (`typesize` in `0..=64`, `extra`) + payload (`0..=8192` B) | public `shuffle::unshuffle_into` and `shuffle::unbitshuffle_into` (including `--features simd` AVX2/NEON) match scalar byte/bit reference; guard bytes untouched; `elem_size == 0`, short `dst`, and short `scratch` rejected without writes |
| `zstd_diff` | 6-byte parameter header + raw zstd frame | `zstd::validate_frame_header`, `ZstdScratch::shrink_to`, and differential oracle against C `libzstd` (with `ruzstd` cross-check on known `libzstd` 1.5.7 fast-path leniencies); safe vs. `simd` parity |
| `zstd_structured` | structured generator producing valid/near-valid zstd frames | deep coverage of FSE, 1-stream/4-stream Huffman (X1/X2), repcodes, and window bounds against C `libzstd` and `ruzstd` |
| `zstd_adversarial` | raw/mutated zstd frames | no panics, OOB, or excessive allocations on hostile headers, tables, and truncated bitstreams |
| `zlib_diff` | 4-byte LE `dst_capacity` + raw zlib stream | differential oracle against `flate2` / `zlib`; safe vs. `simd` parity |
| `zlib_structured` | structured generator producing valid/near-valid DEFLATE/zlib streams | deep coverage of stored, fixed, and dynamic Huffman blocks, subtables, and small-distance matches |
| `gzip_diff` | raw or structured multi-member gzip stream | `zlib::decompress_gzip_into` differential oracle against `flate2::read::MultiGzDecoder`; guard bytes intact |

For documented spec-invalid inputs where `blosc-decode` intentionally rejects what a C oracle accepts, see [Known oracle disagreements](../README.md#known-oracle-disagreements).

The fuzz crate has its own `[workspace]` and is excluded from the published package.
