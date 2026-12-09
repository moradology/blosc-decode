# Fuzzing `blosc-decode`

Requires nightly and [`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz).

```sh
python3 -I fuzz/make_seeds.py            # seeds from tests/fixtures
cd fuzz
cargo +nightly fuzz run frame_prefix corpus/frame_prefix
cargo +nightly fuzz run raw_lz4 corpus/raw_lz4
```

(If your Cargo config sets a non-default build target, add `--target x86_64-unknown-linux-gnu`.)

| Target | Input | Checks |
|--------|-------|--------|
| `frame_prefix` | 18-byte parameter header (limit, working limit, prefix cut, block-order seed, destination tweak, canary) + Blosc frame | whole decode == block assembly; prefix blocks == whole-frame blocks; invalid indices and short destinations rejected without writes; canaries intact; output and scratch measured against `working_bytes_estimate()` and the limits |
| `raw_lz4` | 4-byte LE `dst_capacity` + raw LZ4 block | same acceptance, length and bytes as C `LZ4_decompress_safe` (lz4 1.10.0) except the documented zero-offset case; guard bytes intact |

The fuzz crate has its own `[workspace]` and is excluded from the published package.
