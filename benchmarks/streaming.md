# Streaming decode benchmark

Run `cargo test --release --test zero_alloc streaming_throughput -- --ignored --nocapture`
with default features. The benchmark repeats the first split LZ4 + bitshuffle
block from `lz4_bitshuffle_i4_19387_bs65536.blosc` 256 times. Each block
expands from 12,218 to 65,536 bytes. The encoded chunk occupies 3,128,848
bytes including the header and table. Streaming receives 4,096-byte fragments.

Local run on aarch64-apple-darwin with rustc 1.95.0. Rates are medians of
seven batches of ten 16 MiB decodes. The sink consumes borrowed slices via
`black_box` after an untimed comparison of every block with the whole decode.

| Path | Decoder scratch and metadata (B) | Output allocated by decoder (B) | Peak decoder heap (B) | MiB/s |
|---|---:|---:|---:|---:|
| `decompress` | 65,536 | 16,777,216 | 16,842,752 | 8,277.74 |
| `Scratch::decompress_into` | 65,536 | 0 | 65,536 | 9,012.43 |
| `push_into` | 79,802 | 0 | 79,802 | 8,816.20 |
| `push` | 79,802 | 65,536 | 145,338 | 8,796.10 |

Heap counts use allocator-requested bytes on a cold decode. For this
fixed-size workload every allocation stays live through the last block.
The two streaming paths retain 2,048 bytes of offset/index pairs, 12,218
bytes for fragmented input and 65,536 bytes for inverse filtering. Both
allocate zero times after warm-up. The sink also retains one output block.
The input and any caller-owned 16 MiB output are excluded. The benchmark
keeps the full input resident for repeatability. It measures neither network
I/O nor application work in a row sink.
