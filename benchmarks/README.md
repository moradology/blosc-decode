# Byte unshuffle comparison

Keep the local kernels. The 16-byte fallback in the candidate loses most
of the throughput on both tested targets, including full frames. ARM also
loses at widths 4 and 8. There is no consistent gain to justify an extra
dependency or splitting dispatch by platform. Keep the dedicated wasm
SIMD and bitshuffle implementations too. No manifest changes are needed.

Run `uv run --python 3.12 benchmarks/compare.py ../deltiff` with a local
checkout and the wasm32-unknown-unknown target installed. Optional trailing
arguments select Rust target triples runnable on the host. This experiment
uses temporary copies. The candidate activates the dependency only via
simd and forwards std weakly for runtime dispatch. Default cargo tree
retained only the root. In a combined graph another consumer could enable
std on the same dependency, so test no_std separately. Both versions
checked without defaults with simd on wasm32 with and without simd128.

The flat adapter passes complete elements and copies the tail unchanged.
Split adapters pass only the plane output prefix. Existing validation,
scratch and bitshuffle stay in place. Tests covered every tail for widths
1–255, untouched destination suffixes, 90 unit tests and the C-Blosc
oracle (4232 valid frames, 88 LZ4 blocks, 22 malformed cases).

Apple M5, Rust 1.95.0, blosc-decode 8f6035c, deltiff 50c62ac. Release
simd builds, median of seven 16 MiB batches. Values are stock → candidate
MiB/s for 64 KiB buffers and full C-Blosc LZ4 shuffled frames of repeating
little-endian integer ramps with reused scratch. The runner also reports
4 KiB and 1 MiB. x86_64 ran under Rosetta and needs native confirmation
before making x86 dispatch decisions.

|Target|Width|Flat|Frame|
|---|---:|---:|---:|
|ARM64|2|38937 → 40690|38573 → 32331|
|ARM64|4|40682 → 30937|36322 → 21115|
|ARM64|8|59149 → 20687|26204 → 15626|
|ARM64|16|45277 → 2163|24775 → 3745|
|x86_64 translated|2|42017 → 21344|20476 → 20360|
|x86_64 translated|4|36308 → 36246|18156 → 18166|
|x86_64 translated|8|6085 → 13029|7083 → 9687|
|x86_64 translated|16|6219 → 2244|6324 → 2727|
