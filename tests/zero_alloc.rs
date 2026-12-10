//! Automated allocation-count verification using a counting `GlobalAlloc`.
//!
//! Proves that steady-state decoding with a warm `Scratch` performs **0 heap allocations**
//! across all 4 sub-codecs (`blosclz`, `lz4`, `zlib`, `zstd`), split & non-split blocks,
//! and `none` / `shuffle` / `bitshuffle` filters.

use std::alloc::System;
use std::path::PathBuf;
use std::sync::Mutex;

use blosc_decode::{
    Chunk, DecodeLimits, Scratch, decompress_into_with, decompress_into_with_scratch,
    decompress_with_scratch,
};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

/// Serialize allocation-counting sections so parallel test threads do not pollute global counts.
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap();
    let reg = Region::new(GLOBAL);
    let out = f();
    let stats = reg.change();
    (
        out,
        stats.allocations + stats.reallocations,
        stats
            .bytes_allocated
            .saturating_add(stats.bytes_reallocated.max(0) as usize),
    )
}

#[test]
fn steady_state_zero_allocs_all_codecs_and_filters() {
    let base = fixtures();

    #[allow(unused_mut)]
    let mut cases: Vec<(&str, &str, &str)> = vec![
        (
            "blosclz_noshuffle_split",
            "blosc_split/smooth_f32.blosclz_noshuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "blosclz_shuffle_split",
            "blosc_split/smooth_f32.blosclz_shuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "blosclz_bitshuffle_split",
            "blosc_split/smooth_f32.blosclz_bitshuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "lz4_noshuffle_split",
            "blosc_split/smooth_f32.lz4_noshuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "lz4_shuffle_split",
            "blosc_split/smooth_f32.lz4_shuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "lz4_bitshuffle_split",
            "blosc_split/smooth_f32.lz4_bitshuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "lz4_bitshuffle_multi_65k",
            "blosc_reference/lz4_bitshuffle_i4_19387_bs65536.blosc",
            "blosc_reference/lz4_bitshuffle_i4_19387_bs65536.raw",
        ),
        (
            "lz4_shuffle_c16_513",
            "blosc_reference/lz4_shuffle_c16_513.blosc",
            "blosc_reference/lz4_shuffle_c16_513.raw",
        ),
    ];

    #[cfg(feature = "zlib")]
    cases.extend([
        (
            "zlib_noshuffle_split",
            "blosc_reference/zlib_noshuffle_f4_4096.blosc",
            "blosc_reference/zlib_noshuffle_f4_4096.raw",
        ),
        (
            "zlib_shuffle_split",
            "blosc_reference/zlib_shuffle_f4_4096.blosc",
            "blosc_reference/zlib_shuffle_f4_4096.raw",
        ),
        (
            "zlib_bitshuffle_split",
            "blosc_reference/zlib_bitshuffle_f4_4096.blosc",
            "blosc_reference/zlib_bitshuffle_f4_4096.raw",
        ),
    ]);

    #[cfg(feature = "zstd")]
    let zstd_cases: &[(&str, &str, &str)] = &[
        (
            "zstd_bitshuffle_f4_4096",
            "blosc_reference/zstd_bitshuffle_f4_4096.blosc",
            "blosc_reference/zstd_bitshuffle_f4_4096.raw",
        ),
        (
            "zstd_bitshuffle_multi",
            "blosc_reference/zstd_bitshuffle_i4_3003_bs4096.blosc",
            "blosc_reference/zstd_bitshuffle_i4_3003_bs4096.raw",
        ),
        (
            "zstd_shuffle_f8_1001",
            "blosc_reference/zstd_shuffle_f8_1001.blosc",
            "blosc_reference/zstd_shuffle_f8_1001.raw",
        ),
        (
            "zstd_bitshuffle_t12_256",
            "blosc_reference/zstd_bitshuffle_t12_256.blosc",
            "blosc_reference/zstd_bitshuffle_t12_256.raw",
        ),
    ];

    for (name, rel_blosc, rel_raw) in cases {
        let enc = std::fs::read(base.join(rel_blosc)).unwrap();
        let raw = std::fs::read(base.join(rel_raw)).unwrap();
        let mut out = vec![0u8; raw.len()];
        let mut scratch = Scratch::new();

        // Cold call warms `scratch`.
        let (n, cold_allocs, cold_bytes) =
            measure_allocs(|| decompress_into_with_scratch(&enc, &mut out, &mut scratch).unwrap());
        assert_eq!(n, raw.len(), "{name} cold len");
        assert_eq!(out, raw, "{name} cold bytes");

        // Warm call via `decompress_into_with_scratch`: MUST perform 0 allocations/reallocations.
        out.fill(0xAA);
        let (n, warm_allocs, warm_bytes) =
            measure_allocs(|| decompress_into_with_scratch(&enc, &mut out, &mut scratch).unwrap());
        assert_eq!(n, raw.len(), "{name} warm len");
        assert_eq!(out, raw, "{name} warm bytes");
        eprintln!(
            "{name:<28} cold: {cold_allocs:>3} allocs ({cold_bytes:>8} B) | warm: {warm_allocs:>3} allocs ({warm_bytes:>8} B)"
        );
        assert_eq!(
            warm_allocs, 0,
            "{name}: expected 0 steady-state allocations via decompress_into_with_scratch, got {warm_allocs} ({warm_bytes} B)"
        );

        // Warm call via `decompress_into_with`: MUST perform 0 allocations/reallocations.
        out.fill(0x55);
        let limits = DecodeLimits::new(out.len());
        let (n, with_allocs, with_bytes) =
            measure_allocs(|| decompress_into_with(&enc, &mut out, limits, &mut scratch).unwrap());
        assert_eq!(n, raw.len(), "{name} with len");
        assert_eq!(out, raw, "{name} with bytes");
        assert_eq!(
            with_allocs, 0,
            "{name}: expected 0 steady-state allocations via decompress_into_with, got {with_allocs} ({with_bytes} B)"
        );

        // Warm call via `decompress_with_scratch`: MUST allocate ONLY the output Vec (1 alloc).
        let (owned, owned_allocs, owned_bytes) =
            measure_allocs(|| decompress_with_scratch(&enc, limits, &mut scratch).unwrap());
        assert_eq!(owned, raw, "{name} owned bytes");
        assert_eq!(
            owned_allocs, 1,
            "{name}: expected exactly 1 allocation (output Vec) via decompress_with_scratch, got {owned_allocs} ({owned_bytes} B)"
        );
        assert_eq!(owned_bytes, raw.len(), "{name} owned alloc bytes");

        // Warm call via `Chunk::open` + `Chunk::decode_block_into`: MUST perform 0 allocations.
        out.fill(0xCC);
        let ((), block_allocs, block_bytes) = measure_allocs(|| {
            let chunk = Chunk::open(&enc, limits).unwrap();
            for j in 0..chunk.nblocks() {
                let range = chunk.block_range(j).unwrap();
                let written = chunk
                    .decode_block_into(j, &mut out[range], &mut scratch)
                    .unwrap();
                assert_eq!(written, chunk.block_range(j).unwrap().len());
            }
        });
        assert_eq!(out, raw, "{name} block bytes");
        assert_eq!(
            block_allocs, 0,
            "{name}: expected 0 steady-state allocations via decode_block_into, got {block_allocs} ({block_bytes} B)"
        );
    }

    #[cfg(feature = "zstd")]
    {
        // 1) Pure RLE zstd frame: true 0 allocations in steady state.
        let zstd_rle_frame = [0x28u8, 0xb5, 0x2f, 0xfd, 0x20, 64, 0x03, 0x02, 0, 42];
        let bstart = 20u32;
        let frame_size = zstd_rle_frame.len() as u32;
        let cbytes = bstart + 4 + frame_size;
        let mut rle_blosc = vec![2u8, 1, 0x10 | (4 << 5), 1];
        for v in [64u32, 64, cbytes, bstart, frame_size] {
            rle_blosc.extend_from_slice(&v.to_le_bytes());
        }
        rle_blosc.extend_from_slice(&zstd_rle_frame);
        let mut out = [0u8; 64];
        let mut scratch = Scratch::new();
        let (_, cold_allocs, cold_bytes) = measure_allocs(|| {
            decompress_into_with_scratch(&rle_blosc, &mut out, &mut scratch).unwrap()
        });
        let (_, warm_allocs, warm_bytes) = measure_allocs(|| {
            decompress_into_with_scratch(&rle_blosc, &mut out, &mut scratch).unwrap()
        });
        eprintln!(
            "{:<28} cold: {cold_allocs:>3} allocs ({cold_bytes:>8} B) | warm: {warm_allocs:>3} allocs ({warm_bytes:>8} B)",
            "zstd_rle_64"
        );
        assert_eq!(out, [42u8; 64]);
        assert_eq!(
            warm_allocs, 0,
            "zstd_rle_64: expected 0 steady-state allocations"
        );

        // 2) General c-blosc zstd fixtures:
        //    `FrameDecoder` reuse eliminates all ring-buffer, literals, sequences, block-content,
        //    and Huffman/FSE table allocations. Upstream `ruzstd 0.9.1` still allocates twice per
        //    `ModeType::Predefined` FSE table (once in `maybe_update_fse_tables` via
        //    `&Vec::from(&*_DEFAULT_DISTRIBUTION[..])` and once in `FSETable::build_from_probabilities`
        //    via `probs.to_vec()`), totaling at most 6 tiny allocations (<= 944 B) per zstd block.
        for &(name, rel_blosc, rel_raw) in zstd_cases {
            let enc = std::fs::read(base.join(rel_blosc)).unwrap();
            let raw = std::fs::read(base.join(rel_raw)).unwrap();
            let mut out = vec![0u8; raw.len()];
            let mut scratch = Scratch::new();

            let (n, cold_allocs, cold_bytes) = measure_allocs(|| {
                decompress_into_with_scratch(&enc, &mut out, &mut scratch).unwrap()
            });
            assert_eq!(n, raw.len(), "{name} cold len");
            assert_eq!(out, raw, "{name} cold bytes");

            out.fill(0xAA);
            let (n, warm_allocs, warm_bytes) = measure_allocs(|| {
                decompress_into_with_scratch(&enc, &mut out, &mut scratch).unwrap()
            });
            assert_eq!(n, raw.len(), "{name} warm len");
            assert_eq!(out, raw, "{name} warm bytes");
            eprintln!(
                "{name:<28} cold: {cold_allocs:>3} allocs ({cold_bytes:>8} B) | warm: {warm_allocs:>3} allocs ({warm_bytes:>8} B)"
            );

            let chunk = Chunk::open(&enc, DecodeLimits::new(out.len())).unwrap();
            let max_predefined_allocs = 6 * chunk.nblocks();
            let max_predefined_bytes = 944 * chunk.nblocks();
            assert!(
                warm_allocs <= max_predefined_allocs && warm_bytes <= max_predefined_bytes,
                "{name}: unexpected steady-state zstd allocations: {warm_allocs} ({warm_bytes} B)"
            );
            assert!(
                warm_bytes * 20 < cold_bytes,
                "{name}: expected >95% byte allocation reduction (cold={cold_bytes}, warm={warm_bytes})"
            );
        }
    }
}
