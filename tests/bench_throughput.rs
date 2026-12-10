//! Reproducible release-mode throughput benchmark across all 4 sub-codecs,
//! split/unsplit blocks, and shuffle/bitshuffle filters using the checked-in fixtures.
//!
//! Run with:
//! `cargo test --release --test bench_throughput -- --ignored --nocapture`

use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use blosc_decode::{Scratch, decompress_into, decompress_into_with_scratch};

struct Case {
    name: &'static str,
    rel_blosc: &'static str,
    rel_raw: &'static str,
}

fn cases() -> Vec<Case> {
    #[allow(unused_mut)]
    let mut list = vec![
        Case {
            name: "blosclz_noshuffle_split",
            rel_blosc: "blosc_split/smooth_f32.blosclz_noshuffle.blosc",
            rel_raw: "blosc_split/smooth_f32.raw.bin",
        },
        Case {
            name: "blosclz_shuffle_split",
            rel_blosc: "blosc_split/smooth_f32.blosclz_shuffle.blosc",
            rel_raw: "blosc_split/smooth_f32.raw.bin",
        },
        Case {
            name: "blosclz_bitshuffle_split",
            rel_blosc: "blosc_split/smooth_f32.blosclz_bitshuffle.blosc",
            rel_raw: "blosc_split/smooth_f32.raw.bin",
        },
        Case {
            name: "blosclz_steps_shuffle",
            rel_blosc: "blosc_split/steps_i32.blosclz_shuffle.blosc",
            rel_raw: "blosc_split/steps_i32.raw.bin",
        },
        Case {
            name: "lz4_noshuffle_split",
            rel_blosc: "blosc_split/smooth_f32.lz4_noshuffle.blosc",
            rel_raw: "blosc_split/smooth_f32.raw.bin",
        },
        Case {
            name: "lz4_shuffle_split",
            rel_blosc: "blosc_split/smooth_f32.lz4_shuffle.blosc",
            rel_raw: "blosc_split/smooth_f32.raw.bin",
        },
        Case {
            name: "lz4_bitshuffle_split",
            rel_blosc: "blosc_split/smooth_f32.lz4_bitshuffle.blosc",
            rel_raw: "blosc_split/smooth_f32.raw.bin",
        },
        Case {
            name: "lz4_bitshuffle_multi_65k",
            rel_blosc: "blosc_reference/lz4_bitshuffle_i4_19387_bs65536.blosc",
            rel_raw: "blosc_reference/lz4_bitshuffle_i4_19387_bs65536.raw",
        },
    ];
    #[cfg(feature = "zlib")]
    list.extend([
        Case {
            name: "zlib_noshuffle_split",
            rel_blosc: "blosc_reference/zlib_noshuffle_f4_4096.blosc",
            rel_raw: "blosc_reference/zlib_noshuffle_f4_4096.raw",
        },
        Case {
            name: "zlib_shuffle_split",
            rel_blosc: "blosc_reference/zlib_shuffle_f4_4096.blosc",
            rel_raw: "blosc_reference/zlib_shuffle_f4_4096.raw",
        },
        Case {
            name: "zlib_bitshuffle_split",
            rel_blosc: "blosc_reference/zlib_bitshuffle_f4_4096.blosc",
            rel_raw: "blosc_reference/zlib_bitshuffle_f4_4096.raw",
        },
    ]);
    #[cfg(feature = "zstd")]
    list.extend([
        Case {
            name: "zstd_bitshuffle_f4_4096",
            rel_blosc: "blosc_reference/zstd_bitshuffle_f4_4096.blosc",
            rel_raw: "blosc_reference/zstd_bitshuffle_f4_4096.raw",
        },
        Case {
            name: "zstd_bitshuffle_multi",
            rel_blosc: "blosc_reference/zstd_bitshuffle_i4_3003_bs4096.blosc",
            rel_raw: "blosc_reference/zstd_bitshuffle_i4_3003_bs4096.raw",
        },
        Case {
            name: "zstd_shuffle_f8_1001",
            rel_blosc: "blosc_reference/zstd_shuffle_f8_1001.blosc",
            rel_raw: "blosc_reference/zstd_shuffle_f8_1001.raw",
        },
    ]);
    list
}

fn median_mbps(bytes_per_iter: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..16 {
        f();
    }
    let mut iters = 16usize;
    loop {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let dt = t0.elapsed();
        if dt >= Duration::from_millis(25) || iters >= 100_000 {
            break;
        }
        iters *= 2;
    }
    const SAMPLES: usize = 7;
    let mut rates = [0.0f64; SAMPLES];
    for slot in &mut rates {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        let dt = t0.elapsed().as_secs_f64();
        *slot = (bytes_per_iter * iters) as f64 / 1_000_000.0 / dt;
    }
    rates.sort_by(f64::total_cmp);
    rates[SAMPLES / 2]
}

#[test]
#[ignore = "release-mode throughput benchmark"]
fn bench_decode_throughput() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    println!(
        "{:<28} {:>8} {:>12} {:>14}",
        "case", "raw_B", "fresh_MB/s", "reused_MB/s"
    );
    println!("{}", "-".repeat(66));
    for c in cases() {
        let enc = std::fs::read(base.join(c.rel_blosc)).unwrap();
        let raw = std::fs::read(base.join(c.rel_raw)).unwrap();
        let mut out = vec![0u8; raw.len()];

        let n = decompress_into(&enc, &mut out).unwrap();
        assert_eq!(&out[..n], raw.as_slice(), "{}", c.name);

        let fresh = median_mbps(raw.len(), || {
            let n = decompress_into(black_box(&enc), black_box(&mut out)).unwrap();
            black_box(n);
        });

        let mut scratch = Scratch::new();
        let reused = median_mbps(raw.len(), || {
            let n =
                decompress_into_with_scratch(black_box(&enc), black_box(&mut out), &mut scratch)
                    .unwrap();
            black_box(n);
        });

        println!(
            "{:<28} {:>8} {:>12.1} {:>14.1}",
            c.name,
            raw.len(),
            fresh,
            reused
        );
    }
}
