use std::{hint::black_box, time::Instant};

// Keep the legacy bitshuffle tail on the original byte-unshuffle routine.
use self::legacy_unshuffle_bytes as unshuffle_bytes;
use super::{
    Error, bit_planes, transpose_bit_group, unbitshuffle_bytes, unbitshuffle_into,
    unbitshuffle_scratch_len, unbitshuffle_slice, unshuffle_into, unshuffle_slice,
};

fn legacy_unshuffle_bytes(src: &[u8], elem_size: usize) -> Result<Vec<u8>, Error> {
    if elem_size == 0 {
        return Err(Error::InvalidArgument("elem_size must be >= 1"));
    }
    if elem_size == 1 || src.is_empty() {
        return Ok(src.to_vec());
    }
    let count = src.len() / elem_size;
    let rem = src.len() % elem_size;
    let mut out = vec![0u8; src.len()];
    for i in 0..count {
        for b in 0..elem_size {
            out[i * elem_size + b] = src[b * count + i];
        }
    }
    if rem > 0 {
        let tail = count * elem_size;
        out[tail..].copy_from_slice(&src[tail..]);
    }
    Ok(out)
}

fn legacy_unbitshuffle_bytes(src: &[u8], elem_size: usize) -> Result<Vec<u8>, Error> {
    if elem_size == 0 {
        return Err(Error::InvalidArgument("elem_size must be >= 1"));
    }
    if src.is_empty() {
        return Ok(Vec::new());
    }
    let n_elems = src.len() / elem_size;
    let block_elems = (n_elems / 8) * 8;
    let block_bytes = block_elems * elem_size;
    let mut out = vec![0u8; src.len()];

    // Bit-untranspose the main 8-element-aligned region:
    // Bit `bit_idx` (0..8*elem_size) of element `elem_idx` (0..block_elems) is stored at
    // bit `(elem_idx % 8)` of byte `(bit_idx * (block_elems / 8) + elem_idx / 8)`.
    let n_groups = block_elems / 8;
    let n_bits = elem_size * 8;
    for g in 0..n_groups {
        let base_elem = g * 8;
        for bit in 0..n_bits {
            let src_byte = src[bit * n_groups + g];
            if src_byte == 0 {
                continue;
            }
            let dst_byte_in_elem = bit / 8;
            let dst_bit_mask = 1u8 << (bit % 8);
            for lane in 0..8 {
                if (src_byte & (1u8 << lane)) != 0 {
                    out[(base_elem + lane) * elem_size + dst_byte_in_elem] |= dst_bit_mask;
                }
            }
        }
    }

    // Trailing elements (< 8) are byte-shuffled by Blosc/bitshuffle.
    let rem_elems = n_elems - block_elems;
    if rem_elems > 0 {
        let rem_bytes = rem_elems * elem_size;
        let tail_src = &src[block_bytes..block_bytes + rem_bytes];
        let tail_out = unshuffle_bytes(tail_src, elem_size)?;
        out[block_bytes..block_bytes + rem_bytes].copy_from_slice(&tail_out);
    }

    // Any leftover bytes (< elem_size) are copied verbatim.
    let covered = n_elems * elem_size;
    if covered < src.len() {
        out[covered..].copy_from_slice(&src[covered..]);
    }
    Ok(out)
}

fn xorshift_bytes(len: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect()
}

// What a Blosc chunk decodes to is checked against c-blosc output in
// `tests/blosc_reference.rs`. The two tests below compare the fast loops with the plain
// loops they replaced, over lengths the fixtures do not reach.

#[test]
fn unshuffle_matches_the_plain_loop() {
    let input = xorshift_bytes(1_048_579);
    for elem_size in [1, 2, 3, 4, 5, 7, 8, 16] {
        for len in (0..=130).chain([4096, 65_536, 65_537, 1_048_579]) {
            let src = &input[..len];
            assert_eq!(
                super::unshuffle_bytes(src, elem_size).unwrap(),
                legacy_unshuffle_bytes(src, elem_size).unwrap(),
                "unshuffle elem_size={elem_size} len={len}",
            );
        }
    }
}

/// Multiples of 4 other than 4/8/16 take the tiled `pack_4_tile` path; check it against the plain
/// loop and against an explicit shuffle roundtrip, across short, non-tile-multiple and large inputs.
#[test]
fn unshuffle_multiples_of_four_match_plain_loop_and_roundtrip() {
    let input = xorshift_bytes(1_048_583);
    for elem_size in [12usize, 20, 24, 28, 32, 36] {
        let lens = (0..=3 * elem_size * 64 + 7)
            .chain([
                elem_size * 63,
                elem_size * 64,
                elem_size * 65,
                elem_size * 129 + 3,
                4096,
                65_537,
                1_048_583,
            ])
            .filter(|&l| l <= input.len());
        for len in lens {
            let src = &input[..len];
            let got = super::unshuffle_bytes(src, elem_size).unwrap();
            assert_eq!(
                got,
                legacy_unshuffle_bytes(src, elem_size).unwrap(),
                "parity elem_size={elem_size} len={len}",
            );

            // Roundtrip: shuffle the output by hand and compare with the input.
            let count = len / elem_size;
            let mut reshuffled = vec![0u8; len];
            for i in 0..count {
                for b in 0..elem_size {
                    reshuffled[b * count + i] = got[i * elem_size + b];
                }
            }
            reshuffled[count * elem_size..].copy_from_slice(&got[count * elem_size..]);
            assert_eq!(reshuffled, src, "roundtrip elem_size={elem_size} len={len}");
        }
    }
}

/// For an element count that is a multiple of 8 the bitwise loop is the inverse of what
/// c-blosc writes. For any other count it is only what the standalone `bitshuffle` codec
/// did before (Blosc never reaches that case), so those lengths pin that the codec's
/// output did not change, not that it is right.
#[test]
fn unbitshuffle_matches_the_bitwise_loop() {
    let input = xorshift_bytes(1_048_579);
    // One scratch vector for every call: a stale or oversized scratch must not leak.
    let mut scratch = Vec::new();
    for elem_size in [1, 2, 3, 4, 5, 7, 8, 16] {
        for len in [1_048_579, 65_537, 65_536, 4096].into_iter().chain(0..=130) {
            let src = &input[..len];
            let expected = legacy_unbitshuffle_bytes(src, elem_size).unwrap();
            assert_eq!(
                unbitshuffle_bytes(src, elem_size).unwrap(),
                expected,
                "unbitshuffle elem_size={elem_size} len={len}",
            );
            let mut dst = vec![0xA5u8; len];
            let needed = unbitshuffle_scratch_len(len, elem_size);
            if scratch.len() < needed {
                scratch.resize(needed, 0);
            }
            unbitshuffle_into(src, &mut dst, elem_size, &mut scratch).unwrap();
            assert_eq!(
                dst, expected,
                "shared scratch elem_size={elem_size} len={len}"
            );
        }
    }
}

fn unbitshuffle_aligned_variant_a(src: &[u8], elem_size: usize) -> Vec<u8> {
    let n_groups = src.len() / (8 * elem_size);
    let mut dst = vec![0u8; src.len()];
    for (k, byte_planes) in src.chunks_exact(8 * n_groups).enumerate() {
        let planes = bit_planes(byte_planes, n_groups);
        for (g, group) in dst.chunks_exact_mut(8 * elem_size).enumerate() {
            let lanes = transpose_bit_group(&planes, g);
            for (lane, byte) in lanes.into_iter().enumerate() {
                group[lane * elem_size + k] = byte;
            }
        }
    }
    dst
}

type DecoderFn<'a> = &'a dyn Fn(&[u8]) -> Vec<u8>;

#[allow(clippy::needless_range_loop)]
fn median_mbps<const N: usize>(src: &[u8], decoders: [DecoderFn<'_>; N]) -> [f64; N] {
    const RUNS: usize = 9;
    const MIN_RUN_BYTES: usize = 256 * 1024 * 1024;
    let repeats = MIN_RUN_BYTES.div_ceil(src.len());
    let mut samples = [[0.0; RUNS]; N];
    for run in 0..RUNS {
        for offset in 0..N {
            let decoder = (run + offset) % N;
            let start = Instant::now();
            for _ in 0..repeats {
                black_box(decoders[decoder](black_box(src)));
            }
            samples[decoder][run] =
                (src.len() * repeats) as f64 / 1_000_000.0 / start.elapsed().as_secs_f64();
        }
    }
    samples.map(|mut rates| {
        rates.sort_by(f64::total_cmp);
        rates[RUNS / 2]
    })
}

#[test]
#[ignore = "manual microbenchmark for unshuffle/unbitshuffle throughput"]
fn bench_unshuffle_unbitshuffle() {
    let input = xorshift_bytes(4 * 1024 * 1024);
    for elem_size in [2, 4, 8] {
        assert_eq!(
            unbitshuffle_bytes(&input, elem_size).unwrap(),
            unbitshuffle_aligned_variant_a(&input, elem_size),
        );

        let [legacy, new] = median_mbps(
            &input,
            [
                &|src| legacy_unshuffle_bytes(src, elem_size).unwrap(),
                &|src| {
                    let mut dst = vec![0u8; src.len()];
                    unshuffle_slice(src, &mut dst, elem_size);
                    dst
                },
            ],
        );
        println!("unshuffle\t{elem_size}\tlegacy={legacy:.6} MB/s\tnew={new:.6} MB/s");

        let [legacy, a, b] = median_mbps(
            &input,
            [
                &|src| legacy_unbitshuffle_bytes(src, elem_size).unwrap(),
                &|src| unbitshuffle_aligned_variant_a(src, elem_size),
                &|src| unbitshuffle_bytes(src, elem_size).unwrap(),
            ],
        );
        println!(
            "unbitshuffle\t{elem_size}\tlegacy={legacy:.6} MB/s\tvariant A={a:.6} MB/s\tvariant B (kept)={b:.6} MB/s"
        );
    }
}

#[test]
fn unshuffle_and_unbitshuffle_bytes_into_reuse_dst_without_stale_bytes() {
    let mut dst = Vec::with_capacity(2048);
    let initial_ptr = dst.as_ptr();
    let mut bit_scratch = Vec::new();

    // First decode into dst (larger payload), then smaller payload, verifying buffer reuse and exactness.
    for len in [1024usize, 256, 513] {
        let src = xorshift_bytes(len);
        for elem_size in [1usize, 2, 3, 4, 8] {
            dst.resize(src.len(), 0);
            super::unshuffle_into(&src, &mut dst, elem_size).unwrap();
            assert_eq!(dst.as_ptr(), initial_ptr);
            assert_eq!(dst, legacy_unshuffle_bytes(&src, elem_size).unwrap());

            super::unbitshuffle_bytes_into(&src, &mut dst, elem_size, &mut bit_scratch).unwrap();
            assert_eq!(dst.as_ptr(), initial_ptr);
            assert_eq!(dst, legacy_unbitshuffle_bytes(&src, elem_size).unwrap());
        }
    }
}

#[test]
fn unbitshuffle_in_place_src_matches_scratch_variant() {
    for elem_size in [1usize, 2, 3, 4, 5, 7, 8, 12, 16, 17, 24, 255] {
        for n_elems in [0usize, 1, 7, 8, 9, 16, 63, 64, 257, 1024] {
            for extra in [0usize, 1] {
                let len = n_elems * elem_size + extra.min(elem_size - 1);
                let src: Vec<u8> = (0..len).map(|i| (i * 131 + 7) as u8).collect();
                let mut expected = vec![0u8; len];
                let mut scratch = vec![0u8; unbitshuffle_scratch_len(len, elem_size)];
                unbitshuffle_slice(&src, &mut expected, elem_size, &mut scratch);
                let mut owned = src.clone();
                let mut got = vec![0u8; len];
                super::unbitshuffle_in_place_src(&mut owned, &mut got, elem_size);
                assert_eq!(got, expected, "elem_size {elem_size} n_elems {n_elems}");
            }
        }
    }
}

#[test]
fn slice_unshuffle_and_unbitshuffle_into_validate_sizes_and_preserve_tail() {
    let src = xorshift_bytes(100);

    // Invalid elem_size = 0
    let mut dst = [0u8; 100];
    assert_eq!(
        unshuffle_into(&src, &mut dst, 0),
        Err(Error::InvalidArgument("elementsize must be >= 1"))
    );
    assert_eq!(
        unbitshuffle_into(&src, &mut dst, 0, &mut []),
        Err(Error::InvalidArgument("elementsize must be >= 1"))
    );

    // Output too small
    assert_eq!(
        unshuffle_into(&src, &mut dst[..99], 4),
        Err(Error::OutputTooSmall {
            needed: 100,
            got: 99
        })
    );
    assert_eq!(
        unbitshuffle_into(&src, &mut dst[..99], 4, &mut []),
        Err(Error::OutputTooSmall {
            needed: 100,
            got: 99
        })
    );

    // Standard widths (1, 2, 4, 8, 16) require zero scratch
    for elem_size in [1, 2, 4, 8, 16] {
        assert_eq!(unbitshuffle_scratch_len(src.len(), elem_size), 0);
        let mut big = [0xEEu8; 116];
        unshuffle_into(&src, &mut big, elem_size).unwrap();
        assert_eq!(
            &big[..100],
            legacy_unshuffle_bytes(&src, elem_size).unwrap()
        );
        assert!(big[100..].iter().all(|&b| b == 0xEE));

        big.fill(0xDD);
        unbitshuffle_into(&src, &mut big, elem_size, &mut []).unwrap();
        assert_eq!(
            &big[..100],
            legacy_unbitshuffle_bytes(&src, elem_size).unwrap()
        );
        assert!(big[100..].iter().all(|&b| b == 0xDD));
    }

    // Non-standard width (3) requires scratch of `unbitshuffle_scratch_len(100, 3) = 96`
    let needed = unbitshuffle_scratch_len(100, 3);
    assert_eq!(needed, 96);
    let mut short_scratch = [0u8; 95];
    assert_eq!(
        unbitshuffle_into(&src, &mut dst, 3, &mut short_scratch),
        Err(Error::ScratchTooSmall {
            needed: 96,
            got: 95
        })
    );
    let mut ok_scratch = [0xABu8; 96];
    unbitshuffle_into(&src, &mut dst, 3, &mut ok_scratch).unwrap();
    assert_eq!(dst, legacy_unbitshuffle_bytes(&src, 3).unwrap().as_slice());
}
