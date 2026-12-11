//! `shuffle_diff(typesize, extra, src)`: differential fuzz target comparing the public
//! `blosc_decode::shuffle::{unshuffle_into, unbitshuffle_into}` API (including `--features simd`
//! AVX2/NEON paths) against simple, byte-by-byte / bit-by-bit scalar reference implementations.
//!
//! Input layout: 2-byte parameter header (`typesize_raw: u8`, `extra: u8`) followed by payload
//! bytes (capped at `MAX_LEN = 8192`).
//!
//! Invariants verified on every input:
//! * `elem_size == 0` returns `Err(Error::InvalidArgument(_))` without touching `dst` or guards.
//! * For `elem_size` in `1..=64`, `unshuffle_into` and `unbitshuffle_into` produce byte-identical
//!   output to the reference implementations across all lengths, including partial groups and
//!   trailing bytes.
//! * Guard bytes around `dst` (and `scratch`) and trailing bytes past `src.len()` in oversized
//!   destinations are never touched.
//! * Short `dst` returns `Err(Error::OutputTooSmall { .. })` without writing any byte; short
//!   `scratch` returns `Err(Error::ScratchTooSmall { .. })` without writing `dst` or `scratch`.
#![no_main]

use blosc_decode::Error;
use blosc_decode::shuffle::{unbitshuffle_into, unbitshuffle_scratch_len, unshuffle_into};
use libfuzzer_sys::fuzz_target;

const GUARD: usize = 32;
const MAX_LEN: usize = 8192;

fn ref_unshuffle(src: &[u8], elem_size: usize) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    let count = src.len() / elem_size;
    for i in 0..count {
        for b in 0..elem_size {
            dst[i * elem_size + b] = src[b * count + i];
        }
    }
    let tail = count * elem_size;
    dst[tail..].copy_from_slice(&src[tail..]);
    dst
}

fn ref_unbitshuffle(src: &[u8], elem_size: usize) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    let n_elems = src.len() / elem_size;
    let n_groups = n_elems / 8;
    let block_elems = n_groups * 8;
    let block_bytes = block_elems * elem_size;

    for e in 0..block_elems {
        let g = e / 8;
        let j = e % 8;
        for k in 0..elem_size {
            let mut byte = 0u8;
            for b in 0..8 {
                let bit = (src[k * 8 * n_groups + b * n_groups + g] >> j) & 1;
                byte |= bit << b;
            }
            dst[e * elem_size + k] = byte;
        }
    }

    if block_bytes < src.len() {
        let rem = ref_unshuffle(&src[block_bytes..], elem_size);
        dst[block_bytes..].copy_from_slice(&rem);
    }
    dst
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 {
        return;
    }
    let elem_size = usize::from(data[0] % 65); // 0..=64
    let extra = data[1];
    let src = &data[2..data.len().min(2 + MAX_LEN)];
    let canary = (extra >> 4).wrapping_mul(0x11) ^ 0xA5;
    let extra_dst = usize::from(extra & 0x0F);

    if elem_size == 0 {
        let mut dst = vec![canary; 2 * GUARD + src.len() + extra_dst];
        let res_s = unshuffle_into(src, &mut dst[GUARD..GUARD + src.len() + extra_dst], 0);
        assert!(
            matches!(res_s, Err(Error::InvalidArgument(_))),
            "unshuffle_into accepted elem_size=0: {res_s:?}"
        );
        assert!(
            dst.iter().all(|&b| b == canary),
            "unshuffle_into wrote on elem_size=0"
        );

        let mut scratch = [canary; 2 * GUARD + 16];
        let res_b = unbitshuffle_into(
            src,
            &mut dst[GUARD..GUARD + src.len() + extra_dst],
            0,
            &mut scratch[GUARD..GUARD + 16],
        );
        assert!(
            matches!(res_b, Err(Error::InvalidArgument(_))),
            "unbitshuffle_into accepted elem_size=0: {res_b:?}"
        );
        assert!(
            dst.iter().all(|&b| b == canary),
            "unbitshuffle_into wrote dst on elem_size=0"
        );
        assert!(
            scratch.iter().all(|&b| b == canary),
            "unbitshuffle_into wrote scratch on elem_size=0"
        );
        return;
    }

    // 1. unshuffle_into vs reference
    let expected_s = ref_unshuffle(src, elem_size);
    let dst_len = src.len() + extra_dst;
    let mut dst_s = vec![canary; 2 * GUARD + dst_len];
    unshuffle_into(src, &mut dst_s[GUARD..GUARD + dst_len], elem_size)
        .expect("unshuffle_into failed on sufficient dst");
    assert!(
        dst_s[..GUARD].iter().all(|&b| b == canary)
            && dst_s[GUARD + src.len()..].iter().all(|&b| b == canary),
        "unshuffle_into corrupted guard or trailing bytes (elem_size={elem_size}, len={})",
        src.len()
    );
    assert_eq!(
        &dst_s[GUARD..GUARD + src.len()],
        expected_s.as_slice(),
        "unshuffle_into output mismatch (elem_size={elem_size}, len={})",
        src.len()
    );

    // 2. unbitshuffle_into vs reference
    let expected_b = ref_unbitshuffle(src, elem_size);
    let need_scratch = unbitshuffle_scratch_len(src.len(), elem_size);
    let mut dst_b = vec![canary; 2 * GUARD + dst_len];
    let mut scratch_b = vec![canary; 2 * GUARD + need_scratch + extra_dst];
    unbitshuffle_into(
        src,
        &mut dst_b[GUARD..GUARD + dst_len],
        elem_size,
        &mut scratch_b[GUARD..GUARD + need_scratch + extra_dst],
    )
    .expect("unbitshuffle_into failed on sufficient dst and scratch");
    assert!(
        dst_b[..GUARD].iter().all(|&b| b == canary)
            && dst_b[GUARD + src.len()..].iter().all(|&b| b == canary),
        "unbitshuffle_into corrupted dst guard or trailing bytes (elem_size={elem_size}, len={})",
        src.len()
    );
    assert!(
        scratch_b[..GUARD].iter().all(|&b| b == canary)
            && scratch_b[GUARD + need_scratch..]
                .iter()
                .all(|&b| b == canary),
        "unbitshuffle_into corrupted scratch guard or trailing bytes (elem_size={elem_size}, len={})",
        src.len()
    );
    assert_eq!(
        &dst_b[GUARD..GUARD + src.len()],
        expected_b.as_slice(),
        "unbitshuffle_into output mismatch (elem_size={elem_size}, len={})",
        src.len()
    );

    // 3. Short-dst rejection without writes
    if !src.is_empty() {
        let short_len = src.len() - 1 - (usize::from(extra) % src.len());
        let mut short_dst = vec![canary; 2 * GUARD + short_len];
        assert_eq!(
            unshuffle_into(src, &mut short_dst[GUARD..GUARD + short_len], elem_size),
            Err(Error::OutputTooSmall {
                needed: src.len(),
                got: short_len,
            }),
            "unshuffle_into accepted short dst"
        );
        assert!(
            short_dst.iter().all(|&b| b == canary),
            "unshuffle_into wrote into short dst"
        );

        let mut short_scratch = vec![canary; 2 * GUARD + need_scratch];
        assert_eq!(
            unbitshuffle_into(
                src,
                &mut short_dst[GUARD..GUARD + short_len],
                elem_size,
                &mut short_scratch[GUARD..GUARD + need_scratch],
            ),
            Err(Error::OutputTooSmall {
                needed: src.len(),
                got: short_len,
            }),
            "unbitshuffle_into accepted short dst"
        );
        assert!(
            short_dst.iter().all(|&b| b == canary),
            "unbitshuffle_into wrote into short dst"
        );
        assert!(
            short_scratch.iter().all(|&b| b == canary),
            "unbitshuffle_into wrote scratch on short dst"
        );
    }

    // 4. Short-scratch rejection without writes
    if need_scratch > 0 {
        let short_s = need_scratch - 1 - (usize::from(extra) % need_scratch);
        let mut dst_chk = vec![canary; 2 * GUARD + src.len()];
        let mut scratch_chk = vec![canary; 2 * GUARD + short_s];
        assert_eq!(
            unbitshuffle_into(
                src,
                &mut dst_chk[GUARD..GUARD + src.len()],
                elem_size,
                &mut scratch_chk[GUARD..GUARD + short_s],
            ),
            Err(Error::ScratchTooSmall {
                needed: need_scratch,
                got: short_s,
            }),
            "unbitshuffle_into accepted short scratch"
        );
        assert!(
            dst_chk.iter().all(|&b| b == canary),
            "unbitshuffle_into wrote dst on short scratch"
        );
        assert!(
            scratch_chk.iter().all(|&b| b == canary),
            "unbitshuffle_into wrote into short scratch"
        );
    }
});
