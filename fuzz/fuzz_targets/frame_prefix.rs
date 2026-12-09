//! `frame_prefix(frame, limit, cut, block_order)`.
//!
//! Input layout: a fixed [`Params`] header (`PARAMS_LEN` bytes, all-zero = defaults) followed
//! by the Blosc frame, so seeds are `PARAMS_LEN` zero bytes + a `.blosc` file
//! (see `fuzz/make_seeds.py`).
//!
//! Invariants:
//! * A whole-frame decode equals block-by-block assembly (random order, reused scratch).
//! * Every block that decodes from a prefix (`open_prefix` + `block_in_prefix`) equals its
//!   counterpart in the whole-frame decode, and must decode whenever the whole frame did.
//! * Out-of-range indices and short destinations are rejected without writing; bytes outside
//!   the destination slice (canaries) are never touched.
//! * Output and scratch are measured separately: output <= `max_decoded_bytes`, scratch <=
//!   `max_block_len()`, and output + scratch <= `working_bytes_estimate()` <= working limit.
#![no_main]

use arbitrary::{Arbitrary, Unstructured};
use blosc_decode::{BloscBlockDecoder, BloscScratch, DecodeLimits, decompress_with_limits};
use libfuzzer_sys::fuzz_target;

/// Keep fuzzing allocations modest.
const MAX_DECODED: usize = 16 << 20;
const GUARD: usize = 32;
const PARAMS_LEN: usize = 4 * 4 + 2;

#[derive(Arbitrary, Debug)]
struct Params {
    /// 0 = `MAX_DECODED`, else `limit % (MAX_DECODED + 1)`.
    limit: u32,
    /// 0 = derived working cap, else `working % (derived + 1)`.
    working: u32,
    /// 0 = whole frame, else `cut % (frame.len() + 1)` bytes of prefix.
    cut: u32,
    /// Seed for the block visiting order (includes out-of-range indices).
    order_seed: u32,
    /// Low bit: short destinations; remaining bits: shortfall / extra length.
    dest_tweak: u8,
    /// Canary byte is `canary ^ 0xA5`.
    canary: u8,
}

fn block_order(seed: u32, nblocks: usize) -> Vec<usize> {
    let span = nblocks + 2; // two out-of-range indices
    let count = span.min(64);
    let mut state = u64::from(seed) | 1;
    let mut order = Vec::with_capacity(count + 2);
    for _ in 0..count {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        order.push((state >> 33) as usize % span);
    }
    order.extend([usize::MAX, nblocks]);
    order
}

/// Decode the blocks in `order` from `dec` with canaried destinations and a reused scratch,
/// checking each against `full` when the whole-frame decode succeeded. `must_decode(j)` says
/// whether block `j` has to succeed given `full` is `Some`.
fn exercise(
    dec: &BloscBlockDecoder<'_>,
    order: &[usize],
    params: &Params,
    full: Option<&[u8]>,
    scratch: &mut BloscScratch,
    must_decode: impl Fn(usize) -> bool,
) {
    let canary = params.canary ^ 0xA5;
    let tweak = usize::from(params.dest_tweak >> 1);
    for &j in order {
        let Some(bsize) = dec.checked_block_len(j) else {
            assert_eq!(dec.block_len(j), 0);
            assert!(!dec.block_in_prefix(j));
            let mut buf = [canary; 2 * GUARD + 8];
            assert!(
                dec.decode_block_into(j, &mut buf[GUARD..GUARD + 8], scratch)
                    .is_err()
            );
            assert!(
                buf.iter().all(|&b| b == canary),
                "write on invalid index {j}"
            );
            continue;
        };
        assert!(bsize <= dec.max_block_len());
        let short = params.dest_tweak & 1 == 1 && bsize > 0;
        let dest_len = if short {
            bsize - 1 - tweak % bsize
        } else {
            bsize + tweak % 4
        };
        let mut buf = vec![canary; 2 * GUARD + dest_len];
        let res = dec.decode_block_into(j, &mut buf[GUARD..GUARD + dest_len], scratch);
        assert!(
            buf[..GUARD].iter().all(|&b| b == canary)
                && buf[GUARD + dest_len..].iter().all(|&b| b == canary),
            "canary outside destination overwritten (block {j})"
        );
        if short {
            assert!(res.is_err(), "short destination accepted for block {j}");
            assert!(
                buf.iter().all(|&b| b == canary),
                "write into short destination"
            );
            continue;
        }
        // Bytes past `bsize` inside an oversized destination are untouched too.
        assert!(buf[GUARD + bsize..].iter().all(|&b| b == canary));
        match res {
            Ok(n) => {
                assert_eq!(n, bsize);
                if let Some(full) = full {
                    let start = j * dec.blocksize();
                    assert_eq!(
                        &buf[GUARD..GUARD + bsize],
                        &full[start..start + bsize],
                        "block {j} differs from whole-frame decode"
                    );
                }
            }
            Err(e) => assert!(
                full.is_none() || !must_decode(j),
                "block {j} failed ({e}) although the whole frame decoded"
            ),
        }
        assert!(
            scratch.allocated_bytes() <= dec.max_block_len(),
            "scratch {} > max_block_len {}",
            scratch.allocated_bytes(),
            dec.max_block_len()
        );
    }
}

fuzz_target!(|data: &[u8]| {
    let (head, frame) = data.split_at(data.len().min(PARAMS_LEN));
    let Ok(params) = Params::arbitrary(&mut Unstructured::new(head)) else {
        return;
    };
    let max_decoded = match params.limit {
        0 => MAX_DECODED,
        n => n as usize % (MAX_DECODED + 1),
    };
    let derived = DecodeLimits::new(max_decoded);
    let limits = match params.working {
        0 => derived,
        n => derived.with_max_working_bytes(n as usize % (derived.max_working_bytes() + 1)),
    };

    let full = decompress_with_limits(frame, limits);
    if let Ok(out) = &full {
        assert!(out.len() <= limits.max_decoded_bytes());
    }

    match BloscBlockDecoder::open_with_limits(frame, limits) {
        Ok(dec) => {
            let estimate = dec.working_bytes_estimate();
            assert!(estimate <= limits.max_working_bytes());
            assert!(dec.nbytes() <= limits.max_decoded_bytes());
            assert!(dec.max_block_len() <= dec.nbytes());
            let order = block_order(params.order_seed, dec.nblocks());

            if let Ok(out) = &full {
                assert_eq!(out.len(), dec.nbytes());
                if let Some(raw) = dec.memcpy_slice() {
                    assert_eq!(raw, &out[..]);
                } else {
                    // Assemble in shuffled order with one reused scratch.
                    let mut assembled = vec![0u8; dec.nbytes()];
                    let mut scratch = BloscScratch::default();
                    let mut visit: Vec<usize> = (0..dec.nblocks()).collect();
                    let mut state = u64::from(params.order_seed);
                    for i in (1..visit.len()).rev() {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        visit.swap(i, (state >> 33) as usize % (i + 1));
                    }
                    for j in visit {
                        let start = j * dec.blocksize();
                        let len = dec.block_len(j);
                        let n = dec
                            .decode_block_into(j, &mut assembled[start..start + len], &mut scratch)
                            .expect("block decode failed although the whole frame decoded");
                        assert_eq!(n, len);
                    }
                    assert_eq!(&assembled, out, "block assembly differs from whole decode");
                    assert!(scratch.allocated_bytes() <= dec.max_block_len());
                    assert!(out.len() + scratch.allocated_bytes() <= estimate);
                }
            }

            let mut scratch = BloscScratch::default();
            exercise(
                &dec,
                &order,
                &params,
                full.as_deref().ok(),
                &mut scratch,
                |_| true,
            );
        }
        Err(e) => assert!(
            full.is_err(),
            "open failed ({e}) but whole decode succeeded"
        ),
    }

    // Prefix decoding: a cut of the frame, told the full on-disk length.
    let cut = match params.cut {
        0 => frame.len(),
        n => n as usize % (frame.len() + 1),
    };
    let prefix = &frame[..cut];
    if let Ok(Some(pdec)) =
        BloscBlockDecoder::open_prefix_with_limits(prefix, frame.len() as u64, limits)
    {
        assert!(pdec.working_bytes_estimate() <= limits.max_working_bytes());
        let order = block_order(params.order_seed.rotate_left(16), pdec.nblocks());
        let mut scratch = BloscScratch::default();
        exercise(
            &pdec,
            &order,
            &params,
            full.as_deref().ok(),
            &mut scratch,
            |j| pdec.block_in_prefix(j),
        );
    }
});
