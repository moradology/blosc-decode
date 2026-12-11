//! `frame_prefix(frame, limit, cut, block_order)`.
//!
//! Input layout: a fixed [`Params`] header (`PARAMS_LEN` bytes, all-zero = defaults) followed
//! by the Blosc frame, so seeds are `PARAMS_LEN` zero bytes + a `.blosc` file
//! (see `fuzz/make_seeds.py`).
//!
//! Invariants:
//! * A whole-frame decode equals block-by-block assembly (random order, reused scratch).
//! * Every block that decodes from a prefix (`open_prefix` + `block_available`) equals its
//!   counterpart in the whole-frame decode, and must decode whenever the whole frame did.
//! * Out-of-range indices and short destinations are rejected without writing; bytes outside
//!   the destination slice (canaries) are never touched.
//! * Output and scratch are measured separately: output <= `max_decoded_bytes`, scratch <=
//!   `working_bytes_estimate() - nbytes`, and output + scratch <= `working_bytes_estimate()` <=
//!   working limit.
#![no_main]

use std::cell::RefCell;

use arbitrary::{Arbitrary, Unstructured};
use blosc_decode::{
    Chunk, DecodeLimits, Error, Header, PrefixOpen, Scratch, decompress_into, decompress_with,
};
use libfuzzer_sys::fuzz_target;

thread_local! {
    static REUSED_SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
}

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
    dec: &Chunk<'_>,
    order: &[usize],
    params: &Params,
    full: Option<&[u8]>,
    scratch: &mut Scratch,
    must_decode: impl Fn(usize) -> bool,
) {
    let canary = params.canary ^ 0xA5;
    let tweak = usize::from(params.dest_tweak >> 1);
    for &j in order {
        let Some(range) = dec.block_range(j) else {
            assert!(!dec.block_available(j));
            let mut buf = [canary; 2 * GUARD + 8];
            assert_eq!(
                dec.decode_block_into(j, &mut buf[GUARD..GUARD + 8], scratch),
                Err(Error::BlockOutOfRange {
                    index: j,
                    nblocks: dec.nblocks()
                })
            );
            assert!(
                buf.iter().all(|&b| b == canary),
                "write on invalid index {j}"
            );
            continue;
        };
        let bsize = range.len();
        assert!(bsize > 0 && bsize <= dec.max_block_len());
        assert!(range.end <= dec.header().nbytes());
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
            assert_eq!(
                res,
                Err(Error::OutputTooSmall {
                    needed: bsize,
                    got: dest_len
                }),
                "short destination accepted for block {j}"
            );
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
                    assert_eq!(
                        &buf[GUARD..GUARD + bsize],
                        &full[range],
                        "block {j} differs from whole-frame decode"
                    );
                }
            }
            Err(e) => {
                assert!(
                    full.is_none() || !must_decode(j),
                    "block {j} failed ({e}) although the whole frame decoded"
                );
                // A block reported available never fails for want of bytes.
                if dec.block_available(j) {
                    assert!(!matches!(e, Error::OutOfPrefix { .. }), "block {j}: {e}");
                }
            }
        }
        let scratch_budget = dec.working_bytes_estimate() - dec.header().nbytes();
        assert!(
            scratch.allocated_bytes() <= scratch_budget,
            "scratch {} > scratch budget {} (estimate {} - nbytes {})",
            scratch.allocated_bytes(),
            scratch_budget,
            dec.working_bytes_estimate(),
            dec.header().nbytes()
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

    // `Header::parse` on the 16-byte prefix must agree with `Header::parse(frame)`,
    // `Chunk::open`, and `decompress_with`.
    let parsed_header = Header::parse(frame);
    if frame.len() >= Header::LEN {
        assert_eq!(
            Header::parse(&frame[..Header::LEN]),
            parsed_header,
            "Header::parse(&frame[..Header::LEN]) differs from Header::parse(frame)"
        );
    } else {
        assert!(
            parsed_header.is_err(),
            "Header::parse accepted frame shorter than Header::LEN"
        );
    }

    let full = decompress_with(frame, limits);
    if parsed_header.is_err() {
        assert!(
            full.is_err(),
            "Header::parse rejected frame that decompress_with accepted"
        );
    }

    let canary = params.canary ^ 0xA5;
    if let Ok(out) = &full {
        assert!(out.len() <= limits.max_decoded_bytes());
        // `decompress_into` agrees when the destination is exactly the decoded size.
        let mut into = vec![0u8; out.len()];
        assert_eq!(decompress_into(frame, &mut into), Ok(out.len()));
        assert_eq!(&into, out);

        // Reused `Scratch::decompress_into`, short-dst rejection, and `Scratch::shrink_to`.
        REUSED_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let extra = usize::from(params.dest_tweak >> 1) % 8;
            let mut buf = vec![canary; 2 * GUARD + out.len() + extra];
            let n = scratch
                .decompress_into(frame, &mut buf[GUARD..GUARD + out.len() + extra])
                .expect("Scratch::decompress_into failed after decompress_with succeeded");
            assert_eq!(n, out.len());
            assert_eq!(&buf[GUARD..GUARD + n], out.as_slice());
            assert!(
                buf[..GUARD].iter().all(|&b| b == canary)
                    && buf[GUARD + n..].iter().all(|&b| b == canary),
                "Scratch::decompress_into corrupted guard or trailing bytes"
            );

            // Short destination must be rejected without writing any bytes.
            if !out.is_empty() {
                let short_len = out.len() - 1 - (usize::from(params.dest_tweak >> 1) % out.len());
                let mut sbuf = vec![canary; 2 * GUARD + short_len];
                assert_eq!(
                    scratch.decompress_into(frame, &mut sbuf[GUARD..GUARD + short_len]),
                    Err(Error::DecodedLimitExceeded {
                        declared: out.len(),
                        limit: short_len,
                    }),
                    "Scratch::decompress_into accepted short dst"
                );
                assert!(
                    sbuf.iter().all(|&b| b == canary),
                    "Scratch::decompress_into wrote into short dst"
                );
                assert_eq!(
                    scratch.decompress_into_with(
                        frame,
                        &mut sbuf[GUARD..GUARD + short_len],
                        limits,
                    ),
                    Err(Error::OutputTooSmall {
                        needed: out.len(),
                        got: short_len,
                    }),
                    "Scratch::decompress_into_with accepted short dst"
                );
                assert!(
                    sbuf.iter().all(|&b| b == canary),
                    "Scratch::decompress_into_with wrote into short dst"
                );
            }

            // `Scratch::shrink_to` with a fuzzed cap must not break subsequent decodes.
            let shrink_cap = if params.dest_tweak & 2 != 0 {
                0
            } else {
                (params.order_seed as usize) % (out.len().saturating_add(1))
            };
            scratch.shrink_to(shrink_cap);
            let mut after = vec![canary; 2 * GUARD + out.len()];
            let n2 = scratch
                .decompress_into(frame, &mut after[GUARD..GUARD + out.len()])
                .expect("Scratch::decompress_into failed after shrink_to");
            assert_eq!(n2, out.len());
            assert_eq!(&after[GUARD..GUARD + n2], out.as_slice());
            assert!(
                after[..GUARD].iter().all(|&b| b == canary)
                    && after[GUARD + n2..].iter().all(|&b| b == canary),
                "Scratch::decompress_into corrupted guard bytes after shrink_to"
            );
        });
    } else if params.dest_tweak & 2 != 0 {
        REUSED_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let cap = (params.order_seed as usize) % 4096;
            scratch.shrink_to(cap);
        });
    }

    match Chunk::open(frame, limits) {
        Ok(dec) => {
            assert_eq!(
                parsed_header.as_ref().ok(),
                Some(dec.header()),
                "Header::parse disagrees with Chunk::open"
            );
            let nbytes = dec.header().nbytes();
            let estimate = dec.working_bytes_estimate();
            assert!(estimate <= limits.max_working_bytes());
            assert!(nbytes <= limits.max_decoded_bytes());
            assert!(dec.max_block_len() <= nbytes);
            assert_eq!(dec.nblocks() == 0, nbytes == 0);
            assert!((0..dec.nblocks()).all(|j| dec.block_available(j)));
            let order = block_order(params.order_seed, dec.nblocks());

            if let Ok(out) = &full {
                assert_eq!(out.len(), nbytes);
                if let Some(raw) = dec.stored_bytes() {
                    assert_eq!(raw, &out[..]);
                }
                {
                    // Assemble in shuffled order with one reused scratch.
                    let mut assembled = vec![0u8; nbytes];
                    let mut scratch = Scratch::new();
                    let mut visit: Vec<usize> = (0..dec.nblocks()).collect();
                    let mut state = u64::from(params.order_seed);
                    for i in (1..visit.len()).rev() {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        visit.swap(i, (state >> 33) as usize % (i + 1));
                    }
                    for j in visit {
                        let range = dec.block_range(j).expect("j < nblocks");
                        let len = range.len();
                        let n = dec
                            .decode_block_into(j, &mut assembled[range], &mut scratch)
                            .expect("block decode failed although the whole frame decoded");
                        assert_eq!(n, len);
                    }
                    assert_eq!(&assembled, out, "block assembly differs from whole decode");
                    assert!(scratch.allocated_bytes() <= estimate - nbytes);
                    assert!(out.len() + scratch.allocated_bytes() <= estimate);
                }
            }

            let mut scratch = Scratch::new();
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
    let opened = Chunk::open_prefix(prefix, frame.len(), limits);
    if full.is_ok() {
        // Whatever the whole frame passes, a prefix of it passes too (or asks for more).
        assert!(opened.is_ok(), "prefix open failed: {opened:?}");
    }
    if let Ok(PrefixOpen::NeedMore { min_len }) = opened {
        assert!(min_len > cut && min_len <= frame.len());
        // Fetching `min_len` bytes always makes progress.
        if let Ok(PrefixOpen::NeedMore { min_len: next }) =
            Chunk::open_prefix(&frame[..min_len], frame.len(), limits)
        {
            assert!(next > min_len, "no progress: {min_len} -> {next}");
        }
    }
    if let Ok(PrefixOpen::Ready(pdec)) = opened {
        assert!(pdec.working_bytes_estimate() <= limits.max_working_bytes());
        let order = block_order(params.order_seed.rotate_left(16), pdec.nblocks());
        let mut scratch = Scratch::new();
        exercise(
            &pdec,
            &order,
            &params,
            full.as_deref().ok(),
            &mut scratch,
            |j| pdec.block_available(j),
        );
    }
});
