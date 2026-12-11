//! `raw_lz4(src, dst_capacity)`: differential test of `blosc_decode::lz4::decompress_into`
//! against the C reference `LZ4_decompress_safe` (lz4 1.10.0 via `lz4-sys`).
//!
//! Input layout: a 4-byte little-endian `dst_capacity` header followed by the raw LZ4 block.
//!
//! Invariants:
//! * Both decoders accept the same inputs, with one documented exception: a match with offset
//!   0 is invalid per the LZ4 block format and rejected by `blosc-decode`, while
//!   `LZ4_decompress_safe` reads from the unwritten destination position. `blosc-decode` must never accept an input the
//!   reference rejects.
//! * On success, both report the same length and produce the same bytes.
//! * Guard bytes around the destination are never touched by either decoder.
#![no_main]

use std::ffi::{c_char, c_int};

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::fuzz_target;

const GUARD: usize = 32;
const GUARD_BYTE: u8 = 0xA5;
const MAX_CAPACITY: u32 = 1 << 20;
const PARAMS_LEN: usize = 4;

#[derive(Arbitrary, Debug)]
struct Params {
    /// Destination capacity, `dst_capacity % (MAX_CAPACITY + 1)`.
    dst_capacity: u32,
}

fn reference_decode(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    let src_len = c_int::try_from(src.len()).ok()?;
    let dst_len = c_int::try_from(dst.len()).ok()?;
    // SAFETY: both pointers are valid for the lengths passed; `LZ4_decompress_safe` never
    // reads past `src_len` bytes of `src` nor writes past `dst_len` bytes of `dst`.
    let n = unsafe {
        lz4_sys::LZ4_decompress_safe(
            src.as_ptr().cast::<c_char>(),
            dst.as_mut_ptr().cast::<c_char>(),
            src_len,
            dst_len,
        )
    };
    usize::try_from(n).ok()
}

/// Whether the sequence walk of `src` reaches a match with offset 0 (stops at the first
/// truncation, like a decoder would).
fn has_zero_offset(src: &[u8]) -> bool {
    fn ext(src: &[u8], ip: &mut usize, mut len: usize) -> Option<usize> {
        loop {
            let b = *src.get(*ip)?;
            *ip += 1;
            len = len.checked_add(usize::from(b))?;
            if b != 255 {
                return Some(len);
            }
        }
    }
    let mut ip = 0usize;
    while let Some(&token) = src.get(ip) {
        ip += 1;
        let mut lit = usize::from(token >> 4);
        if lit == 15 {
            let Some(l) = ext(src, &mut ip, lit) else {
                return false;
            };
            lit = l;
        }
        ip = match ip.checked_add(lit) {
            Some(p) if p < src.len() => p,
            _ => return false, // last literals
        };
        let Some(off) = src.get(ip..ip + 2) else {
            return false;
        };
        if off == [0, 0] {
            return true;
        }
        ip += 2;
        if token & 15 == 15 && ext(src, &mut ip, 0).is_none() {
            return false;
        }
    }
    false
}

fuzz_target!(|data: &[u8]| {
    let (head, src) = data.split_at(data.len().min(PARAMS_LEN));
    let Ok(params) = Params::arbitrary(&mut Unstructured::new(head)) else {
        return;
    };
    let cap = (params.dst_capacity % (MAX_CAPACITY + 1)) as usize;

    let mut ours = vec![GUARD_BYTE; 2 * GUARD + cap];
    let got = blosc_decode::lz4::decompress_into(src, &mut ours[GUARD..GUARD + cap]);
    let mut theirs = vec![GUARD_BYTE; 2 * GUARD + cap];
    let want = reference_decode(src, &mut theirs[GUARD..GUARD + cap]);

    for (name, buf) in [("blosc-decode", &ours), ("LZ4_decompress_safe", &theirs)] {
        assert!(
            buf[..GUARD].iter().all(|&b| b == GUARD_BYTE)
                && buf[GUARD + cap..].iter().all(|&b| b == GUARD_BYTE),
            "{name} wrote outside the destination"
        );
    }

    match (got, want) {
        (Ok(n), Some(m)) => {
            assert_eq!(n, m, "decoded length differs from LZ4_decompress_safe");
            assert_eq!(
                ours[GUARD..GUARD + n],
                theirs[GUARD..GUARD + m],
                "decoded bytes differ from LZ4_decompress_safe"
            );
        }
        (Err(_), None) => {}
        (Ok(n), None) => panic!("accepted ({n} bytes) input that LZ4_decompress_safe rejects"),
        (Err(_), Some(_)) if has_zero_offset(src) => {}
        (Err(e), Some(m)) => {
            panic!("rejected ({e}) input LZ4_decompress_safe decodes to {m} bytes")
        }
    }
});
