//! Opt-in WebAssembly (`wasm32`) `simd128` 4-stream Huffman (4X1/4X2) and fused FSE sequence
//! fastloops for Zstandard (`feature = "simd"` with `-C target-feature=+simd128`).
//!
//! All arithmetic is audited for 32-bit `usize` (`slice.len() <= isize::MAX = 2^31 - 1`) and
//! works identically in `no_std` builds.

use crate::simd_intrinsics::wasm128::*;

use super::{
    BackBitReader, Error, HUF_TABLE_SIZE, LL_MAX_LOG, ML_MAX_LOG, OF_MAX_LOG, SeqFseEntry,
    decode_long_sequence_bits,
};

/// Keep the low `n & 63` bits of `x` (valid for all `0 <= n < 64`).
#[inline(always)]
fn mask_low_bits(x: u64, n: u32) -> u64 {
    x & (1u64.wrapping_shl(n) - 1)
}

/// 16-byte-aligned WASM `i8x16.swizzle` pattern masks for overlapping match offsets `2..16`.
///
/// For each `offset` in `2..16`, `SMALL_DIST_SHUF.0[offset][i] = i % offset`, so a single
/// `u8x16_swizzle` expands the `offset`-byte pattern to fill a 16-byte vector.
#[repr(C, align(16))]
struct AlignedShuf([[u8; 16]; 16]);

static SMALL_DIST_SHUF: AlignedShuf = AlignedShuf([
    [0; 16],
    [0; 16],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], // 2 -> step 16
    [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0], // 3 -> step 15
    [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3], // 4 -> step 16
    [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0], // 5 -> step 15
    [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3], // 6 -> step 12
    [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1], // 7 -> step 14
    [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7], // 8 -> step 16
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6], // 9 -> step 9
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5], // 10 -> step 10
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4], // 11 -> step 11
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3], // 12 -> step 12
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2], // 13 -> step 13
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 1], // 14 -> step 14
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0], // 15 -> step 15
]);

/// Exact multiple of `offset` fitting in `<= 16` bytes for each `offset` in `0..16`.
static SMALL_DIST_STEP: [u8; 16] = [0, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15];

/// Raw-pointer 4-stream 4X1 Huffman fastloop for `wasm32` with sentinel-bit containers
/// (5 symbols/stream = 20 bytes/iter, zero bounds checks in the inner loop).
///
/// # Safety
/// - For each stream `k` with `in_k.len() >= 8`, `*b_k_ptr <= in_k.len() - 8` and `*b_k_bits <= 8`.
/// - `part == dst.len().div_ceil(4)` and `3 * part <= dst.len()`.
/// - Every entry in `table` must encode a valid bit count in `1..=11` in its low byte.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn huf_decode_4streams_x1_wasm128(
    in0: &[u8],
    in1: &[u8],
    in2: &[u8],
    in3: &[u8],
    b0_ptr: &mut usize,
    b0_c: &mut u64,
    b0_bits: &mut u32,
    b1_ptr: &mut usize,
    b1_c: &mut u64,
    b1_bits: &mut u32,
    b2_ptr: &mut usize,
    b2_c: &mut u64,
    b2_bits: &mut u32,
    b3_ptr: &mut usize,
    b3_c: &mut u64,
    b3_bits: &mut u32,
    dst: &mut [u8],
    part: usize,
    table: &[u16; HUF_TABLE_SIZE],
) -> usize {
    let fast_limit = dst.len() - 3 * part;
    if in0.len() < 8 || in1.len() < 8 || in2.len() < 8 || in3.len() < 8 || fast_limit < 5 {
        return 0;
    }

    let tbl = table.as_ptr();

    let in0_base = in0.as_ptr();
    let in1_base = in1.as_ptr();
    let in2_base = in2.as_ptr();
    let in3_base = in3.as_ptr();

    // SAFETY: Each `in_k.len() >= 8` and `*b_k_ptr <= in_k.len() - 8`.
    let (in0_lim, in1_lim, in2_lim, in3_lim) = unsafe {
        (
            in0_base.add(8),
            in1_base.add(8),
            in2_base.add(8),
            in3_base.add(8),
        )
    };
    // SAFETY: `*b_k_ptr <= in_k.len() - 8 < in_k.len()`.
    let (mut p0, mut p1, mut p2, mut p3) = unsafe {
        (
            in0_base.add(*b0_ptr),
            in1_base.add(*b1_ptr),
            in2_base.add(*b2_ptr),
            in3_base.add(*b3_ptr),
        )
    };

    let (mut bb0, mut bb1, mut bb2, mut bb3) = (*b0_bits, *b1_bits, *b2_bits, *b3_bits);
    // SAFETY: When `p_k >= in_k_lim` (`in_k_base + 8`), `bb_k >> 3` is `0` or `1`.
    unsafe {
        if p0 >= in0_lim {
            p0 = p0.sub((bb0 >> 3) as usize);
            bb0 &= 7;
        }
        if p1 >= in1_lim {
            p1 = p1.sub((bb1 >> 3) as usize);
            bb1 &= 7;
        }
        if p2 >= in2_lim {
            p2 = p2.sub((bb2 >> 3) as usize);
            bb2 &= 7;
        }
        if p3 >= in3_lim {
            p3 = p3.sub((bb3 >> 3) as usize);
            bb3 &= 7;
        }
    }
    if bb0 > 7 || bb1 > 7 || bb2 > 7 || bb3 > 7 {
        return 0;
    }

    // SAFETY: `p_k >= in_k_base` and `p_k <= in_k_end - 8`.
    let (mut c0, mut c1, mut c2, mut c3) = unsafe {
        (
            (p0.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(bb0),
            (p1.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(bb1),
            (p2.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(bb2),
            (p3.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(bb3),
        )
    };

    let dst_base = dst.as_mut_ptr();
    let mut o0 = dst_base;
    // SAFETY: `3 * part <= dst.len()`, so `2 * part <= dst.len()` and `fast_limit - 5 <= part`.
    let (mut o2, o0_end) = unsafe { (dst_base.add(2 * part), dst_base.add(fast_limit - 5)) };

    macro_rules! step_x1 {
        ($c:ident) => {{
            let e = *tbl.add(($c >> 53) as usize);
            $c = $c.wrapping_shl(u32::from(e));
            (e >> 8) as u8
        }};
    }

    while o0 <= o0_end && p0 >= in0_lim && p1 >= in1_lim && p2 >= in2_lim && p3 >= in3_lim {
        let rem_p = ((p0 as usize) - (in0_lim as usize))
            .min((p1 as usize) - (in1_lim as usize))
            .min((p2 as usize) - (in2_lim as usize))
            .min((p3 as usize) - (in3_lim as usize));
        let n_p = (rem_p >> 3) + 1;
        let n_o = (((o0_end as usize) - (o0 as usize)) / 5) + 1;
        let iters = n_p.min(n_o);
        for _ in 0..iters {
            // SAFETY: Across all `iters` steps, `p_k >= in_k_base + 8` and `p_k <= in_k_end - 8`,
            // `(c_k >> 53) < 2048`, `o0 <= dst_base + fast_limit - 5`, `o2 == o0 + 2*part`, and
            // `3*part + fast_limit == dst.len()`.
            unsafe {
                let s00 = step_x1!(c0);
                let s10 = step_x1!(c1);
                let s20 = step_x1!(c2);
                let s30 = step_x1!(c3);

                let s01 = step_x1!(c0);
                let s11 = step_x1!(c1);
                let s21 = step_x1!(c2);
                let s31 = step_x1!(c3);

                let s02 = step_x1!(c0);
                let s12 = step_x1!(c1);
                let s22 = step_x1!(c2);
                let s32 = step_x1!(c3);

                let s03 = step_x1!(c0);
                let s13 = step_x1!(c1);
                let s23 = step_x1!(c2);
                let s33 = step_x1!(c3);

                let s04 = step_x1!(c0);
                let s14 = step_x1!(c1);
                let s24 = step_x1!(c2);
                let s34 = step_x1!(c3);

                o0.cast::<u32>()
                    .write_unaligned(u32::from_ne_bytes([s00, s01, s02, s03]));
                *o0.add(4) = s04;

                let o1 = o0.add(part);
                o1.cast::<u32>()
                    .write_unaligned(u32::from_ne_bytes([s10, s11, s12, s13]));
                *o1.add(4) = s14;

                o2.cast::<u32>()
                    .write_unaligned(u32::from_ne_bytes([s20, s21, s22, s23]));
                *o2.add(4) = s24;

                let o3 = o2.add(part);
                o3.cast::<u32>()
                    .write_unaligned(u32::from_ne_bytes([s30, s31, s32, s33]));
                *o3.add(4) = s34;

                o0 = o0.add(5);
                o2 = o2.add(5);

                let tz0 = c0.trailing_zeros();
                p0 = p0.sub((tz0 >> 3) as usize);
                c0 = (p0.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(tz0 & 7);

                let tz1 = c1.trailing_zeros();
                p1 = p1.sub((tz1 >> 3) as usize);
                c1 = (p1.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(tz1 & 7);

                let tz2 = c2.trailing_zeros();
                p2 = p2.sub((tz2 >> 3) as usize);
                c2 = (p2.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(tz2 & 7);

                let tz3 = c3.trailing_zeros();
                p3 = p3.sub((tz3 >> 3) as usize);
                c3 = (p3.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(tz3 & 7);
            }
        }
    }

    // SAFETY: `p_k >= in_k_base`, `p_k <= in_k_end - 8`, and `o0 >= dst_base`.
    unsafe {
        *b0_ptr = p0.offset_from(in0_base) as usize;
        *b1_ptr = p1.offset_from(in1_base) as usize;
        *b2_ptr = p2.offset_from(in2_base) as usize;
        *b3_ptr = p3.offset_from(in3_base) as usize;
        *b0_c = p0.cast::<u64>().read_unaligned().to_le();
        *b1_c = p1.cast::<u64>().read_unaligned().to_le();
        *b2_c = p2.cast::<u64>().read_unaligned().to_le();
        *b3_c = p3.cast::<u64>().read_unaligned().to_le();
        *b0_bits = c0.trailing_zeros();
        *b1_bits = c1.trailing_zeros();
        *b2_bits = c2.trailing_zeros();
        *b3_bits = c3.trailing_zeros();
        o0.offset_from(dst_base) as usize
    }
}

/// Raw-pointer 4-stream 2-symbol-at-a-time (`4X2`) Huffman fastloop for `wasm32`.
///
/// # Safety
/// - For each stream `k` with `in_k.len() >= 8`, `*b_k_ptr <= in_k.len() - 8` and `*b_k_bits <= 8`.
/// - `part == dst.len().div_ceil(4)` and `3 * part <= dst.len()`.
/// - Every entry in `x2_table` must have `nb_bits` in `1..=11` and `count` in `1..=2`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn huf_decode_4streams_x2_wasm128(
    in0: &[u8],
    in1: &[u8],
    in2: &[u8],
    in3: &[u8],
    b0_ptr: &mut usize,
    b0_c: &mut u64,
    b0_bits: &mut u32,
    b1_ptr: &mut usize,
    b1_c: &mut u64,
    b1_bits: &mut u32,
    b2_ptr: &mut usize,
    b2_c: &mut u64,
    b2_bits: &mut u32,
    b3_ptr: &mut usize,
    b3_c: &mut u64,
    b3_bits: &mut u32,
    dst: &mut [u8],
    part: usize,
    x2_table: &[u32; HUF_TABLE_SIZE],
) -> [usize; 4] {
    let total = dst.len();
    let fast_limit = total - 3 * part;
    if in0.len() < 8 || in1.len() < 8 || in2.len() < 8 || in3.len() < 8 || fast_limit < 11 {
        return [0; 4];
    }

    let tbl = x2_table.as_ptr();

    let in0_base = in0.as_ptr();
    let in1_base = in1.as_ptr();
    let in2_base = in2.as_ptr();
    let in3_base = in3.as_ptr();

    // SAFETY: Each `in_k.len() >= 8` and `*b_k_ptr <= in_k.len() - 8`.
    let (in0_lim, in1_lim, in2_lim, in3_lim) = unsafe {
        (
            in0_base.add(8),
            in1_base.add(8),
            in2_base.add(8),
            in3_base.add(8),
        )
    };
    // SAFETY: `*b_k_ptr <= in_k.len() - 8 < in_k.len()`.
    let (mut p0, mut p1, mut p2, mut p3) = unsafe {
        (
            in0_base.add(*b0_ptr),
            in1_base.add(*b1_ptr),
            in2_base.add(*b2_ptr),
            in3_base.add(*b3_ptr),
        )
    };

    let (mut bb0, mut bb1, mut bb2, mut bb3) = (*b0_bits, *b1_bits, *b2_bits, *b3_bits);
    // SAFETY: When `p_k >= in_k_lim` (`in_k_base + 8`), `bb_k >> 3` is `0` or `1`.
    unsafe {
        if p0 >= in0_lim {
            p0 = p0.sub((bb0 >> 3) as usize);
            bb0 &= 7;
        }
        if p1 >= in1_lim {
            p1 = p1.sub((bb1 >> 3) as usize);
            bb1 &= 7;
        }
        if p2 >= in2_lim {
            p2 = p2.sub((bb2 >> 3) as usize);
            bb2 &= 7;
        }
        if p3 >= in3_lim {
            p3 = p3.sub((bb3 >> 3) as usize);
            bb3 &= 7;
        }
    }
    if bb0 > 7 || bb1 > 7 || bb2 > 7 || bb3 > 7 {
        return [0; 4];
    }

    // SAFETY: `p_k >= in_k_base` and `p_k <= in_k_end - 8`.
    let (mut c0, mut c1, mut c2, mut c3) = unsafe {
        (
            (p0.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(bb0),
            (p1.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(bb1),
            (p2.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(bb2),
            (p3.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(bb3),
        )
    };

    let dst_base = dst.as_mut_ptr();
    // SAFETY: `3 * part <= total` and `total - 3 * part >= 11` (hence `part >= 11`).
    let (d0_base, d1_base, d2_base, d3_base) = unsafe {
        (
            dst_base,
            dst_base.add(part),
            dst_base.add(2 * part),
            dst_base.add(3 * part),
        )
    };
    let (mut o0, mut o1, mut o2, mut o3) = (d0_base, d1_base, d2_base, d3_base);
    // SAFETY: Each stream has length >= 11, so `d_k_base + len_k - 11 >= d_k_base`.
    let (o0_end, o1_end, o2_end, o3_end) = unsafe {
        (
            d1_base.sub(11),
            d2_base.sub(11),
            d3_base.sub(11),
            dst_base.add(total - 11),
        )
    };

    macro_rules! step_x2 {
        ($c:ident, $o:ident) => {{
            let e = *tbl.add(($c >> 53) as usize);
            $c = $c.wrapping_shl(e);
            $o.cast::<u16>().write_unaligned(((e >> 8) as u16).to_le());
            $o = $o.add((e >> 24) as usize);
        }};
    }

    while o0 <= o0_end
        && o1 <= o1_end
        && o2 <= o2_end
        && o3 <= o3_end
        && p0 >= in0_lim
        && p1 >= in1_lim
        && p2 >= in2_lim
        && p3 >= in3_lim
    {
        let rem_p = ((p0 as usize) - (in0_lim as usize))
            .min((p1 as usize) - (in1_lim as usize))
            .min((p2 as usize) - (in2_lim as usize))
            .min((p3 as usize) - (in3_lim as usize));
        let rem_o = ((o0_end as usize) - (o0 as usize))
            .min((o1_end as usize) - (o1 as usize))
            .min((o2_end as usize) - (o2 as usize))
            .min((o3_end as usize) - (o3 as usize));
        let iters = ((rem_p >> 3) + 1).min((rem_o >> 4) + 1);
        for _ in 0..iters {
            // SAFETY: Across all `iters` steps, `o_k <= stream_k_end - 11` and `p_k >= in_k_base + 8`.
            // Max byte touched is `o_k + 9 <= stream_k_end - 2`, ensuring streams never overlap.
            unsafe {
                step_x2!(c0, o0);
                step_x2!(c1, o1);
                step_x2!(c2, o2);
                step_x2!(c3, o3);

                step_x2!(c0, o0);
                step_x2!(c1, o1);
                step_x2!(c2, o2);
                step_x2!(c3, o3);

                step_x2!(c0, o0);
                step_x2!(c1, o1);
                step_x2!(c2, o2);
                step_x2!(c3, o3);

                step_x2!(c0, o0);
                step_x2!(c1, o1);
                step_x2!(c2, o2);
                step_x2!(c3, o3);

                step_x2!(c0, o0);
                step_x2!(c1, o1);
                step_x2!(c2, o2);
                step_x2!(c3, o3);

                let tz0 = c0.trailing_zeros();
                p0 = p0.sub((tz0 >> 3) as usize);
                c0 = (p0.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(tz0 & 7);

                let tz1 = c1.trailing_zeros();
                p1 = p1.sub((tz1 >> 3) as usize);
                c1 = (p1.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(tz1 & 7);

                let tz2 = c2.trailing_zeros();
                p2 = p2.sub((tz2 >> 3) as usize);
                c2 = (p2.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(tz2 & 7);

                let tz3 = c3.trailing_zeros();
                p3 = p3.sub((tz3 >> 3) as usize);
                c3 = (p3.cast::<u64>().read_unaligned().to_le() | 1).wrapping_shl(tz3 & 7);
            }
        }
    }

    // SAFETY: `p_k >= in_k_base`, `p_k <= in_k_end - 8`, and `o_k >= d_k_base`.
    unsafe {
        *b0_ptr = p0.offset_from(in0_base) as usize;
        *b1_ptr = p1.offset_from(in1_base) as usize;
        *b2_ptr = p2.offset_from(in2_base) as usize;
        *b3_ptr = p3.offset_from(in3_base) as usize;
        *b0_c = p0.cast::<u64>().read_unaligned().to_le();
        *b1_c = p1.cast::<u64>().read_unaligned().to_le();
        *b2_c = p2.cast::<u64>().read_unaligned().to_le();
        *b3_c = p3.cast::<u64>().read_unaligned().to_le();
        *b0_bits = c0.trailing_zeros();
        *b1_bits = c1.trailing_zeros();
        *b2_bits = c2.trailing_zeros();
        *b3_bits = c3.trailing_zeros();
        [
            o0.offset_from(d0_base) as usize,
            o1.offset_from(d1_base) as usize,
            o2.offset_from(d2_base) as usize,
            o3.offset_from(d3_base) as usize,
        ]
    }
}

/// Mutable state passed into and updated by [`execute_sequences_wasm128`].
pub(crate) struct SeqFastState {
    pub(crate) seq_idx: usize,
    pub(crate) br_ptr: usize,
    pub(crate) br_container: u64,
    pub(crate) br_bits: u32,
    pub(crate) lit_pos: usize,
    pub(crate) out_pos: usize,
    pub(crate) rep0: usize,
    pub(crate) rep1: usize,
    pub(crate) rep2: usize,
    pub(crate) ll_state: usize,
    pub(crate) of_state: usize,
    pub(crate) ml_state: usize,
}

/// Cold out-of-line WASM `simd128` helper for copying long literal runs (`rem > 0`) when at least 32 bytes
/// of wild slack exist past the end of both `s` and `d`.
///
/// # Safety
/// Caller must ensure `s` and `d` each have at least `rem.div_ceil(32) * 32` valid
/// non-overlapping bytes.
#[cold]
#[inline(never)]
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
pub(crate) unsafe fn copy_literals_long_wasm128(mut s: *const u8, mut d: *mut u8, rem: usize) {
    // SAFETY: Caller guarantees non-overlapping 32-byte wild slack on both `s` and `d`.
    unsafe {
        let d_end = d.add(rem);
        while d < d_end {
            let v0 = v128_load(s.cast::<v128>());
            let v1 = v128_load(s.add(16).cast::<v128>());
            v128_store(d.cast::<v128>(), v0);
            v128_store(d.add(16).cast::<v128>(), v1);
            s = s.add(32);
            d = d.add(32);
        }
    }
}

/// Raw-pointer WebAssembly `simd128` fused FSE sequence decode + execution fastloop.
///
/// # Safety
/// - `ll_table`, `of_table`, and `ml_table` must be validated FSE tables whose entries preserve
///   `state < (1 << active_log)` for each table, with initial `state.{ll,of,ml}_state` in bounds.
/// - Whenever `bitstream.len() >= 8`, `state.br_ptr <= bitstream.len() - 8`, and `br_bits <= 64`
///   at every raw reload.
/// - `state.lit_pos <= lits_len <= lits.len()`, and when `HAS_LIT_SLACK` is true,
///   `lits.len() >= lits_len + 64`.
/// - `state.out_pos <= block_limit <= dst.len()` and
///   `dst_fast_limit <= block_limit.saturating_sub(64)`.
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn execute_sequences_wasm128<
    const HAS_LIT_SLACK: bool,
    const CHECK_WINDOW: bool,
>(
    bitstream: &[u8],
    last_seq: usize,
    lits: &[u8],
    lits_len: usize,
    dst: &mut [u8],
    block_limit: usize,
    dst_fast_limit: usize,
    max_offset: usize,
    ll_table: &[SeqFseEntry; 1 << LL_MAX_LOG],
    of_table: &[SeqFseEntry; 1 << OF_MAX_LOG],
    ml_table: &[SeqFseEntry; 1 << ML_MAX_LOG],
    state: &mut SeqFastState,
) -> Result<(), Error> {
    if bitstream.len() < 8 {
        return Ok(());
    }

    let bs_base = bitstream.as_ptr();
    let lits_base = lits.as_ptr();
    let lits_buf_len = lits.len();
    let dst_base = dst.as_mut_ptr();
    let dst_len = dst.len();

    let ll_ptr = ll_table.as_ptr();
    let of_ptr = of_table.as_ptr();
    let ml_ptr = ml_table.as_ptr();

    let mut seq_idx = state.seq_idx;
    let mut br_ptr = state.br_ptr;
    let mut br_container = state.br_container;
    let mut br_bits = state.br_bits;
    let mut lit_pos = state.lit_pos;
    let mut out_pos = state.out_pos;
    let mut rep0 = state.rep0;
    let mut rep1 = state.rep1;
    let mut rep2 = state.rep2;
    let mut ll_state = state.ll_state;
    let mut of_state = state.of_state;
    let mut ml_state = state.ml_state;

    if out_pos > dst_fast_limit {
        return Ok(());
    }
    debug_assert!(ll_state < (1 << LL_MAX_LOG));
    debug_assert!(of_state < (1 << OF_MAX_LOG));
    debug_assert!(ml_state < (1 << ML_MAX_LOG));

    while seq_idx < last_seq && br_ptr >= 8 {
        // SAFETY: Validated FSE tables keep `ll_state < 512`, `of_state < 256`, `ml_state < 512`.
        let (ll_e, of_e, ml_e) = unsafe {
            (
                *ll_ptr.add(ll_state),
                *of_ptr.add(of_state),
                *ml_ptr.add(ml_state),
            )
        };

        let bytes = (br_bits >> 3) as usize;
        br_ptr -= bytes;
        br_bits &= 7;
        // SAFETY: `br_ptr + 8 <= bitstream.len()`.
        br_container = unsafe { bs_base.add(br_ptr).cast::<u64>().read_unaligned().to_le() };

        let of_ab = u32::from(of_e.nb_add_bits);
        let ml_ab = u32::from(ml_e.nb_add_bits);
        let ll_ab = u32::from(ll_e.nb_add_bits);
        let add_bits = of_ab + ml_ab + ll_ab;

        let (offset_value, match_len, lit_len) = if add_bits <= 31 {
            let rem = 64u32 - br_bits;
            let p0 = rem - of_ab;
            let p1 = p0 - ml_ab;
            let p2 = p1 - ll_ab;
            let ll_nb = u32::from(ll_e.nb_bits);
            let ml_nb = u32::from(ml_e.nb_bits);
            let of_nb = u32::from(of_e.nb_bits);
            let p3 = p2 - ll_nb;
            let p4 = p3 - ml_nb;
            let p5 = p4 - of_nb;

            let of_extra = mask_low_bits(br_container.wrapping_shr(p0), of_ab) as u32;
            let ml_extra = mask_low_bits(br_container.wrapping_shr(p1), ml_ab) as u32;
            let ll_extra = mask_low_bits(br_container.wrapping_shr(p2), ll_ab) as u32;

            ll_state = ll_e.next_state as usize
                + mask_low_bits(br_container.wrapping_shr(p3), ll_nb) as usize;
            ml_state = ml_e.next_state as usize
                + mask_low_bits(br_container.wrapping_shr(p4), ml_nb) as usize;
            of_state = of_e.next_state as usize
                + mask_low_bits(br_container.wrapping_shr(p5), of_nb) as usize;

            br_bits = 64 - p5;

            (
                of_e.base_value + of_extra,
                (ml_e.base_value + ml_extra) as usize,
                (ll_e.base_value + ll_extra) as usize,
            )
        } else {
            let br = BackBitReader {
                src: bitstream,
                ptr: br_ptr,
                container: br_container,
                bits_consumed: br_bits,
            };
            let (next_br, ov, ml, ll, [nll, nml, nof]) =
                decode_long_sequence_bits(br, ll_e, of_e, ml_e)?;
            br_ptr = next_br.ptr;
            br_container = next_br.container;
            br_bits = next_br.bits_consumed;
            ll_state = nll;
            ml_state = nml;
            of_state = nof;
            (ov, ml, ll)
        };

        // Branchless repeat-offset resolution & history update (RFC 8878 §3.1.2.5).
        let idx = (offset_value as usize).wrapping_sub(usize::from(lit_len != 0));
        let r01 = core::hint::select_unpredictable(idx == 0, rep0, rep1);
        let r23 = core::hint::select_unpredictable(idx == 2, rep2, rep0.wrapping_sub(1));
        let rep_off = core::hint::select_unpredictable(idx < 2, r01, r23);
        let offset = core::hint::select_unpredictable(
            of_ab > 1,
            offset_value.wrapping_sub(3) as usize,
            rep_off,
        );
        rep2 = core::hint::select_unpredictable(idx >= 2, rep1, rep2);
        rep1 = core::hint::select_unpredictable(idx != 0, rep0, rep1);
        rep0 = offset;

        let lit_end = lit_pos + lit_len;
        let match_start_pos = out_pos + lit_len;
        let seq_end = match_start_pos + match_len;
        let max_lookback = if CHECK_WINDOW {
            match_start_pos.min(max_offset)
        } else {
            match_start_pos
        };

        // Same check order as `execute_sequence_exact`: literal overrun, then output
        // overrun, then offset validity.
        if lit_end > lits_len {
            return Err(Error::Malformed);
        }
        if seq_end > block_limit {
            return Err(if seq_end > dst_len {
                Error::OutputTooSmall
            } else {
                Error::Malformed
            });
        }
        if offset.wrapping_sub(1) >= max_lookback {
            return Err(Error::Malformed);
        }

        if seq_end <= dst_fast_limit {
            // SAFETY: `seq_end <= dst_fast_limit <= dst_len - 64`, so wild writes up to
            // `seq_end + 32` are strictly within `dst`. `offset >= 1` and
            // `offset <= match_start_pos`, so `match_p >= dst_base`.
            // When `HAS_LIT_SLACK` is true, `lits.len() >= lits_len + 64`, so 32B wild
            // reads from `lits_base.add(lit_pos..lit_end)` are always in-bounds.
            unsafe {
                if HAS_LIT_SLACK {
                    let s = lits_base.add(lit_pos);
                    let d = dst_base.add(out_pos);
                    let v0 = v128_load(s.cast::<v128>());
                    let v1 = v128_load(s.add(16).cast::<v128>());
                    v128_store(d.cast::<v128>(), v0);
                    v128_store(d.add(16).cast::<v128>(), v1);
                    if lit_len > 32 {
                        copy_literals_long_wasm128(s.add(32), d.add(32), lit_len - 32);
                    }
                } else if lit_len <= 16 && lit_pos + 16 <= lits_buf_len {
                    let v = v128_load(lits_base.add(lit_pos).cast::<v128>());
                    v128_store(dst_base.add(out_pos).cast::<v128>(), v);
                } else if lit_len > 0 {
                    let src_p = lits_base.add(lit_pos);
                    let dst_p = dst_base.add(out_pos);
                    if lit_end + 32 <= lits_buf_len {
                        copy_literals_long_wasm128(src_p, dst_p, lit_len);
                    } else {
                        core::ptr::copy_nonoverlapping(src_p, dst_p, lit_len);
                    }
                }
                lit_pos = lit_end;
                out_pos = match_start_pos;

                let out_p = dst_base.add(out_pos);
                let match_p = out_p.sub(offset);
                let match_end = dst_base.add(seq_end);

                if offset >= 16 {
                    let v0 = v128_load(match_p.cast::<v128>());
                    v128_store(out_p.cast::<v128>(), v0);
                    let v1 = v128_load(match_p.add(16).cast::<v128>());
                    v128_store(out_p.add(16).cast::<v128>(), v1);
                    if match_len > 32 {
                        let mut s = match_p.add(32);
                        let mut d = out_p.add(32);
                        while d < match_end {
                            let a = v128_load(s.cast::<v128>());
                            v128_store(d.cast::<v128>(), a);
                            let b = v128_load(s.add(16).cast::<v128>());
                            v128_store(d.add(16).cast::<v128>(), b);
                            s = s.add(32);
                            d = d.add(32);
                        }
                    }
                } else if offset == 1 {
                    let fill = if lit_len > 0 {
                        *lits_base.add(lit_end - 1)
                    } else {
                        *out_p.sub(1)
                    };
                    let v = u8x16_splat(fill);
                    v128_store(out_p.cast::<v128>(), v);
                    v128_store(out_p.add(16).cast::<v128>(), v);
                    if match_len > 32 {
                        let mut d = out_p.add(32);
                        while d < match_end {
                            v128_store(d.cast::<v128>(), v);
                            v128_store(d.add(16).cast::<v128>(), v);
                            d = d.add(32);
                        }
                    }
                } else {
                    // Overlapping `2 <= offset < 16`: single-instruction WASM `i8x16.swizzle` expansion.
                    let raw = v128_load(match_p.cast::<v128>());
                    let mask = v128_load(SMALL_DIST_SHUF.0[offset].as_ptr().cast::<v128>());
                    let pat16 = u8x16_swizzle(raw, mask);
                    let step = SMALL_DIST_STEP[offset] as usize;
                    if step == 16 {
                        v128_store(out_p.cast::<v128>(), pat16);
                        v128_store(out_p.add(16).cast::<v128>(), pat16);
                        if match_len > 32 {
                            let mut d = out_p.add(32);
                            while d < match_end {
                                v128_store(d.cast::<v128>(), pat16);
                                v128_store(d.add(16).cast::<v128>(), pat16);
                                d = d.add(32);
                            }
                        }
                    } else {
                        v128_store(out_p.cast::<v128>(), pat16);
                        if match_len > step {
                            v128_store(out_p.add(step).cast::<v128>(), pat16);
                            if match_len > step * 2 {
                                let mut d = out_p.add(step * 2);
                                while d < match_end {
                                    v128_store(d.cast::<v128>(), pat16);
                                    d = d.add(step);
                                }
                            }
                        }
                    }
                }
            }
            out_pos = seq_end;
        } else {
            if seq_end > block_limit {
                return Err(if seq_end > dst_len {
                    Error::OutputTooSmall
                } else {
                    Error::Malformed
                });
            }
            if lit_len > 0 {
                dst[out_pos..match_start_pos].copy_from_slice(&lits[lit_pos..lit_end]);
                lit_pos = lit_end;
                out_pos = match_start_pos;
            }
            crate::lz4::copy_match_general(dst, out_pos, offset, match_len);
            out_pos = seq_end;
            seq_idx += 1;
            break;
        }

        seq_idx += 1;
    }

    state.seq_idx = seq_idx;
    state.br_ptr = br_ptr;
    state.br_container = br_container;
    state.br_bits = br_bits;
    state.lit_pos = lit_pos;
    state.out_pos = out_pos;
    state.rep0 = rep0;
    state.rep1 = rep1;
    state.rep2 = rep2;
    state.ll_state = ll_state;
    state.of_state = of_state;
    state.ml_state = ml_state;
    Ok(())
}
