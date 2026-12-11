//! Opt-in WebAssembly (`wasm32`) `simd128` Adler-32 and DEFLATE fastloop (`feature = "simd"`
//! with `-C target-feature=+simd128`).
//!
//! All arithmetic is audited for 32-bit `usize` (`slice.len() <= isize::MAX = 2^31 - 1`) and
//! works identically in `no_std` builds.

use crate::simd_intrinsics::wasm128::*;

use super::{
    Error, HUFFDEC_EXCEPTIONAL, HUFFDEC_SUBTABLE_POINTER, LITLEN_TABLE_SIZE, LITLEN_TABLEBITS,
    LITLEN_TABLEMASK, OFFSET_TABLE_SIZE, OFFSET_TABLEBITS, OFFSET_TABLEMASK,
};

const MOD_ADLER: u32 = 65521;

/// Horizontal sum of four `u32` lanes in a `v128` register.
#[inline(always)]
fn hsum_u32x4(v: v128) -> u64 {
    u64::from(u32x4_extract_lane::<0>(v))
        + u64::from(u32x4_extract_lane::<1>(v))
        + u64::from(u32x4_extract_lane::<2>(v))
        + u64::from(u32x4_extract_lane::<3>(v))
}

/// Compute RFC 1950 Adler-32 using 2x-unrolled WASM `simd128`
/// `u16x8_extadd_pairwise_u8x16` + `u32x4_extadd_pairwise_u16x8` + `i32x4_dot_i16x8`.
///
/// Each 16-byte block accumulates `s1` via pairwise widening sums (`<= 1020` per `u32` lane)
/// and weighted `s2` via `u16x8_extend_{low,high}_u8x16` + `i32x4_dot_i16x8` (`<= 11730` per
/// `u32` lane). Chunked at `344 * 16 = 5504 <= 5552` bytes so no `u32` lane or horizontal sum
/// can ever overflow.
///
/// # Safety
/// Caller must run on a `wasm32` target with `simd128` enabled (or under `cfg(kani)`).
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
pub(crate) unsafe fn adler32_wasm128(data: &[u8]) -> u32 {
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;

    static W_LO: [u16; 8] = [16, 15, 14, 13, 12, 11, 10, 9];
    static W_HI: [u16; 8] = [8, 7, 6, 5, 4, 3, 2, 1];

    // SAFETY: `W_LO` and `W_HI` are static 16-byte arrays.
    let (w_lo, w_hi) = unsafe {
        (
            v128_load(W_LO.as_ptr().cast::<v128>()),
            v128_load(W_HI.as_ptr().cast::<v128>()),
        )
    };
    let zero = u32x4_splat(0);

    // 344 blocks * 16 bytes = 5504 bytes per reduction chunk (<= NMAX 5552, divisible by 2).
    const MAX_BLOCKS_PER_CHUNK: usize = 344;

    let mut ptr = data.as_ptr();
    let mut rem = data.len();

    while rem >= 16 {
        let blocks = (rem / 16).min(MAX_BLOCKS_PER_CHUNK);
        let chunk_bytes = blocks * 16;

        let mut v_s1 = zero;
        let mut v_s1_acc = zero;
        let mut v_s2 = zero;

        let pairs = blocks / 2;
        let mut i = 0;
        while i < pairs {
            let off = i * 32;
            // SAFETY: `off + 32 <= pairs * 32 <= blocks * 16 <= rem`.
            let (v0, v1) = unsafe {
                (
                    v128_load(ptr.add(off).cast::<v128>()),
                    v128_load(ptr.add(off + 16).cast::<v128>()),
                )
            };

            let s1_1 = u32x4_add(
                v_s1,
                u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(v0)),
            );
            v_s1_acc = u32x4_add(v_s1_acc, u32x4_add(v_s1, s1_1));
            v_s1 = u32x4_add(
                s1_1,
                u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(v1)),
            );

            let d0 = u32x4_add(
                i32x4_dot_i16x8(u16x8_extend_low_u8x16(v0), w_lo),
                i32x4_dot_i16x8(u16x8_extend_high_u8x16(v0), w_hi),
            );
            let d1 = u32x4_add(
                i32x4_dot_i16x8(u16x8_extend_low_u8x16(v1), w_lo),
                i32x4_dot_i16x8(u16x8_extend_high_u8x16(v1), w_hi),
            );
            v_s2 = u32x4_add(v_s2, u32x4_add(d0, d1));

            i += 1;
        }

        if (blocks & 1) != 0 {
            let off = pairs * 32;
            // SAFETY: `off + 16 == blocks * 16 <= rem`.
            let v = unsafe { v128_load(ptr.add(off).cast::<v128>()) };
            v_s1_acc = u32x4_add(v_s1_acc, v_s1);
            v_s1 = u32x4_add(
                v_s1,
                u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(v)),
            );
            let d = u32x4_add(
                i32x4_dot_i16x8(u16x8_extend_low_u8x16(v), w_lo),
                i32x4_dot_i16x8(u16x8_extend_high_u8x16(v), w_hi),
            );
            v_s2 = u32x4_add(v_s2, d);
        }

        let chunk_s1 = hsum_u32x4(v_s1);
        let chunk_s1_acc = hsum_u32x4(v_s1_acc);
        let chunk_s2_w = hsum_u32x4(v_s2);

        let new_s2 =
            (s2 as u64) + (s1 as u64) * (chunk_bytes as u64) + (chunk_s1_acc << 4) + chunk_s2_w;
        let new_s1 = (s1 as u64) + chunk_s1;
        s1 = (new_s1 % (MOD_ADLER as u64)) as u32;
        s2 = (new_s2 % (MOD_ADLER as u64)) as u32;

        // SAFETY: `chunk_bytes <= rem`.
        ptr = unsafe { ptr.add(chunk_bytes) };
        rem -= chunk_bytes;
    }

    // Scalar tail (< 16 bytes).
    if rem > 0 {
        // SAFETY: `rem` bytes remain valid from `ptr`.
        let tail = unsafe { core::slice::from_raw_parts(ptr, rem) };
        for &b in tail {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }

    (s2 << 16) | s1
}

/// Branchless 64-bit fastloop refill using an unaligned little-endian load.
///
/// Uses modulo-64 `bits` (only low 6 bits are meaningful, matching WASM `i64.shl`/`i64.shr_u` shift
/// masking), allowing callers to update `bits = bits.wrapping_sub(entry)` without masking.
///
/// # Safety
/// Caller must ensure `in_ptr.add(8) <= in_end`.
#[inline(always)]
unsafe fn refill_ptr(in_ptr: &mut *const u8, bitbuf: &mut u64, bits: &mut u32) {
    // SAFETY: Caller guarantees at least 8 readable bytes at `*in_ptr`.
    let word = unsafe { core::ptr::read_unaligned((*in_ptr).cast::<u64>()) }.to_le();
    *bitbuf |= word.wrapping_shl(*bits);
    // SAFETY: `((!*bits) & 63) >> 3 <= 7`, and caller keeps `in_ptr` within the input slice.
    *in_ptr = unsafe { (*in_ptr).add((((!*bits) & 63) >> 3) as usize) };
    *bits |= 56;
}

/// Keep the low `n & 63` bits of `x` (valid for all `0 <= n < 64`).
#[inline(always)]
fn mask_low_bits(x: u64, n: u32) -> u64 {
    x & (1u64.wrapping_shl(n) - 1)
}

/// 16-byte-aligned WASM `i8x16.swizzle` shuffle masks to tile a `d`-byte pattern (`1 <= d < 16`) across 16 bytes.
#[repr(C, align(16))]
pub(crate) struct AlignedShuf(pub(crate) [[u8; 16]; 16]);

pub(crate) const SMALL_DIST_SHUF: AlignedShuf = AlignedShuf([
    [0; 16],                                               // d = 0 (unused)
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],      // d = 1
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],      // d = 2 (step 16)
    [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0],      // d = 3 (step 15)
    [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],      // d = 4 (step 16)
    [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0],      // d = 5 (step 15)
    [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3],      // d = 6 (step 12)
    [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1],      // d = 7 (step 14)
    [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7],      // d = 8 (step 16)
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6],      // d = 9 (step 9)
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5],      // d = 10 (step 10)
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4],     // d = 11 (step 11)
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3],    // d = 12 (step 12)
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2],   // d = 13 (step 13)
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 1],  // d = 14 (step 14)
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0], // d = 15 (step 15)
]);

/// Largest multiple of `d` that is `<= 16` (advance step for tiled 16-byte `u8x16_swizzle` stores).
pub(crate) const SMALL_DIST_STEP: [u8; 16] =
    [0, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15];

/// Output margin required by [`decode_huffman_fastloop_wasm128`] so wild literal + match
/// stores (up to 8 literal bytes + 32-byte unrolled match copy for `length <= 258`) stay in-bounds.
pub(crate) const FASTLOOP_OUT_MARGIN: usize = 258 + 64 + 32;

/// WASM `simd128` 32-byte wild match copy for `decode_huffman_fastloop_wasm128`.
///
/// # Safety
/// - `1 <= dist`, `out_ptr.sub(dist)` must be in-bounds of the output buffer, and
///   `out_ptr` must have at least `FASTLOOP_OUT_MARGIN - 8` writable bytes remaining
///   with `length <= 258` (all bytes in the output buffer initialized).
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
pub(crate) unsafe fn copy_match_wasm128(out_ptr: *mut u8, dist: usize, length: usize) -> *mut u8 {
    // SAFETY: Caller guarantees `1 <= dist <= written`, so `match_ptr >= out_base`.
    let match_ptr = unsafe { out_ptr.sub(dist) };
    // SAFETY: Caller guarantees `out_ptr + length + 32 <= dst.len()`.
    let match_end = unsafe { out_ptr.add(length) };

    if dist >= 16 {
        // Unconditional 32-byte WASM `simd128` copy (two 16-byte steps, valid for all `dist >= 16`
        // since the 2nd load reads at most `out_ptr`, which was just written).
        // SAFETY: `match_ptr + 16 <= out_ptr` and `out_ptr + 32 <= dst.len()`.
        unsafe {
            let v0 = v128_load(match_ptr.cast::<v128>());
            v128_store(out_ptr.cast::<v128>(), v0);
            let v1 = v128_load(match_ptr.add(16).cast::<v128>());
            v128_store(out_ptr.add(16).cast::<v128>(), v1);
            if length > 32 {
                let mut d = out_ptr.add(32);
                let mut s = match_ptr.add(32);
                while d < match_end {
                    let a = v128_load(s.cast::<v128>());
                    v128_store(d.cast::<v128>(), a);
                    let b = v128_load(s.add(16).cast::<v128>());
                    v128_store(d.add(16).cast::<v128>(), b);
                    s = s.add(32);
                    d = d.add(32);
                }
            }
        }
    } else if dist == 1 {
        // Unconditional 32-byte WASM `simd128` broadcast fill + 32-byte unrolled tail for RLE runs.
        // SAFETY: `match_ptr == out_ptr - 1 >= out_base`, `out_ptr + 32 <= dst.len()`.
        unsafe {
            let v = u8x16_splat(*match_ptr);
            v128_store(out_ptr.cast::<v128>(), v);
            v128_store(out_ptr.add(16).cast::<v128>(), v);
            if length > 32 {
                let mut d = out_ptr.add(32);
                while d < match_end {
                    v128_store(d.cast::<v128>(), v);
                    v128_store(d.add(16).cast::<v128>(), v);
                    d = d.add(32);
                }
            }
        }
    } else {
        // Overlapping `2 <= dist < 16`: single-instruction WASM `i8x16.swizzle` (`u8x16_swizzle`) expansion.
        // SAFETY: `match_ptr >= out_base` and `match_ptr + 16 <= out_ptr + 16 < dst.len()`
        // (all bytes in `dst` are initialized, and `u8x16_swizzle` only selects `0..dist`).
        unsafe {
            let raw = v128_load(match_ptr.cast::<v128>());
            let mask = v128_load(SMALL_DIST_SHUF.0[dist].as_ptr().cast::<v128>());
            let pat16 = u8x16_swizzle(raw, mask);
            let step = SMALL_DIST_STEP[dist] as usize;
            if step == 16 {
                v128_store(out_ptr.cast::<v128>(), pat16);
                v128_store(out_ptr.add(16).cast::<v128>(), pat16);
                if length > 32 {
                    let mut d = out_ptr.add(32);
                    while d < match_end {
                        v128_store(d.cast::<v128>(), pat16);
                        v128_store(d.add(16).cast::<v128>(), pat16);
                        d = d.add(32);
                    }
                }
            } else {
                v128_store(out_ptr.cast::<v128>(), pat16);
                if length > step {
                    v128_store(out_ptr.add(step).cast::<v128>(), pat16);
                    if length > step * 2 {
                        let mut d = out_ptr.add(step * 2);
                        while d < match_end {
                            v128_store(d.cast::<v128>(), pat16);
                            d = d.add(step);
                        }
                    }
                }
            }
        }
    }

    match_end
}

/// WebAssembly `simd128` DEFLATE Huffman fastloop with optional 2-symbol double-literal packing,
/// early `offset_table` preload, and 32-byte WASM `simd128` match copies.
///
/// Returns `Ok(true)` if EOB was reached in the fastloop, `Ok(false)` if the caller should
/// finish the remaining bytes in the exact tail loop.
///
/// # Safety
/// - `*in_pos_io <= src.len()` and `*out_pos_io <= dst.len()`.
/// - `litlen_table` and `offset_table` must have been produced by `build_litlen_table` and
///   `build_offset_table` (so all subtable indices are strictly in-bounds).
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn decode_huffman_fastloop_wasm128<const HAS_DOUBLE: bool>(
    src: &[u8],
    in_pos_io: &mut usize,
    bitbuf_io: &mut u64,
    bits_io: &mut u32,
    dst: &mut [u8],
    out_pos_io: &mut usize,
    litlen_table: &[u32; LITLEN_TABLE_SIZE],
    offset_table: &[u32; OFFSET_TABLE_SIZE],
    window_size: usize,
) -> Result<bool, Error> {
    const FASTLOOP_IN_MARGIN: usize = 32;

    if src.len() <= FASTLOOP_IN_MARGIN || dst.len() <= FASTLOOP_OUT_MARGIN {
        return Ok(false);
    }

    let in_base = src.as_ptr();
    // SAFETY: `*in_pos_io <= src.len()` and `src.len() > FASTLOOP_IN_MARGIN`.
    let mut in_ptr = unsafe { in_base.add(*in_pos_io) };
    // SAFETY: `src.len() > FASTLOOP_IN_MARGIN`.
    let in_fast_limit = unsafe { in_base.add(src.len().saturating_sub(FASTLOOP_IN_MARGIN)) };

    let out_base = dst.as_mut_ptr();
    // SAFETY: `*out_pos_io <= dst.len()` and `dst.len() > FASTLOOP_OUT_MARGIN`.
    let mut out_ptr = unsafe { out_base.add(*out_pos_io) };
    // SAFETY: `dst.len() > FASTLOOP_OUT_MARGIN`.
    let out_fast_limit = unsafe { out_base.add(dst.len().saturating_sub(FASTLOOP_OUT_MARGIN)) };

    let ll_ptr = litlen_table.as_ptr();
    let off_ptr = offset_table.as_ptr();

    let mut bitbuf = *bitbuf_io;
    let mut bits = *bits_io;
    let mut hit_eob = false;

    if in_ptr < in_fast_limit && out_ptr < out_fast_limit {
        // Loop invariant: `(bits & 63) >= 56` and `entry` is preloaded from `bitbuf`.
        // SAFETY: `in_ptr < in_fast_limit` guarantees >= 32 readable bytes.
        unsafe { refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits) };
        // SAFETY: Masked index `< 2048 < LITLEN_TABLE_SIZE`.
        let mut entry = unsafe { *ll_ptr.add((bitbuf as usize) & LITLEN_TABLEMASK) };

        while in_ptr < in_fast_limit && out_ptr < out_fast_limit {
            if (entry as i32) < 0 {
                // SAFETY: `out_ptr < out_fast_limit` guarantees >= 354 writable bytes.
                unsafe {
                    if HAS_DOUBLE {
                        core::ptr::write_unaligned(
                            out_ptr.cast::<u16>(),
                            ((entry >> 8) as u16).to_le(),
                        );
                        out_ptr = out_ptr.add(((entry >> 24) & 3) as usize);
                    } else {
                        *out_ptr = (entry >> 8) as u8;
                        out_ptr = out_ptr.add(1);
                    }
                }
                bitbuf = bitbuf.wrapping_shr(entry);
                bits = bits.wrapping_sub(entry);
                // SAFETY: Masked index `< 2048 < LITLEN_TABLE_SIZE`.
                entry = unsafe { *ll_ptr.add((bitbuf as usize) & LITLEN_TABLEMASK) };

                if (entry as i32) < 0 {
                    // SAFETY: At most 2 bytes written so far; >= 352 writable bytes remain.
                    unsafe {
                        if HAS_DOUBLE {
                            core::ptr::write_unaligned(
                                out_ptr.cast::<u16>(),
                                ((entry >> 8) as u16).to_le(),
                            );
                            out_ptr = out_ptr.add(((entry >> 24) & 3) as usize);
                        } else {
                            *out_ptr = (entry >> 8) as u8;
                            out_ptr = out_ptr.add(1);
                        }
                    }
                    bitbuf = bitbuf.wrapping_shr(entry);
                    bits = bits.wrapping_sub(entry);
                    // SAFETY: Masked index `< 2048 < LITLEN_TABLE_SIZE`.
                    entry = unsafe { *ll_ptr.add((bitbuf as usize) & LITLEN_TABLEMASK) };

                    if (entry as i32) < 0 {
                        // SAFETY: At most 4 bytes written so far; >= 350 writable bytes remain.
                        unsafe {
                            if HAS_DOUBLE {
                                core::ptr::write_unaligned(
                                    out_ptr.cast::<u16>(),
                                    ((entry >> 8) as u16).to_le(),
                                );
                                out_ptr = out_ptr.add(((entry >> 24) & 3) as usize);
                            } else {
                                *out_ptr = (entry >> 8) as u8;
                                out_ptr = out_ptr.add(1);
                            }
                        }
                        bitbuf = bitbuf.wrapping_shr(entry);
                        bits = bits.wrapping_sub(entry);
                        // SAFETY: Masked index `< 2048 < LITLEN_TABLE_SIZE`.
                        entry = unsafe { *ll_ptr.add((bitbuf as usize) & LITLEN_TABLEMASK) };

                        if (entry as i32) < 0 {
                            // SAFETY: At most 6 bytes written so far; >= 348 writable bytes remain.
                            unsafe {
                                if HAS_DOUBLE {
                                    core::ptr::write_unaligned(
                                        out_ptr.cast::<u16>(),
                                        ((entry >> 8) as u16).to_le(),
                                    );
                                    out_ptr = out_ptr.add(((entry >> 24) & 3) as usize);
                                } else {
                                    *out_ptr = (entry >> 8) as u8;
                                    out_ptr = out_ptr.add(1);
                                }
                            }
                            bitbuf = bitbuf.wrapping_shr(entry);
                            bits = bits.wrapping_sub(entry);
                            // SAFETY: Masked index `< 2048 < LITLEN_TABLE_SIZE`.
                            entry = unsafe { *ll_ptr.add((bitbuf as usize) & LITLEN_TABLEMASK) };
                            // SAFETY: `in_ptr < in_fast_limit` guarantees >= 32 readable bytes.
                            unsafe { refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits) };
                            continue;
                        }
                    }
                    // SAFETY: `in_ptr < in_fast_limit` guarantees >= 32 readable bytes.
                    unsafe { refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits) };
                }
            }

            if (entry & HUFFDEC_EXCEPTIONAL) != 0 {
                if (entry & HUFFDEC_SUBTABLE_POINTER) != 0 {
                    if (bits & 63) < 48 {
                        // SAFETY: `in_ptr <= in_fast_limit + 7`, >= 25 bytes remain.
                        unsafe { refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits) };
                    }
                    bitbuf >>= LITLEN_TABLEBITS;
                    bits = bits.wrapping_sub(LITLEN_TABLEBITS as u32);
                    let sub_start = ((entry >> 16) & 0x1FFF) as usize;
                    let sub_idx = mask_low_bits(bitbuf, (entry >> 8) & 0xF) as usize;
                    // SAFETY: `build_litlen_table` ensures `sub_start + sub_idx < LITLEN_TABLE_SIZE`.
                    entry = unsafe { *ll_ptr.add(sub_start + sub_idx) };

                    if (entry as i32) < 0 {
                        // SAFETY: `out_ptr < out_fast_limit + 8 < out_end`.
                        unsafe {
                            *out_ptr = (entry >> 8) as u8;
                            out_ptr = out_ptr.add(1);
                        }
                        bitbuf = bitbuf.wrapping_shr(entry);
                        bits = bits.wrapping_sub(entry);
                        // SAFETY: `in_ptr <= in_fast_limit + 14`, >= 18 bytes remain.
                        unsafe { refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits) };
                        // SAFETY: Masked index `< 2048 < LITLEN_TABLE_SIZE`.
                        entry = unsafe { *ll_ptr.add((bitbuf as usize) & LITLEN_TABLEMASK) };
                        continue;
                    }
                    if (entry & HUFFDEC_EXCEPTIONAL) != 0 {
                        let cw_len = entry & 0xFF;
                        if cw_len == 0 {
                            return Err(Error::Malformed);
                        }
                        bitbuf = bitbuf.wrapping_shr(cw_len);
                        bits = bits.wrapping_sub(cw_len);
                        hit_eob = true;
                        break;
                    }
                } else {
                    let cw_len = entry & 0xFF;
                    if cw_len == 0 {
                        return Err(Error::Malformed);
                    }
                    bitbuf = bitbuf.wrapping_shr(cw_len);
                    bits = bits.wrapping_sub(cw_len);
                    hit_eob = true;
                    break;
                }
            }

            let saved_len = bitbuf;
            bitbuf = bitbuf.wrapping_shr(entry);
            bits = bits.wrapping_sub(entry);

            // SAFETY: Masked index `< 512 < OFFSET_TABLE_SIZE`.
            let mut oentry = unsafe { *off_ptr.add((bitbuf as usize) & OFFSET_TABLEMASK) };

            let length = (((entry >> 16) & 0x1FF) as usize)
                + (mask_low_bits(saved_len, entry).wrapping_shr(entry >> 25) as usize);

            if (oentry as i32) < 0 {
                bitbuf >>= OFFSET_TABLEBITS;
                bits = bits.wrapping_sub(OFFSET_TABLEBITS as u32);
                let sub_start = ((oentry >> 16) & 0x7FFF) as usize;
                let sub_idx = mask_low_bits(bitbuf, (oentry >> 8) & 0xF) as usize;
                // SAFETY: `build_offset_table` ensures `sub_start + sub_idx < OFFSET_TABLE_SIZE`.
                oentry = unsafe { *off_ptr.add(sub_start + sub_idx) };
            }

            let saved_dist = bitbuf;
            bitbuf = bitbuf.wrapping_shr(oentry);
            bits = bits.wrapping_sub(oentry);
            let dist = ((oentry >> 16) as usize)
                + (mask_low_bits(saved_dist, oentry).wrapping_shr((oentry >> 8) & 0xF) as usize);

            // SAFETY: `out_ptr >= out_base`.
            let written = unsafe { out_ptr.offset_from(out_base) } as usize;
            if dist.wrapping_sub(1) >= written.min(window_size) {
                return Err(Error::Malformed);
            }

            if (bits & 63) < LITLEN_TABLEBITS as u32 {
                // SAFETY: At most 2 refills occurred so far (`in_ptr <= in_fast_limit + 14`, >= 18 bytes remain).
                unsafe { refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits) };
            }
            // SAFETY: Masked index `< 2048 < LITLEN_TABLE_SIZE`.
            entry = unsafe { *ll_ptr.add((bitbuf as usize) & LITLEN_TABLEMASK) };
            // SAFETY: `in_ptr <= in_fast_limit + 21`, >= 11 bytes remain.
            unsafe { refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits) };

            // SAFETY: `1 <= dist <= written` and `out_ptr + 346 <= dst.len()`, `length <= 258`.
            out_ptr = unsafe { copy_match_wasm128(out_ptr, dist, length) };
        }
    }

    // SAFETY: `in_ptr >= in_base` and both point within `src`.
    *in_pos_io = unsafe { in_ptr.offset_from(in_base) } as usize;
    *bitbuf_io = bitbuf;
    *bits_io = bits & 63;
    // SAFETY: `out_ptr >= out_base` and both point within `dst`.
    *out_pos_io = unsafe { out_ptr.offset_from(out_base) } as usize;
    Ok(hit_eob)
}
