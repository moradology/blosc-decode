//! Opt-in runtime-dispatched AVX2 Adler-32 and AVX2+BMI2 DEFLATE fastloop (`feature = "simd"`).

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
use crate::simd_intrinsics::*;

const MOD_ADLER: u32 = 65521;

/// Horizontal sum of 8 unsigned 32-bit lanes in an AVX2 vector, returned as `u64`.
///
/// The sums of the even-indexed lanes (`v[0] + v[2] + v[4] + v[6]`) and odd-indexed lanes
/// (`v[1] + v[3] + v[5] + v[7]`) must each fit in `u32` (no 32-bit wrap) for an exact result.
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
#[inline]
unsafe fn hsum_epi32_u64(v: __m256i) -> u64 {
    let hi128 = _mm256_extracti128_si256::<1>(v);
    let lo128 = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo128, hi128);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let a = _mm_cvtsi128_si32(sum64) as u32 as u64;
    let b = _mm_extract_epi32::<1>(sum64) as u32 as u64;
    a + b
}

/// Compute RFC 1950 Adler-32 using 4x-unrolled AVX2 `vpsadbw` + paired `vpmaddubsw` + `vpmaddwd`.
///
/// Two `vpmaddubsw` outputs (each <= `255 * 63 = 16065`) are summed in `i16` (`<= 32130 <= i16::MAX`)
/// before a single `vpmaddwd`, halving `vpmaddwd` and `vpaddd` instructions per 64 bytes.
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU.
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
pub(crate) unsafe fn adler32_avx2(data: &[u8]) -> u32 {
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;

    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let weights = _mm256_setr_epi8(
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10,
        9, 8, 7, 6, 5, 4, 3, 2, 1,
    );

    // 172 blocks * 32 bytes = 5504 bytes per reduction chunk (<= NMAX 5552, divisible by 4).
    const MAX_BLOCKS_PER_CHUNK: usize = 172;

    let mut ptr = data.as_ptr();
    let mut rem = data.len();

    while rem >= 32 {
        let blocks = (rem / 32).min(MAX_BLOCKS_PER_CHUNK);
        let chunk_bytes = blocks * 32;

        let mut v_s1 = zero;
        let mut v_s1_acc = zero;
        let mut v_s2_a = zero;
        let mut v_s2_b = zero;

        let quads = blocks / 4;
        let mut i = 0;
        while i < quads {
            let off = i * 128;
            // SAFETY: `off + 128 <= quads * 128 <= blocks * 32 <= rem`.
            let (v0, v1, v2, v3) = unsafe {
                (
                    _mm256_loadu_si256(ptr.add(off).cast::<__m256i>()),
                    _mm256_loadu_si256(ptr.add(off + 32).cast::<__m256i>()),
                    _mm256_loadu_si256(ptr.add(off + 64).cast::<__m256i>()),
                    _mm256_loadu_si256(ptr.add(off + 96).cast::<__m256i>()),
                )
            };
            let sad0 = _mm256_sad_epu8(v0, zero);
            let sad1 = _mm256_sad_epu8(v1, zero);
            let sad2 = _mm256_sad_epu8(v2, zero);
            let sad3 = _mm256_sad_epu8(v3, zero);

            let s1_1 = _mm256_add_epi32(v_s1, sad0);
            let s1_2 = _mm256_add_epi32(s1_1, sad1);
            let s1_3 = _mm256_add_epi32(s1_2, sad2);
            let sum_01 = _mm256_add_epi32(v_s1, s1_1);
            let sum_23 = _mm256_add_epi32(s1_2, s1_3);
            v_s1_acc = _mm256_add_epi32(v_s1_acc, _mm256_add_epi32(sum_01, sum_23));
            v_s1 = _mm256_add_epi32(s1_3, sad3);

            // Pair `vpmaddubsw` results in `i16` before `vpmaddwd` (max `2 * 255 * 63 = 32130 <= 32767`).
            let mad01 = _mm256_add_epi16(
                _mm256_maddubs_epi16(v0, weights),
                _mm256_maddubs_epi16(v1, weights),
            );
            let mad23 = _mm256_add_epi16(
                _mm256_maddubs_epi16(v2, weights),
                _mm256_maddubs_epi16(v3, weights),
            );
            v_s2_a = _mm256_add_epi32(v_s2_a, _mm256_madd_epi16(mad01, ones));
            v_s2_b = _mm256_add_epi32(v_s2_b, _mm256_madd_epi16(mad23, ones));
            i += 1;
        }

        let mut tail_idx = quads * 4;
        while tail_idx < blocks {
            let off = tail_idx * 32;
            // SAFETY: `off + 32 <= blocks * 32 <= rem`.
            let v = unsafe { _mm256_loadu_si256(ptr.add(off).cast::<__m256i>()) };
            v_s1_acc = _mm256_add_epi32(v_s1_acc, v_s1);
            let sad = _mm256_sad_epu8(v, zero);
            v_s1 = _mm256_add_epi32(v_s1, sad);
            let mad = _mm256_maddubs_epi16(v, weights);
            v_s2_a = _mm256_add_epi32(v_s2_a, _mm256_madd_epi16(mad, ones));
            tail_idx += 1;
        }

        let v_s2 = _mm256_add_epi32(v_s2_a, v_s2_b);

        // SAFETY: AVX2 is active in this function.
        let chunk_s1 = unsafe { hsum_epi32_u64(v_s1) };
        // SAFETY: AVX2 is active in this function.
        let chunk_s1_acc = unsafe { hsum_epi32_u64(v_s1_acc) };
        // SAFETY: AVX2 is active in this function.
        let chunk_s2_w = unsafe { hsum_epi32_u64(v_s2) };

        let new_s2 =
            (s2 as u64) + (s1 as u64) * (chunk_bytes as u64) + (chunk_s1_acc << 5) + chunk_s2_w;
        let new_s1 = (s1 as u64) + chunk_s1;
        s1 = (new_s1 % (MOD_ADLER as u64)) as u32;
        s2 = (new_s2 % (MOD_ADLER as u64)) as u32;

        // SAFETY: `chunk_bytes <= rem`.
        ptr = unsafe { ptr.add(chunk_bytes) };
        rem -= chunk_bytes;
    }

    // Scalar tail (< 32 bytes).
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

use super::{
    Error, HUFFDEC_EXCEPTIONAL, HUFFDEC_SUBTABLE_POINTER, LITLEN_TABLE_SIZE, LITLEN_TABLEBITS,
    LITLEN_TABLEMASK, OFFSET_TABLE_SIZE, OFFSET_TABLEBITS, OFFSET_TABLEMASK,
};

/// Runtime/compile-time AVX2 + BMI2 availability check.
#[inline]
pub(super) fn has_avx2_bmi2() -> bool {
    #[cfg(all(target_feature = "avx2", target_feature = "bmi2"))]
    {
        true
    }
    #[cfg(all(
        not(all(target_feature = "avx2", target_feature = "bmi2")),
        feature = "std"
    ))]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(all(
        not(all(target_feature = "avx2", target_feature = "bmi2")),
        not(feature = "std")
    ))]
    {
        false
    }
}

/// Branchless 64-bit fastloop refill using an unaligned little-endian load.
///
/// Uses modulo-64 `bits` (only low 6 bits are meaningful, matching x86 `shlx` shift count),
/// allowing callers to update `bits = bits.wrapping_sub(entry)` without masking `entry & 0xFF`.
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

/// 16-byte-aligned `vpshufb` shuffle masks to tile a `d`-byte pattern (`1 <= d < 16`) across 16 bytes.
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

/// Largest multiple of `d` that is `<= 16` (advance step for tiled 16-byte `vpshufb` stores).
pub(crate) const SMALL_DIST_STEP: [u8; 16] =
    [0, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15];

/// Output margin required by [`decode_huffman_fastloop_avx2_bmi2`] so wild literal + match
/// stores (up to 6 literal bytes + 64-byte unrolled match copy for `length <= 258`) stay in-bounds.
pub(crate) const FASTLOOP_OUT_MARGIN: usize = 258 + 64 + 32;

/// AVX2 64-byte wild match copy for `decode_huffman_fastloop_avx2_bmi2`.
///
/// Extracted with `#[inline(always)]` for zero runtime overhead so Kani can symbolically verify
/// the exact unsafe pointer arithmetic across all `dist` and `length` (`3..=258`).
///
/// # Safety
/// - Caller must ensure AVX2 is supported on the current CPU.
/// - `1 <= dist`, `out_ptr.sub(dist)` must be in-bounds of the output buffer, and
///   `out_ptr` must have at least `FASTLOOP_OUT_MARGIN - 8` writable bytes remaining
///   with `length <= 258` (all bytes in the output buffer initialized).
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
pub(crate) unsafe fn copy_match_avx2(out_ptr: *mut u8, dist: usize, length: usize) -> *mut u8 {
    // SAFETY: Caller guarantees `1 <= dist <= written`, so `match_ptr >= out_base`.
    let match_ptr = unsafe { out_ptr.sub(dist) };
    // SAFETY: Caller guarantees `out_ptr + length + 32 <= dst.len()`.
    let match_end = unsafe { out_ptr.add(length) };

    if dist >= 32 {
        // Unconditional 64-byte AVX2 copy (two 32-byte steps, valid for all `dist >= 32`
        // since the 2nd load reads at most `out_ptr + 32` which was just written).
        // SAFETY: `match_ptr + 32 <= out_ptr` and `out_ptr + 64 <= dst.len()`.
        unsafe {
            let v0 = _mm256_loadu_si256(match_ptr.cast::<__m256i>());
            _mm256_storeu_si256(out_ptr.cast::<__m256i>(), v0);
            let v1 = _mm256_loadu_si256(match_ptr.add(32).cast::<__m256i>());
            _mm256_storeu_si256(out_ptr.add(32).cast::<__m256i>(), v1);
        }
        if length > 64 {
            // SAFETY: `out_ptr + 64` is within `dst`; worst-case writes per iteration are
            // `6 + 64 * ceil(258 / 64) = 326 <= 355` (29 bytes remaining in `FASTLOOP_OUT_MARGIN`).
            unsafe {
                let mut d = out_ptr.add(64);
                let mut s = match_ptr.add(64);
                while d < match_end {
                    let v0 = _mm256_loadu_si256(s.cast::<__m256i>());
                    _mm256_storeu_si256(d.cast::<__m256i>(), v0);
                    let v1 = _mm256_loadu_si256(s.add(32).cast::<__m256i>());
                    _mm256_storeu_si256(d.add(32).cast::<__m256i>(), v1);
                    s = s.add(64);
                    d = d.add(64);
                }
            }
        }
    } else if dist == 1 {
        // Unconditional 64-byte AVX2 broadcast fill + 64-byte unrolled tail for RLE runs.
        // SAFETY: `match_ptr == out_ptr - 1 >= out_base`, `out_ptr + 64 <= dst.len()`.
        unsafe {
            let v = _mm256_set1_epi8(*match_ptr as i8);
            _mm256_storeu_si256(out_ptr.cast::<__m256i>(), v);
            _mm256_storeu_si256(out_ptr.add(32).cast::<__m256i>(), v);
            if length > 64 {
                let mut d = out_ptr.add(64);
                while d < match_end {
                    _mm256_storeu_si256(d.cast::<__m256i>(), v);
                    _mm256_storeu_si256(d.add(32).cast::<__m256i>(), v);
                    d = d.add(64);
                }
            }
        }
    } else if dist >= 16 {
        // Overlapping `16 <= dist < 32`: sequential 16-byte SSE2 copies never alias;
        // unroll 32 bytes per tail step (valid because the 2nd load reads <= `d + 16`).
        // SAFETY: `match_ptr + 16 <= out_ptr`, `out_ptr + 32 <= dst.len()`.
        unsafe {
            let v0 = _mm_loadu_si128(match_ptr.cast::<__m128i>());
            _mm_storeu_si128(out_ptr.cast::<__m128i>(), v0);
            let v1 = _mm_loadu_si128(match_ptr.add(16).cast::<__m128i>());
            _mm_storeu_si128(out_ptr.add(16).cast::<__m128i>(), v1);
            if length > 32 {
                let mut d = out_ptr.add(32);
                let mut s = match_ptr.add(32);
                while d < match_end {
                    let a = _mm_loadu_si128(s.cast::<__m128i>());
                    _mm_storeu_si128(d.cast::<__m128i>(), a);
                    let b = _mm_loadu_si128(s.add(16).cast::<__m128i>());
                    _mm_storeu_si128(d.add(16).cast::<__m128i>(), b);
                    s = s.add(32);
                    d = d.add(32);
                }
            }
        }
    } else {
        // Overlapping `2 <= dist < 16`: single-instruction `vpshufb` pattern expansion.
        // Promote `step == 16` (`dist` in `{2, 4, 8}`) to 32B/64B AVX2 broadcast stores.
        // SAFETY: `match_ptr >= out_base` and `match_ptr + 16 <= out_ptr + 16 < dst.len()`
        // (all bytes in `dst` are initialized, and `vpshufb` only selects `0..dist`).
        unsafe {
            let raw = _mm_loadu_si128(match_ptr.cast::<__m128i>());
            let mask = _mm_load_si128(SMALL_DIST_SHUF.0[dist].as_ptr().cast::<__m128i>());
            let pat16 = _mm_shuffle_epi8(raw, mask);
            let step = SMALL_DIST_STEP[dist] as usize;
            if step == 16 {
                let pat32 = _mm256_broadcastsi128_si256(pat16);
                _mm256_storeu_si256(out_ptr.cast::<__m256i>(), pat32);
                _mm256_storeu_si256(out_ptr.add(32).cast::<__m256i>(), pat32);
                if length > 64 {
                    let mut d = out_ptr.add(64);
                    while d < match_end {
                        _mm256_storeu_si256(d.cast::<__m256i>(), pat32);
                        _mm256_storeu_si256(d.add(32).cast::<__m256i>(), pat32);
                        d = d.add(64);
                    }
                }
            } else {
                _mm_storeu_si128(out_ptr.cast::<__m128i>(), pat16);
                if length > step {
                    _mm_storeu_si128(out_ptr.add(step).cast::<__m128i>(), pat16);
                    if length > step * 2 {
                        let mut d = out_ptr.add(step * 2);
                        while d < match_end {
                            _mm_storeu_si128(d.cast::<__m128i>(), pat16);
                            d = d.add(step);
                        }
                    }
                }
            }
        }
    }

    match_end
}

/// AVX2+BMI2 DEFLATE Huffman fastloop with optional 2-symbol double-literal packing,
/// BMI2 `bzhi`+`shrx` bit extraction, early `offset_table` preload, and 64-byte AVX2 match copies.
///
/// Monomorphized on `HAS_DOUBLE` so high-entropy / fixed blocks without double-literal entries
/// emit constant-offset 1-byte literal stores with zero variable-increment overhead.
///
/// Returns `Ok(true)` if EOB was reached in the fastloop, `Ok(false)` if the caller should
/// finish the remaining bytes in the exact tail loop.
///
/// # Safety
/// - Caller must ensure AVX2 and BMI2 are supported on the current CPU.
/// - `*in_pos_io <= src.len()` and `*out_pos_io <= dst.len()`.
/// - `litlen_table` and `offset_table` must have been produced by `build_litlen_table` and
///   `build_offset_table` (so all subtable indices are strictly in-bounds).
#[cfg_attr(not(kani), target_feature(enable = "avx2", enable = "bmi2"))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn decode_huffman_fastloop_avx2_bmi2<const HAS_DOUBLE: bool>(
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
    let in_fast_limit = unsafe { in_base.add(src.len() - FASTLOOP_IN_MARGIN) };

    let out_base = dst.as_mut_ptr();
    // SAFETY: `*out_pos_io <= dst.len()` and `dst.len() > FASTLOOP_OUT_MARGIN`.
    let mut out_ptr = unsafe { out_base.add(*out_pos_io) };
    // SAFETY: `dst.len() > FASTLOOP_OUT_MARGIN`.
    let out_fast_limit = unsafe { out_base.add(dst.len() - FASTLOOP_OUT_MARGIN) };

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
            // Fast literal path: up to 4 root-table entries (up to 8 bytes with double-literals).
            // Starts with `(bits & 63) >= 56`; after 4 entries (`<= 44` bits), `(bits & 63) >= 12 >= 11`.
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
                            // `(bits & 63) >= 12 >= 11`: overlap L1d table load with refill!
                            // SAFETY: Masked index `< 2048 < LITLEN_TABLE_SIZE`.
                            entry = unsafe { *ll_ptr.add((bitbuf as usize) & LITLEN_TABLEMASK) };
                            // SAFETY: `in_ptr < in_fast_limit` guarantees >= 32 readable bytes.
                            unsafe { refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits) };
                            continue;
                        }
                    }
                    // Decoded 2 or 3 literal entries (`<= 33` bits): refill to `>= 56` before match.
                    // SAFETY: `in_ptr < in_fast_limit` guarantees >= 32 readable bytes.
                    unsafe { refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits) };
                }
            }

            // Handle exceptional entries (subtable pointer, EOB, or invalid symbol).
            if (entry & HUFFDEC_EXCEPTIONAL) != 0 {
                if (entry & HUFFDEC_SUBTABLE_POINTER) != 0 {
                    if (bits & 63) < 48 {
                        // SAFETY: `in_ptr <= in_fast_limit + 7`, >= 25 bytes remain.
                        unsafe { refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits) };
                    }
                    bitbuf >>= LITLEN_TABLEBITS;
                    bits = bits.wrapping_sub(LITLEN_TABLEBITS as u32);
                    let sub_start = ((entry >> 16) & 0x1FFF) as usize;
                    let sub_idx = _bzhi_u64(bitbuf, (entry >> 8) & 0xF) as usize;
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

            // Advance `bitbuf` past length+extra first so `offset_table` L1d load runs in parallel
            // with BMI2 `bzhi`+`shrx` length decoding!
            let saved_len = bitbuf;
            bitbuf = bitbuf.wrapping_shr(entry);
            bits = bits.wrapping_sub(entry);

            // SAFETY: Masked index `< 512 < OFFSET_TABLE_SIZE`.
            let mut oentry = unsafe { *off_ptr.add((bitbuf as usize) & OFFSET_TABLEMASK) };

            let length = (((entry >> 16) & 0x1FF) as usize)
                + (_bzhi_u64(saved_len, entry).wrapping_shr(entry >> 25) as usize);

            if (oentry as i32) < 0 {
                bitbuf >>= OFFSET_TABLEBITS;
                bits = bits.wrapping_sub(OFFSET_TABLEBITS as u32);
                let sub_start = ((oentry >> 16) & 0x7FFF) as usize;
                let sub_idx = _bzhi_u64(bitbuf, (oentry >> 8) & 0xF) as usize;
                // SAFETY: `build_offset_table` ensures `sub_start + sub_idx < OFFSET_TABLE_SIZE`.
                oentry = unsafe { *off_ptr.add(sub_start + sub_idx) };
            }

            let saved_dist = bitbuf;
            bitbuf = bitbuf.wrapping_shr(oentry);
            bits = bits.wrapping_sub(oentry);
            let dist = ((oentry >> 16) as usize)
                + (_bzhi_u64(saved_dist, oentry).wrapping_shr((oentry >> 8) & 0xF) as usize);

            // SAFETY: `out_ptr >= out_base`.
            let written = unsafe { out_ptr.offset_from(out_base) } as usize;
            if dist.wrapping_sub(1) >= written.min(window_size) {
                return Err(Error::Malformed);
            }

            // Preload next `entry` BEFORE refilling (when `bits >= 11`, ~99% of matches)
            // so `entry` load overlaps with `refill_ptr` AND AVX2 match copy!
            // SAFETY: At most two prior refills advanced by <= 14 bytes, leaving
            // >= 18 readable bytes. Both lookup indices are masked to 11 bits.
            unsafe {
                if (bits & 63) < LITLEN_TABLEBITS as u32 {
                    refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits);
                    entry = *ll_ptr.add((bitbuf as usize) & LITLEN_TABLEMASK);
                } else {
                    entry = *ll_ptr.add((bitbuf as usize) & LITLEN_TABLEMASK);
                    refill_ptr(&mut in_ptr, &mut bitbuf, &mut bits);
                }
            }

            // SAFETY: `1 <= dist <= written` and `out_ptr + 346 <= dst.len()`, `length <= 258`.
            out_ptr = unsafe { copy_match_avx2(out_ptr, dist, length) };
        }
    }

    // SAFETY: `in_ptr >= in_base` and both point within `src`.
    *in_pos_io = unsafe { in_ptr.offset_from(in_base) } as usize;
    *bitbuf_io = bitbuf;
    // Restore canonical `bits <= 63` before returning to caller / tail loop.
    *bits_io = bits & 63;
    // SAFETY: `out_ptr >= out_base` and both point within `dst`.
    *out_pos_io = unsafe { out_ptr.offset_from(out_base) } as usize;
    Ok(hit_eob)
}
