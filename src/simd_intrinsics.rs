//! Internal x86_64 SIMD intrinsic bridge.
//!
//! In normal builds (`not(kani)`), this module re-exports `core::arch::x86_64::*` with zero
//! wrapper overhead and identical codegen.
//!
//! Under Kani (`cfg(kani)`), it provides exact-width memory-access and alignment shims for the
//! SIMD intrinsics used by `shuffle::simd`, `zlib::simd`, and `zstd::simd` so Kani/CBMC
//! symbolically executes the real `unsafe` functions and verifies every 16-byte/32-byte load,
//! store, alignment requirement, and BMI2 bit extraction.

#[cfg(not(kani))]
pub(crate) use core::arch::x86_64::*;

#[cfg(kani)]
#[allow(
    non_camel_case_types,
    dead_code,
    clippy::too_many_arguments,
    clippy::missing_safety_doc
)]
mod kani_shims {
    /// 32-byte-aligned 256-bit SIMD register stand-in for Kani MIR verification.
    #[derive(Copy, Clone)]
    #[repr(align(32))]
    pub(crate) struct __m256i(pub(crate) [u8; 32]);

    /// 16-byte-aligned 128-bit SIMD register stand-in for Kani MIR verification.
    #[derive(Copy, Clone)]
    #[repr(align(16))]
    pub(crate) struct __m128i(pub(crate) [u8; 16]);

    // ------------------------------------------------------------------------
    // Memory-access & alignment shims (exact width + alignment checked by CBMC)
    // ------------------------------------------------------------------------

    /// Unaligned 32-byte load (`vmovdqu`): CBMC checks all 32 bytes are readable in-bounds.
    #[inline(always)]
    pub(crate) unsafe fn _mm256_loadu_si256(mem_addr: *const __m256i) -> __m256i {
        // SAFETY: Caller guarantees `mem_addr` is valid for 32 readable bytes.
        __m256i(unsafe { core::ptr::read_unaligned(mem_addr.cast::<[u8; 32]>()) })
    }

    /// Unaligned 32-byte store (`vmovdqu`): CBMC checks all 32 bytes are writable in-bounds.
    #[inline(always)]
    pub(crate) unsafe fn _mm256_storeu_si256(mem_addr: *mut __m256i, a: __m256i) {
        // SAFETY: Caller guarantees `mem_addr` is valid for 32 writable bytes.
        unsafe { core::ptr::write_unaligned(mem_addr.cast::<[u8; 32]>(), a.0) };
    }

    /// Unaligned 16-byte load (`vmovdqu`): CBMC checks all 16 bytes are readable in-bounds.
    #[inline(always)]
    pub(crate) unsafe fn _mm_loadu_si128(mem_addr: *const __m128i) -> __m128i {
        // SAFETY: Caller guarantees `mem_addr` is valid for 16 readable bytes.
        __m128i(unsafe { core::ptr::read_unaligned(mem_addr.cast::<[u8; 16]>()) })
    }

    /// Unaligned 16-byte store (`vmovdqu`): CBMC checks all 16 bytes are writable in-bounds.
    #[inline(always)]
    pub(crate) unsafe fn _mm_storeu_si128(mem_addr: *mut __m128i, a: __m128i) {
        // SAFETY: Caller guarantees `mem_addr` is valid for 16 writable bytes.
        unsafe { core::ptr::write_unaligned(mem_addr.cast::<[u8; 16]>(), a.0) };
    }

    /// Aligned 16-byte load (`vmovdqa`): CBMC checks BOTH 16-byte bounds AND 16-byte alignment.
    #[inline(always)]
    pub(crate) unsafe fn _mm_load_si128(mem_addr: *const __m128i) -> __m128i {
        // SAFETY: Caller guarantees `mem_addr` is 16-byte aligned and valid for 16 readable bytes.
        unsafe { core::ptr::read(mem_addr) }
    }

    // ------------------------------------------------------------------------
    // Exact BMI2 & loop-free pattern-broadcast / shuffle intrinsics
    // ------------------------------------------------------------------------

    /// Exact BMI2 `bzhi` semantics: zero bits at and above `index & 0xFF`.
    #[inline(always)]
    pub(crate) fn _bzhi_u64(a: u64, index: u32) -> u64 {
        let n = index & 0xFF;
        if n >= 64 { a } else { a & ((1u64 << n) - 1) }
    }

    #[inline(always)]
    fn shuf_lane(a: &[u8; 16], ctl: u8) -> u8 {
        if (ctl & 0x80) != 0 {
            0
        } else {
            a[(ctl & 0x0F) as usize]
        }
    }

    /// Exact SSSE3 `pshufb` byte shuffle within a 128-bit lane (loop-free for CBMC).
    #[inline(always)]
    pub(crate) fn _mm_shuffle_epi8(a: __m128i, b: __m128i) -> __m128i {
        __m128i([
            shuf_lane(&a.0, b.0[0]),
            shuf_lane(&a.0, b.0[1]),
            shuf_lane(&a.0, b.0[2]),
            shuf_lane(&a.0, b.0[3]),
            shuf_lane(&a.0, b.0[4]),
            shuf_lane(&a.0, b.0[5]),
            shuf_lane(&a.0, b.0[6]),
            shuf_lane(&a.0, b.0[7]),
            shuf_lane(&a.0, b.0[8]),
            shuf_lane(&a.0, b.0[9]),
            shuf_lane(&a.0, b.0[10]),
            shuf_lane(&a.0, b.0[11]),
            shuf_lane(&a.0, b.0[12]),
            shuf_lane(&a.0, b.0[13]),
            shuf_lane(&a.0, b.0[14]),
            shuf_lane(&a.0, b.0[15]),
        ])
    }

    /// Exact AVX2 `vbroadcasti128`: duplicate 128-bit lane into low and high halves (loop-free).
    #[inline(always)]
    pub(crate) fn _mm256_broadcastsi128_si256(a: __m128i) -> __m256i {
        let x = a.0;
        __m256i([
            x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10], x[11], x[12], x[13],
            x[14], x[15], x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10], x[11],
            x[12], x[13], x[14], x[15],
        ])
    }

    /// Broadcast a byte across all 32 lanes.
    #[inline(always)]
    pub(crate) fn _mm256_set1_epi8(a: i8) -> __m256i {
        __m256i([a as u8; 32])
    }

    /// Zero-initialized 256-bit vector.
    #[inline(always)]
    pub(crate) fn _mm256_setzero_si256() -> __m256i {
        __m256i([0u8; 32])
    }

    /// Broadcast an `i16` across all 16 lanes (loop-free).
    #[inline(always)]
    pub(crate) fn _mm256_set1_epi16(a: i16) -> __m256i {
        let [lo, hi] = a.to_le_bytes();
        __m256i([
            lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi,
            lo, hi, lo, hi, lo, hi, lo, hi, lo, hi,
        ])
    }

    /// Broadcast an `i64` across all 4 lanes (loop-free).
    #[inline(always)]
    pub(crate) fn _mm256_set1_epi64x(a: i64) -> __m256i {
        let b = a.to_le_bytes();
        __m256i([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[0], b[1], b[2], b[3], b[4], b[5],
            b[6], b[7], b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[0], b[1], b[2], b[3],
            b[4], b[5], b[6], b[7],
        ])
    }

    /// Construct a 256-bit vector from 32 byte lanes.
    #[inline(always)]
    pub(crate) fn _mm256_setr_epi8(
        e0: i8,
        e1: i8,
        e2: i8,
        e3: i8,
        e4: i8,
        e5: i8,
        e6: i8,
        e7: i8,
        e8: i8,
        e9: i8,
        e10: i8,
        e11: i8,
        e12: i8,
        e13: i8,
        e14: i8,
        e15: i8,
        e16: i8,
        e17: i8,
        e18: i8,
        e19: i8,
        e20: i8,
        e21: i8,
        e22: i8,
        e23: i8,
        e24: i8,
        e25: i8,
        e26: i8,
        e27: i8,
        e28: i8,
        e29: i8,
        e30: i8,
        e31: i8,
    ) -> __m256i {
        __m256i([
            e0 as u8, e1 as u8, e2 as u8, e3 as u8, e4 as u8, e5 as u8, e6 as u8, e7 as u8,
            e8 as u8, e9 as u8, e10 as u8, e11 as u8, e12 as u8, e13 as u8, e14 as u8, e15 as u8,
            e16 as u8, e17 as u8, e18 as u8, e19 as u8, e20 as u8, e21 as u8, e22 as u8, e23 as u8,
            e24 as u8, e25 as u8, e26 as u8, e27 as u8, e28 as u8, e29 as u8, e30 as u8, e31 as u8,
        ])
    }

    // ------------------------------------------------------------------------
    // Pure lane-reordering & ALU stubs (used only in shuffle/simd & adler32_avx2,
    // where lane values never participate in pointer arithmetic or control flow).
    // ------------------------------------------------------------------------

    #[inline(always)]
    pub(crate) fn _mm256_unpacklo_epi8(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_unpackhi_epi8(_a: __m256i, b: __m256i) -> __m256i {
        b
    }
    #[inline(always)]
    pub(crate) fn _mm256_unpacklo_epi16(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_unpackhi_epi16(_a: __m256i, b: __m256i) -> __m256i {
        b
    }
    #[inline(always)]
    pub(crate) fn _mm256_unpacklo_epi32(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_unpackhi_epi32(_a: __m256i, b: __m256i) -> __m256i {
        b
    }
    #[inline(always)]
    pub(crate) fn _mm256_unpacklo_epi64(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_unpackhi_epi64(_a: __m256i, b: __m256i) -> __m256i {
        b
    }
    #[inline(always)]
    pub(crate) fn _mm256_permute2x128_si256<const IMM8: i32>(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_and_si256(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_xor_si256(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_slli_epi64<const IMM8: i32>(a: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_srli_epi64<const IMM8: i32>(a: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_sad_epu8(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_add_epi16(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_add_epi32(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_maddubs_epi16(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_madd_epi16(a: __m256i, _b: __m256i) -> __m256i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm256_extracti128_si256<const IMM8: i32>(a: __m256i) -> __m128i {
        let x = a.0;
        if (IMM8 & 1) == 0 {
            __m128i([
                x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10], x[11], x[12],
                x[13], x[14], x[15],
            ])
        } else {
            __m128i([
                x[16], x[17], x[18], x[19], x[20], x[21], x[22], x[23], x[24], x[25], x[26], x[27],
                x[28], x[29], x[30], x[31],
            ])
        }
    }
    #[inline(always)]
    pub(crate) fn _mm256_castsi256_si128(a: __m256i) -> __m128i {
        let x = a.0;
        __m128i([
            x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10], x[11], x[12], x[13],
            x[14], x[15],
        ])
    }
    #[inline(always)]
    pub(crate) fn _mm_add_epi32(a: __m128i, _b: __m128i) -> __m128i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm_unpackhi_epi64(a: __m128i, _b: __m128i) -> __m128i {
        a
    }
    #[inline(always)]
    pub(crate) fn _mm_cvtsi128_si32(a: __m128i) -> i32 {
        i32::from_le_bytes([a.0[0], a.0[1], a.0[2], a.0[3]])
    }
    #[inline(always)]
    pub(crate) fn _mm_extract_epi32<const IMM8: i32>(a: __m128i) -> i32 {
        let lane = ((IMM8 & 3) as usize) * 4;
        i32::from_le_bytes([a.0[lane], a.0[lane + 1], a.0[lane + 2], a.0[lane + 3]])
    }
}

#[cfg(kani)]
pub(crate) use kani_shims::*;
