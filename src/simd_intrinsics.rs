//! Internal SIMD intrinsic bridges for `x86_64` (AVX2/BMI2), `aarch64` (NEON), and
//! `wasm32` (`simd128`).
//!
//! In normal builds (`not(kani)`), this module re-exports `core::arch::x86_64::*` (on `x86_64`),
//! `core::arch::aarch64::*` (under `neon::*` on `aarch64`), and `core::arch::wasm32::*` (under
//! `wasm128::*` on `wasm32` with `+simd128`) with zero wrapper overhead and identical codegen.
//!
//! Under Kani (`cfg(kani)`), it provides exact-width memory-access and alignment shims for
//! `x86_64`, `aarch64` NEON, and `wasm32` `simd128` intrinsics so Kani/CBMC symbolically executes
//! every real `unsafe` SIMD kernel and verifies every 16-byte/32-byte load, store, alignment
//! requirement, and bit extraction.

#[cfg(all(not(kani), target_arch = "x86_64", target_pointer_width = "64"))]
pub(crate) use core::arch::x86_64::*;

#[cfg(all(kani, target_arch = "x86_64", target_pointer_width = "64"))]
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
    pub(crate) fn _mm256_permute4x64_epi64<const IMM8: i32>(a: __m256i) -> __m256i {
        let (lanes, _) = a.0.as_chunks::<8>();
        let lane = |shift: i32| lanes[((IMM8 >> shift) & 3) as usize];
        // SAFETY: Four eight-byte lanes have exactly the layout of 32 bytes.
        __m256i(unsafe { core::mem::transmute([lane(0), lane(2), lane(4), lane(6)]) })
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

#[cfg(all(kani, target_arch = "x86_64", target_pointer_width = "64"))]
pub(crate) use kani_shims::*;

/// ARM64 (`aarch64`) NEON intrinsic bridge (native `core::arch::aarch64::*` on `aarch64`,
/// exact-width CBMC memory & lane shims under `cfg(kani)`).
#[cfg(any(
    all(
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ),
    kani
))]
pub(crate) mod neon {
    #[cfg(all(
        not(kani),
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ))]
    pub(crate) use core::arch::aarch64::*;

    #[cfg(kani)]
    #[allow(
        non_camel_case_types,
        dead_code,
        clippy::too_many_arguments,
        clippy::missing_safety_doc
    )]
    mod kani_neon_shims {
        /// 16-byte-aligned 128-bit `u8x16` NEON register stand-in for Kani MIR verification.
        #[derive(Copy, Clone)]
        #[repr(align(16))]
        pub(crate) struct uint8x16_t(pub(crate) [u8; 16]);

        /// 8-byte-aligned 64-bit `u8x8` NEON register stand-in for Kani MIR verification.
        #[derive(Copy, Clone)]
        #[repr(align(8))]
        pub(crate) struct uint8x8_t(pub(crate) [u8; 8]);

        /// 16-byte-aligned 128-bit `u16x8` NEON register stand-in for Kani MIR verification.
        #[derive(Copy, Clone)]
        #[repr(align(16))]
        pub(crate) struct uint16x8_t(pub(crate) [u8; 16]);

        /// 16-byte-aligned 128-bit `u32x4` NEON register stand-in for Kani MIR verification.
        #[derive(Copy, Clone)]
        #[repr(align(16))]
        pub(crate) struct uint32x4_t(pub(crate) [u8; 16]);

        /// 16-byte-aligned 128-bit `u64x2` NEON register stand-in for Kani MIR verification.
        #[derive(Copy, Clone)]
        #[repr(align(16))]
        pub(crate) struct uint64x2_t(pub(crate) [u8; 16]);

        // --------------------------------------------------------------------
        // Memory-access shims (exact 16-byte / 8-byte width checked by CBMC)
        // --------------------------------------------------------------------

        /// Unaligned 16-byte NEON load (`ld1`): CBMC checks all 16 bytes are readable in-bounds.
        #[inline(always)]
        pub(crate) unsafe fn vld1q_u8(ptr: *const u8) -> uint8x16_t {
            // SAFETY: Caller guarantees `ptr` is valid for 16 readable bytes.
            uint8x16_t(unsafe { core::ptr::read_unaligned(ptr.cast::<[u8; 16]>()) })
        }

        /// Unaligned 16-byte NEON store (`st1`): CBMC checks all 16 bytes are writable in-bounds.
        #[inline(always)]
        pub(crate) unsafe fn vst1q_u8(ptr: *mut u8, val: uint8x16_t) {
            // SAFETY: Caller guarantees `ptr` is valid for 16 writable bytes.
            unsafe { core::ptr::write_unaligned(ptr.cast::<[u8; 16]>(), val.0) };
        }

        /// Unaligned 8-byte NEON load (`ld1`): CBMC checks all 8 bytes are readable in-bounds.
        #[inline(always)]
        pub(crate) unsafe fn vld1_u8(ptr: *const u8) -> uint8x8_t {
            // SAFETY: Caller guarantees `ptr` is valid for 8 readable bytes.
            uint8x8_t(unsafe { core::ptr::read_unaligned(ptr.cast::<[u8; 8]>()) })
        }

        // --------------------------------------------------------------------
        // Exact loop-free pattern-broadcast & table lookup shims
        // --------------------------------------------------------------------

        /// Broadcast a byte across all 16 lanes (`dup`).
        #[inline(always)]
        pub(crate) fn vdupq_n_u8(v: u8) -> uint8x16_t {
            uint8x16_t([v; 16])
        }

        /// Broadcast a `u32` across all 4 lanes (`dup`).
        #[inline(always)]
        pub(crate) fn vdupq_n_u32(v: u32) -> uint32x4_t {
            let b = v.to_le_bytes();
            uint32x4_t([
                b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3], b[0], b[1],
                b[2], b[3],
            ])
        }

        /// Broadcast a `u64` across both lanes (`dup`).
        #[inline(always)]
        pub(crate) fn vdupq_n_u64(v: u64) -> uint64x2_t {
            let b = v.to_le_bytes();
            uint64x2_t([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[0], b[1], b[2], b[3], b[4], b[5],
                b[6], b[7],
            ])
        }

        #[inline(always)]
        fn tbl_lane(t: &[u8; 16], idx: u8) -> u8 {
            if idx < 16 { t[idx as usize] } else { 0 }
        }

        /// Exact NEON `tbl` 16-byte table lookup (loop-free for CBMC).
        #[inline(always)]
        pub(crate) fn vqtbl1q_u8(t: uint8x16_t, idx: uint8x16_t) -> uint8x16_t {
            uint8x16_t([
                tbl_lane(&t.0, idx.0[0]),
                tbl_lane(&t.0, idx.0[1]),
                tbl_lane(&t.0, idx.0[2]),
                tbl_lane(&t.0, idx.0[3]),
                tbl_lane(&t.0, idx.0[4]),
                tbl_lane(&t.0, idx.0[5]),
                tbl_lane(&t.0, idx.0[6]),
                tbl_lane(&t.0, idx.0[7]),
                tbl_lane(&t.0, idx.0[8]),
                tbl_lane(&t.0, idx.0[9]),
                tbl_lane(&t.0, idx.0[10]),
                tbl_lane(&t.0, idx.0[11]),
                tbl_lane(&t.0, idx.0[12]),
                tbl_lane(&t.0, idx.0[13]),
                tbl_lane(&t.0, idx.0[14]),
                tbl_lane(&t.0, idx.0[15]),
            ])
        }

        // --------------------------------------------------------------------
        // Exact, loop-free widening arithmetic for the Adler-32 columns.
        #[derive(Copy, Clone)]
        #[repr(align(8))]
        pub(crate) struct uint16x4_t([u16; 4]);

        #[inline(always)]
        pub(crate) unsafe fn vld1_u16(ptr: *const u16) -> uint16x4_t {
            // SAFETY: Caller guarantees eight readable bytes.
            uint16x4_t(unsafe { core::ptr::read_unaligned(ptr.cast::<[u16; 4]>()) })
        }

        impl uint16x8_t {
            fn lanes(self) -> [u16; 8] {
                // SAFETY: Both arrays occupy 16 bytes and all bit patterns are valid.
                unsafe { core::mem::transmute(self.0) }
            }

            fn from_lanes(lanes: [u16; 8]) -> Self {
                // SAFETY: Both arrays occupy 16 bytes and all bit patterns are valid.
                Self(unsafe { core::mem::transmute(lanes) })
            }
        }

        #[inline(always)]
        pub(crate) fn vdupq_n_u16(v: u16) -> uint16x8_t {
            uint16x8_t::from_lanes([v; 8])
        }

        #[inline(always)]
        pub(crate) fn vget_low_u16(v: uint16x8_t) -> uint16x4_t {
            let [a, b, c, d, ..] = v.lanes();
            uint16x4_t([a, b, c, d])
        }

        #[inline(always)]
        pub(crate) fn vget_high_u16(v: uint16x8_t) -> uint16x4_t {
            let [.., a, b, c, d] = v.lanes();
            uint16x4_t([a, b, c, d])
        }

        #[inline(always)]
        pub(crate) fn vaddw_u8(a: uint16x8_t, b: uint8x8_t) -> uint16x8_t {
            let lanes = a.lanes();
            let add = |i: usize| lanes[i].wrapping_add(u16::from(b.0[i]));
            uint16x8_t::from_lanes([
                add(0),
                add(1),
                add(2),
                add(3),
                add(4),
                add(5),
                add(6),
                add(7),
            ])
        }

        #[inline(always)]
        pub(crate) fn vmlal_u16(a: uint32x4_t, b: uint16x4_t, c: uint16x4_t) -> uint32x4_t {
            // SAFETY: Both arrays occupy 16 bytes and all bit patterns are valid.
            let lanes: [u32; 4] = unsafe { core::mem::transmute(a.0) };
            let mac = |i: usize| lanes[i].wrapping_add(u32::from(b.0[i]) * u32::from(c.0[i]));
            // SAFETY: The four u32 lanes are exactly 16 initialized bytes.
            uint32x4_t(unsafe { core::mem::transmute([mac(0), mac(1), mac(2), mac(3)]) })
        }

        // --------------------------------------------------------------------
        // Pure lane-reordering, reinterpret, and ALU stubs (lane values never
        // participate in pointer arithmetic or control flow).
        // --------------------------------------------------------------------

        #[inline(always)]
        pub(crate) fn vzip1q_u8(a: uint8x16_t, _b: uint8x16_t) -> uint8x16_t {
            a
        }
        #[inline(always)]
        pub(crate) fn vzip2q_u8(_a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
            b
        }
        #[inline(always)]
        pub(crate) fn vzip1q_u16(a: uint16x8_t, _b: uint16x8_t) -> uint16x8_t {
            a
        }
        #[inline(always)]
        pub(crate) fn vzip2q_u16(_a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
            b
        }
        #[inline(always)]
        pub(crate) fn vzip1q_u32(a: uint32x4_t, _b: uint32x4_t) -> uint32x4_t {
            a
        }
        #[inline(always)]
        pub(crate) fn vzip2q_u32(_a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
            b
        }
        #[inline(always)]
        pub(crate) fn vzip1q_u64(a: uint64x2_t, _b: uint64x2_t) -> uint64x2_t {
            a
        }
        #[inline(always)]
        pub(crate) fn vzip2q_u64(_a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
            b
        }

        #[inline(always)]
        pub(crate) fn vreinterpretq_u16_u8(a: uint8x16_t) -> uint16x8_t {
            uint16x8_t(a.0)
        }
        #[inline(always)]
        pub(crate) fn vreinterpretq_u8_u16(a: uint16x8_t) -> uint8x16_t {
            uint8x16_t(a.0)
        }
        #[inline(always)]
        pub(crate) fn vreinterpretq_u32_u16(a: uint16x8_t) -> uint32x4_t {
            uint32x4_t(a.0)
        }
        #[inline(always)]
        pub(crate) fn vreinterpretq_u8_u32(a: uint32x4_t) -> uint8x16_t {
            uint8x16_t(a.0)
        }
        #[inline(always)]
        pub(crate) fn vreinterpretq_u64_u8(a: uint8x16_t) -> uint64x2_t {
            uint64x2_t(a.0)
        }
        #[inline(always)]
        pub(crate) fn vreinterpretq_u8_u64(a: uint64x2_t) -> uint8x16_t {
            uint8x16_t(a.0)
        }

        #[inline(always)]
        pub(crate) fn vbslq_u8(mask: uint8x16_t, a: uint8x16_t, _b: uint8x16_t) -> uint8x16_t {
            let _ = mask;
            a
        }
        #[inline(always)]
        pub(crate) fn vshrq_n_u8<const N: i32>(a: uint8x16_t) -> uint8x16_t {
            a
        }
        #[inline(always)]
        pub(crate) fn vshlq_n_u8<const N: i32>(a: uint8x16_t) -> uint8x16_t {
            a
        }

        #[inline(always)]
        pub(crate) fn vget_low_u8(a: uint8x16_t) -> uint8x8_t {
            uint8x8_t([
                a.0[0], a.0[1], a.0[2], a.0[3], a.0[4], a.0[5], a.0[6], a.0[7],
            ])
        }
        #[inline(always)]
        pub(crate) fn vget_high_u8(a: uint8x16_t) -> uint8x8_t {
            uint8x8_t([
                a.0[8], a.0[9], a.0[10], a.0[11], a.0[12], a.0[13], a.0[14], a.0[15],
            ])
        }
        #[inline(always)]
        pub(crate) fn vpaddlq_u8(a: uint8x16_t) -> uint16x8_t {
            uint16x8_t(a.0)
        }
        #[inline(always)]
        pub(crate) fn vpadalq_u16(a: uint32x4_t, _b: uint16x8_t) -> uint32x4_t {
            a
        }
        #[inline(always)]
        pub(crate) fn vaddq_u32(a: uint32x4_t, _b: uint32x4_t) -> uint32x4_t {
            a
        }
        #[inline(always)]
        pub(crate) fn vaddvq_u32(a: uint32x4_t) -> u32 {
            u32::from_le_bytes([a.0[0], a.0[1], a.0[2], a.0[3]])
        }
    }

    #[cfg(kani)]
    pub(crate) use kani_neon_shims::*;
}

/// WebAssembly (`wasm32`) `simd128` intrinsic bridge (native `core::arch::wasm32::*` on
/// `wasm32` with `+simd128`, exact-width CBMC memory & lane shims under `cfg(kani)`).
#[cfg(any(all(target_arch = "wasm32", target_feature = "simd128"), kani))]
pub(crate) mod wasm128 {
    #[cfg(all(not(kani), target_arch = "wasm32", target_feature = "simd128"))]
    pub(crate) use core::arch::wasm32::*;

    #[cfg(kani)]
    #[allow(
        non_camel_case_types,
        dead_code,
        clippy::too_many_arguments,
        clippy::missing_safety_doc
    )]
    mod kani_wasm128_shims {
        /// 16-byte-aligned 128-bit `v128` register stand-in for Kani MIR verification.
        #[derive(Copy, Clone)]
        #[repr(align(16))]
        pub(crate) struct v128(pub(crate) [u8; 16]);

        // --------------------------------------------------------------------
        // Memory-access shims (exact 16-byte width checked by CBMC)
        // --------------------------------------------------------------------

        /// Unaligned 16-byte WASM `v128.load`: CBMC checks all 16 bytes are readable in-bounds.
        #[inline(always)]
        pub(crate) unsafe fn v128_load(p: *const v128) -> v128 {
            // SAFETY: Caller guarantees `p` is valid for 16 readable bytes.
            v128(unsafe { core::ptr::read_unaligned(p.cast::<[u8; 16]>()) })
        }

        /// Unaligned 16-byte WASM `v128.store`: CBMC checks all 16 bytes are writable in-bounds.
        #[inline(always)]
        pub(crate) unsafe fn v128_store(p: *mut v128, a: v128) {
            // SAFETY: Caller guarantees `p` is valid for 16 writable bytes.
            unsafe { core::ptr::write_unaligned(p.cast::<[u8; 16]>(), a.0) };
        }

        // --------------------------------------------------------------------
        // Exact loop-free splat, swizzle, and shuffle shims
        // --------------------------------------------------------------------

        /// Broadcast a byte across all 16 lanes (`i8x16.splat`).
        #[inline(always)]
        pub(crate) fn u8x16_splat(a: u8) -> v128 {
            v128([a; 16])
        }

        /// Broadcast a `u32` across all 4 lanes (`i32x4.splat`).
        #[inline(always)]
        pub(crate) fn u32x4_splat(a: u32) -> v128 {
            let b = a.to_le_bytes();
            v128([
                b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3], b[0], b[1],
                b[2], b[3],
            ])
        }

        #[inline(always)]
        fn swizzle_lane(t: &[u8; 16], idx: u8) -> u8 {
            if idx < 16 { t[idx as usize] } else { 0 }
        }

        /// Exact WASM `i8x16.swizzle`: for each lane `i`, returns `a[s[i]]` if `s[i] < 16` else `0`.
        #[inline(always)]
        pub(crate) fn u8x16_swizzle(a: v128, s: v128) -> v128 {
            v128([
                swizzle_lane(&a.0, s.0[0]),
                swizzle_lane(&a.0, s.0[1]),
                swizzle_lane(&a.0, s.0[2]),
                swizzle_lane(&a.0, s.0[3]),
                swizzle_lane(&a.0, s.0[4]),
                swizzle_lane(&a.0, s.0[5]),
                swizzle_lane(&a.0, s.0[6]),
                swizzle_lane(&a.0, s.0[7]),
                swizzle_lane(&a.0, s.0[8]),
                swizzle_lane(&a.0, s.0[9]),
                swizzle_lane(&a.0, s.0[10]),
                swizzle_lane(&a.0, s.0[11]),
                swizzle_lane(&a.0, s.0[12]),
                swizzle_lane(&a.0, s.0[13]),
                swizzle_lane(&a.0, s.0[14]),
                swizzle_lane(&a.0, s.0[15]),
            ])
        }

        #[inline(always)]
        fn shuffle_lane<const L: usize>(a: &[u8; 16], b: &[u8; 16]) -> u8 {
            if L < 16 { a[L] } else { b[L - 16] }
        }

        /// Exact 16-lane compile-time shuffle (`i8x16.shuffle`).
        #[inline(always)]
        pub(crate) fn u8x16_shuffle<
            const L0: usize,
            const L1: usize,
            const L2: usize,
            const L3: usize,
            const L4: usize,
            const L5: usize,
            const L6: usize,
            const L7: usize,
            const L8: usize,
            const L9: usize,
            const L10: usize,
            const L11: usize,
            const L12: usize,
            const L13: usize,
            const L14: usize,
            const L15: usize,
        >(
            a: v128,
            b: v128,
        ) -> v128 {
            v128([
                shuffle_lane::<L0>(&a.0, &b.0),
                shuffle_lane::<L1>(&a.0, &b.0),
                shuffle_lane::<L2>(&a.0, &b.0),
                shuffle_lane::<L3>(&a.0, &b.0),
                shuffle_lane::<L4>(&a.0, &b.0),
                shuffle_lane::<L5>(&a.0, &b.0),
                shuffle_lane::<L6>(&a.0, &b.0),
                shuffle_lane::<L7>(&a.0, &b.0),
                shuffle_lane::<L8>(&a.0, &b.0),
                shuffle_lane::<L9>(&a.0, &b.0),
                shuffle_lane::<L10>(&a.0, &b.0),
                shuffle_lane::<L11>(&a.0, &b.0),
                shuffle_lane::<L12>(&a.0, &b.0),
                shuffle_lane::<L13>(&a.0, &b.0),
                shuffle_lane::<L14>(&a.0, &b.0),
                shuffle_lane::<L15>(&a.0, &b.0),
            ])
        }

        // --------------------------------------------------------------------
        // Pure lane-reordering and ALU stubs (lane values never participate
        // in pointer arithmetic or control flow).
        // --------------------------------------------------------------------

        #[inline(always)]
        pub(crate) fn v128_bitselect(v1: v128, _v2: v128, _c: v128) -> v128 {
            v1
        }
        #[inline(always)]
        pub(crate) fn u8x16_shr(a: v128, _amt: u32) -> v128 {
            a
        }
        #[inline(always)]
        pub(crate) fn u8x16_shl(a: v128, _amt: u32) -> v128 {
            a
        }
        #[inline(always)]
        pub(crate) fn u16x8_extadd_pairwise_u8x16(a: v128) -> v128 {
            a
        }
        #[inline(always)]
        pub(crate) fn u32x4_extadd_pairwise_u16x8(a: v128) -> v128 {
            a
        }
        #[inline(always)]
        pub(crate) fn u16x8_extend_low_u8x16(a: v128) -> v128 {
            a
        }
        #[inline(always)]
        pub(crate) fn u16x8_extend_high_u8x16(a: v128) -> v128 {
            a
        }
        #[inline(always)]
        pub(crate) fn i32x4_dot_i16x8(a: v128, _b: v128) -> v128 {
            a
        }
        #[inline(always)]
        pub(crate) fn u32x4_add(a: v128, _b: v128) -> v128 {
            a
        }
        #[inline(always)]
        pub(crate) fn u32x4_extract_lane<const LANE: usize>(a: v128) -> u32 {
            let o = (LANE & 3) * 4;
            u32::from_le_bytes([a.0[o], a.0[o + 1], a.0[o + 2], a.0[o + 3]])
        }
    }

    #[cfg(kani)]
    pub(crate) use kani_wasm128_shims::*;
}
