//! Opt-in runtime-dispatched AVX2 Adler-32 for the `zlib` decoder (`feature = "simd"`).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const MOD_ADLER: u32 = 65521;

/// Runtime/compile-time AVX2 availability check.
#[inline]
pub(super) fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        false
    }
}

/// Horizontal sum of 8 unsigned 32-bit lanes in an AVX2 vector, returned as `u64`.
#[target_feature(enable = "avx2")]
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

/// Compute RFC 1950 Adler-32 using 2x-unrolled AVX2 `vpsadbw` + `vpmaddubsw` + `vpmaddwd`.
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn adler32_avx2(data: &[u8]) -> u32 {
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;

    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let weights = _mm256_setr_epi8(
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10,
        9, 8, 7, 6, 5, 4, 3, 2, 1,
    );

    // 160 blocks * 32 bytes = 5120 bytes per reduction chunk (even so 2x unroll is exact).
    const MAX_BLOCKS_PER_CHUNK: usize = 160;

    let mut ptr = data.as_ptr();
    let mut rem = data.len();

    while rem >= 32 {
        let blocks = (rem / 32).min(MAX_BLOCKS_PER_CHUNK);
        let chunk_bytes = blocks * 32;

        let mut v_s1 = zero;
        let mut v_s1_acc = zero;
        let mut v_s2_a = zero;
        let mut v_s2_b = zero;

        let pairs = blocks / 2;
        let mut i = 0;
        while i < pairs {
            let off = i * 64;
            // SAFETY: `off + 64 <= pairs * 64 <= blocks * 32 <= rem`.
            let (v0, v1) = unsafe {
                (
                    _mm256_loadu_si256(ptr.add(off).cast::<__m256i>()),
                    _mm256_loadu_si256(ptr.add(off + 32).cast::<__m256i>()),
                )
            };
            let sad0 = _mm256_sad_epu8(v0, zero);
            let sad1 = _mm256_sad_epu8(v1, zero);
            let v_s1_mid = _mm256_add_epi32(v_s1, sad0);
            v_s1_acc = _mm256_add_epi32(v_s1_acc, _mm256_add_epi32(v_s1, v_s1_mid));
            v_s1 = _mm256_add_epi32(v_s1_mid, sad1);

            let mad0 = _mm256_maddubs_epi16(v0, weights);
            let mad1 = _mm256_maddubs_epi16(v1, weights);
            v_s2_a = _mm256_add_epi32(v_s2_a, _mm256_madd_epi16(mad0, ones));
            v_s2_b = _mm256_add_epi32(v_s2_b, _mm256_madd_epi16(mad1, ones));
            i += 1;
        }

        if (blocks & 1) != 0 {
            let off = pairs * 64;
            // SAFETY: `off + 32 == blocks * 32 <= rem`.
            let v = unsafe { _mm256_loadu_si256(ptr.add(off).cast::<__m256i>()) };
            v_s1_acc = _mm256_add_epi32(v_s1_acc, v_s1);
            let sad = _mm256_sad_epu8(v, zero);
            v_s1 = _mm256_add_epi32(v_s1, sad);
            let mad = _mm256_maddubs_epi16(v, weights);
            v_s2_a = _mm256_add_epi32(v_s2_a, _mm256_madd_epi16(mad, ones));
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
