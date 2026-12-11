//! Opt-in runtime-dispatched AVX2 kernels for byte-unshuffle and bit-unshuffle (`feature = "simd"`).

#[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
use crate::simd_intrinsics::*;

/// AVX2 2-byte unshuffle: interleaves `p0` and `p1` into `dst[..count * 2]`.
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU.
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
pub(crate) unsafe fn unshuffle_planes_2_avx2(p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    let count = p0.len().min(p1.len()).min(dst.len() / 2);
    let n_chunks = count / 32;
    let p0_ptr = p0.as_ptr();
    let p1_ptr = p1.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    for i in 0..n_chunks {
        let off = i * 32;
        // SAFETY: `off + 32 <= count <= p0.len(), p1.len()` and `off * 2 + 64 <= count * 2 <= dst.len()`.
        unsafe {
            let v0 = _mm256_loadu_si256(p0_ptr.add(off).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(p1_ptr.add(off).cast::<__m256i>());
            let lo = _mm256_unpacklo_epi8(v0, v1);
            let hi = _mm256_unpackhi_epi8(v0, v1);
            let out0 = _mm256_permute2x128_si256::<0x20>(lo, hi);
            let out1 = _mm256_permute2x128_si256::<0x31>(lo, hi);
            _mm256_storeu_si256(dst_ptr.add(off * 2).cast::<__m256i>(), out0);
            _mm256_storeu_si256(dst_ptr.add(off * 2 + 32).cast::<__m256i>(), out1);
        }
    }

    let done = n_chunks * 32;
    for (j, out) in dst[done * 2..count * 2].chunks_exact_mut(2).enumerate() {
        let i = done + j;
        out[0] = p0[i];
        out[1] = p1[i];
    }
}

/// AVX2 4-byte unshuffle: interleaves 4 byte planes into `dst[..count * 4]`.
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU.
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
pub(crate) unsafe fn unshuffle_planes_4_avx2(
    p0: &[u8],
    p1: &[u8],
    p2: &[u8],
    p3: &[u8],
    dst: &mut [u8],
) {
    let count = p0
        .len()
        .min(p1.len())
        .min(p2.len())
        .min(p3.len())
        .min(dst.len() / 4);
    let n_chunks = count / 32;
    let p0_ptr = p0.as_ptr();
    let p1_ptr = p1.as_ptr();
    let p2_ptr = p2.as_ptr();
    let p3_ptr = p3.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    for i in 0..n_chunks {
        let off = i * 32;
        // SAFETY: `off + 32 <= count <= p{0..3}.len()` and `off * 4 + 128 <= count * 4 <= dst.len()`.
        unsafe {
            let v0 = _mm256_loadu_si256(p0_ptr.add(off).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(p1_ptr.add(off).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(p2_ptr.add(off).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(p3_ptr.add(off).cast::<__m256i>());

            let a0 = _mm256_unpacklo_epi8(v0, v1);
            let a1 = _mm256_unpackhi_epi8(v0, v1);
            let b0 = _mm256_unpacklo_epi8(v2, v3);
            let b1 = _mm256_unpackhi_epi8(v2, v3);

            let c0 = _mm256_unpacklo_epi16(a0, b0);
            let c1 = _mm256_unpackhi_epi16(a0, b0);
            let c2 = _mm256_unpacklo_epi16(a1, b1);
            let c3 = _mm256_unpackhi_epi16(a1, b1);

            let out0 = _mm256_permute2x128_si256::<0x20>(c0, c1);
            let out1 = _mm256_permute2x128_si256::<0x20>(c2, c3);
            let out2 = _mm256_permute2x128_si256::<0x31>(c0, c1);
            let out3 = _mm256_permute2x128_si256::<0x31>(c2, c3);

            let d = dst_ptr.add(off * 4);
            _mm256_storeu_si256(d.cast::<__m256i>(), out0);
            _mm256_storeu_si256(d.add(32).cast::<__m256i>(), out1);
            _mm256_storeu_si256(d.add(64).cast::<__m256i>(), out2);
            _mm256_storeu_si256(d.add(96).cast::<__m256i>(), out3);
        }
    }

    let done = n_chunks * 32;
    for (j, out) in dst[done * 4..count * 4].chunks_exact_mut(4).enumerate() {
        let i = done + j;
        out[0] = p0[i];
        out[1] = p1[i];
        out[2] = p2[i];
        out[3] = p3[i];
    }
}

/// Interleave within each 128-bit lane. Vector k holds elements 2k and 2k+1
/// in the low lane and their counterparts 16 elements later in the high lane.
///
/// # Safety
/// Caller must ensure AVX2 is supported and each pointer in `ptrs` is valid for 32 bytes at `off`.
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
unsafe fn interleave_8x32_lanes_avx2(ptrs: [*const u8; 8], off: usize) -> [__m256i; 8] {
    // SAFETY: Caller guarantees each `ptrs[b].add(off)` is readable for 32 bytes.
    unsafe {
        let v0 = _mm256_loadu_si256(ptrs[0].add(off).cast::<__m256i>());
        let v1 = _mm256_loadu_si256(ptrs[1].add(off).cast::<__m256i>());
        let v2 = _mm256_loadu_si256(ptrs[2].add(off).cast::<__m256i>());
        let v3 = _mm256_loadu_si256(ptrs[3].add(off).cast::<__m256i>());

        let a0 = _mm256_unpacklo_epi8(v0, v1);
        let a1 = _mm256_unpackhi_epi8(v0, v1);
        let b0 = _mm256_unpacklo_epi8(v2, v3);
        let b1 = _mm256_unpackhi_epi8(v2, v3);

        let c0 = _mm256_unpacklo_epi16(a0, b0);
        let c1 = _mm256_unpackhi_epi16(a0, b0);
        let c2 = _mm256_unpacklo_epi16(a1, b1);
        let c3 = _mm256_unpackhi_epi16(a1, b1);

        let v4 = _mm256_loadu_si256(ptrs[4].add(off).cast::<__m256i>());
        let v5 = _mm256_loadu_si256(ptrs[5].add(off).cast::<__m256i>());
        let v6 = _mm256_loadu_si256(ptrs[6].add(off).cast::<__m256i>());
        let v7 = _mm256_loadu_si256(ptrs[7].add(off).cast::<__m256i>());

        let a2 = _mm256_unpacklo_epi8(v4, v5);
        let a3 = _mm256_unpackhi_epi8(v4, v5);
        let b2 = _mm256_unpacklo_epi8(v6, v7);
        let b3 = _mm256_unpackhi_epi8(v6, v7);

        let d0 = _mm256_unpacklo_epi16(a2, b2);
        let d1 = _mm256_unpackhi_epi16(a2, b2);
        let d2 = _mm256_unpacklo_epi16(a3, b3);
        let d3 = _mm256_unpackhi_epi16(a3, b3);

        let e0 = _mm256_unpacklo_epi32(c0, d0);
        let e1 = _mm256_unpackhi_epi32(c0, d0);
        let e2 = _mm256_unpacklo_epi32(c1, d1);
        let e3 = _mm256_unpackhi_epi32(c1, d1);
        let e4 = _mm256_unpacklo_epi32(c2, d2);
        let e5 = _mm256_unpackhi_epi32(c2, d2);
        let e6 = _mm256_unpacklo_epi32(c3, d3);
        let e7 = _mm256_unpackhi_epi32(c3, d3);

        [e0, e1, e2, e3, e4, e5, e6, e7]
    }
}

/// Core 32-element AVX2 8-plane interleave returning 8 contiguous `__m256i` vectors (256 bytes).
///
/// # Safety
/// Caller must ensure AVX2 is supported and each pointer in `ptrs` is valid for 32 bytes at `off`.
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
unsafe fn interleave_8x32_avx2(ptrs: [*const u8; 8], off: usize) -> [__m256i; 8] {
    // SAFETY: The caller guarantees 32 readable bytes per plane at `off`.
    let [e0, e1, e2, e3, e4, e5, e6, e7] = unsafe { interleave_8x32_lanes_avx2(ptrs, off) };
    [
        _mm256_permute2x128_si256::<0x20>(e0, e1),
        _mm256_permute2x128_si256::<0x20>(e2, e3),
        _mm256_permute2x128_si256::<0x20>(e4, e5),
        _mm256_permute2x128_si256::<0x20>(e6, e7),
        _mm256_permute2x128_si256::<0x31>(e0, e1),
        _mm256_permute2x128_si256::<0x31>(e2, e3),
        _mm256_permute2x128_si256::<0x31>(e4, e5),
        _mm256_permute2x128_si256::<0x31>(e6, e7),
    ]
}

/// AVX2 8-byte unshuffle: interleaves 8 byte planes into `dst[..count * 8]`.
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU.
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
pub(crate) unsafe fn unshuffle_planes_8_avx2(planes: [&[u8]; 8], dst: &mut [u8]) {
    let count = planes
        .iter()
        .map(|p| p.len())
        .fold(dst.len() / 8, usize::min);
    let n_chunks = count / 32;
    let ptrs: [*const u8; 8] = core::array::from_fn(|b| planes[b].as_ptr());
    let dst_ptr = dst.as_mut_ptr();

    for i in 0..n_chunks {
        let off = i * 32;
        // SAFETY: `off + 32 <= count <= planes[b].len()` and `off * 8 + 256 <= count * 8 <= dst.len()`.
        unsafe {
            let out = interleave_8x32_avx2(ptrs, off);
            let d = dst_ptr.add(off * 8);
            for (k, v) in out.into_iter().enumerate() {
                _mm256_storeu_si256(d.add(k * 32).cast::<__m256i>(), v);
            }
        }
    }

    let done = n_chunks * 32;
    for (j, out) in dst[done * 8..count * 8].chunks_exact_mut(8).enumerate() {
        let i = done + j;
        for b in 0..8 {
            out[b] = planes[b][i];
        }
    }
}

/// AVX2 16-byte unshuffle: interleaves 16 byte planes into `dst[..count * 16]`.
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU.
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
pub(crate) unsafe fn unshuffle_planes_16_avx2(planes: [&[u8]; 16], dst: &mut [u8]) {
    let count = planes
        .iter()
        .map(|p| p.len())
        .fold(dst.len() / 16, usize::min);
    let n_chunks = count / 32;
    let ptrs_lo: [*const u8; 8] = core::array::from_fn(|b| planes[b].as_ptr());
    let ptrs_hi: [*const u8; 8] = core::array::from_fn(|b| planes[b + 8].as_ptr());
    let dst_ptr = dst.as_mut_ptr();

    for i in 0..n_chunks {
        let off = i * 32;
        // SAFETY: `off + 32 <= count <= planes[b].len()` and `off * 16 + 512 <= count * 16 <= dst.len()`.
        unsafe {
            let lo = interleave_8x32_lanes_avx2(ptrs_lo, off);
            let hi = interleave_8x32_lanes_avx2(ptrs_hi, off);
            let d = dst_ptr.add(off * 16);
            for k in 0..8 {
                // Swap the middle qwords [0, 1, 2, 3] -> [0, 2, 1, 3] so the
                // unpacks produce consecutive elements. Doing the equivalent
                // permute2x128 after unpack makes LLVM emit four cross-lane
                // shuffles and two blends per pair instead of two shuffles.
                let a = _mm256_permute4x64_epi64::<0xd8>(lo[k]);
                let b = _mm256_permute4x64_epi64::<0xd8>(hi[k]);
                let out0 = _mm256_unpacklo_epi64(a, b);
                let out1 = _mm256_unpackhi_epi64(a, b);
                _mm256_storeu_si256(d.add(k * 32).cast::<__m256i>(), out0);
                _mm256_storeu_si256(d.add(k * 32 + 256).cast::<__m256i>(), out1);
            }
        }
    }

    let done = n_chunks * 32;
    for (j, out) in dst[done * 16..count * 16].chunks_exact_mut(16).enumerate() {
        let i = done + j;
        for b in 0..16 {
            out[b] = planes[b][i];
        }
    }
}

/// Transpose 4 consecutive 8×8 bit groups packed in `x` (4 × `u64` lanes, each lane
/// `[p0[g], p1[g], ..., p7[g]]`) using pure AVX2 64-bit SWAR (zero GPR crossings).
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
unsafe fn transpose_4_bit_groups_swar_avx2(
    mut x: __m256i,
    m1: __m256i,
    m2: __m256i,
    m3: __m256i,
) -> __m256i {
    let t = _mm256_and_si256(_mm256_xor_si256(x, _mm256_srli_epi64::<7>(x)), m1);
    x = _mm256_xor_si256(x, _mm256_xor_si256(t, _mm256_slli_epi64::<7>(t)));
    let t = _mm256_and_si256(_mm256_xor_si256(x, _mm256_srli_epi64::<14>(x)), m2);
    x = _mm256_xor_si256(x, _mm256_xor_si256(t, _mm256_slli_epi64::<14>(t)));
    let t = _mm256_and_si256(_mm256_xor_si256(x, _mm256_srli_epi64::<28>(x)), m3);
    _mm256_xor_si256(x, _mm256_xor_si256(t, _mm256_slli_epi64::<28>(t)))
}

/// AVX2 bit-plane transpose for 32 groups (256 bytes) starting at `g_start`.
///
/// # Safety
/// Caller must ensure AVX2 is supported and each `planes[b]` has length `>= g_start + 32`.
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
pub(crate) unsafe fn transpose_bit_tile32_avx2(
    planes: &[&[u8]; 8],
    g_start: usize,
    dst: &mut [u8; 256],
) {
    let ptrs: [*const u8; 8] = core::array::from_fn(|b| planes[b].as_ptr());
    let dst_ptr = dst.as_mut_ptr();
    // SAFETY: Caller guarantees `g_start + 32 <= planes[b].len()` and `dst` is 256 bytes.
    unsafe {
        let m1 = _mm256_set1_epi64x(0x00AA_00AA_00AA_00AAu64 as i64);
        let m2 = _mm256_set1_epi64x(0x0000_CCCC_0000_CCCCu64 as i64);
        let m3 = _mm256_set1_epi64x(0x0000_0000_F0F0_F0F0u64 as i64);
        let groups = interleave_8x32_avx2(ptrs, g_start);
        for (k, v) in groups.into_iter().enumerate() {
            let out = transpose_4_bit_groups_swar_avx2(v, m1, m2, m3);
            _mm256_storeu_si256(dst_ptr.add(k * 32).cast::<__m256i>(), out);
        }
    }
}

/// AVX2 bit-plane transpose for `byte_dst.len() / 8` groups (8-byte output per group).
///
/// # Safety
/// Caller must ensure AVX2 is supported on the current CPU.
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
pub(crate) unsafe fn transpose_bit_plane_avx2(planes: &[&[u8]; 8], byte_dst: &mut [u8]) {
    let n_groups = planes
        .iter()
        .map(|p| p.len())
        .fold(byte_dst.len() / 8, usize::min);
    let n_tiles = n_groups / 32;
    let ptrs: [*const u8; 8] = core::array::from_fn(|b| planes[b].as_ptr());
    let dst_ptr = byte_dst.as_mut_ptr();

    // SAFETY: `t * 32 + 32 <= n_groups <= planes[b].len()` and `t * 256 + 256 <= byte_dst.len()`.
    unsafe {
        let m1 = _mm256_set1_epi64x(0x00AA_00AA_00AA_00AAu64 as i64);
        let m2 = _mm256_set1_epi64x(0x0000_CCCC_0000_CCCCu64 as i64);
        let m3 = _mm256_set1_epi64x(0x0000_0000_F0F0_F0F0u64 as i64);
        for t in 0..n_tiles {
            let groups = interleave_8x32_avx2(ptrs, t * 32);
            let d = dst_ptr.add(t * 256);
            for (k, v) in groups.into_iter().enumerate() {
                let out = transpose_4_bit_groups_swar_avx2(v, m1, m2, m3);
                _mm256_storeu_si256(d.add(k * 32).cast::<__m256i>(), out);
            }
        }
    }

    let done = n_tiles * 32;
    for (i, group) in byte_dst[done * 8..n_groups * 8]
        .chunks_exact_mut(8)
        .enumerate()
    {
        group.copy_from_slice(&super::transpose_bit_group(planes, done + i));
    }
}

/// AVX2 tiled bit-unshuffle for fixed element widths `N in {2, 4, 8, 16}` reading from
/// `N` separate byte-plane slices (each `8 * n_groups` bytes).
///
/// # Safety
/// Caller must ensure AVX2 is supported, each slice in `byte_planes` has length `>= 8 * n_groups`,
/// and `dst.len() >= n_groups * 8 * N`.
#[cfg_attr(not(kani), target_feature(enable = "avx2"))]
pub(crate) unsafe fn unbitshuffle_tiled_planes_avx2<const N: usize>(
    byte_planes: [&[u8]; N],
    dst: &mut [u8],
    n_groups: usize,
) {
    let mut tile = [[0u8; 256]; N];
    let n_tiles = n_groups / 32;

    for tile_idx in 0..n_tiles {
        let g_start = tile_idx * 32;
        for (k, plane_dst) in tile.iter_mut().enumerate() {
            let planes = super::bit_planes(byte_planes[k], n_groups);
            // SAFETY: AVX2 is enabled and `g_start + 32 <= n_groups == planes[b].len()`.
            unsafe {
                transpose_bit_tile32_avx2(&planes, g_start, plane_dst);
            }
        }
        let out_slice = &mut dst[tile_idx * 256 * N..(tile_idx + 1) * 256 * N];
        // SAFETY: Caller guarantees AVX2 is supported on the current CPU.
        unsafe {
            match N {
                2 => unshuffle_planes_2_avx2(&tile[0], &tile[1], out_slice),
                4 => unshuffle_planes_4_avx2(&tile[0], &tile[1], &tile[2], &tile[3], out_slice),
                8 => {
                    unshuffle_planes_8_avx2(core::array::from_fn(|k| tile[k].as_slice()), out_slice)
                }
                16 => unshuffle_planes_16_avx2(
                    core::array::from_fn(|k| tile[k].as_slice()),
                    out_slice,
                ),
                _ => unreachable!(),
            }
        }
    }

    let done_groups = n_tiles * 32;
    let rem_groups = n_groups - done_groups;
    if rem_groups > 0 {
        let rem_bytes_per_plane = rem_groups * 8;
        for (k, plane_dst) in tile.iter_mut().enumerate() {
            let planes = super::bit_planes(byte_planes[k], n_groups);
            for (i, group) in plane_dst[..rem_bytes_per_plane]
                .chunks_exact_mut(8)
                .enumerate()
            {
                group.copy_from_slice(&super::transpose_bit_group(&planes, done_groups + i));
            }
        }
        let out_slice = &mut dst[done_groups * 8 * N..n_groups * 8 * N];
        for (i, out) in out_slice.chunks_exact_mut(N).enumerate() {
            for k in 0..N {
                out[k] = tile[k][i];
            }
        }
    }
}
