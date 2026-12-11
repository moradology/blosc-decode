//! Opt-in WebAssembly (`wasm32`) `simd128` kernels for byte-unshuffle and bit-unshuffle
//! (`feature = "simd"` with `-C target-feature=+simd128`).
//!
//! All arithmetic is audited for 32-bit `usize` (`slice.len() <= isize::MAX = 2^31 - 1`) and
//! works identically in `no_std` builds.

use crate::simd_intrinsics::wasm128::*;

#[inline(always)]
fn zip1_u8(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b)
}

#[inline(always)]
fn zip2_u8(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(a, b)
}

#[inline(always)]
fn zip1_u16(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23>(a, b)
}

#[inline(always)]
fn zip2_u16(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31>(a, b)
}

#[inline(always)]
fn zip1_u32(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23>(a, b)
}

#[inline(always)]
fn zip2_u32(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31>(a, b)
}

#[inline(always)]
fn zip1_u64(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23>(a, b)
}

#[inline(always)]
fn zip2_u64(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31>(a, b)
}

/// WASM `simd128` 2-byte unshuffle: interleaves `p0` and `p1` into `dst[..count * 2]`.
///
/// # Safety
/// Caller must run on a `wasm32` target with `simd128` enabled (or under `cfg(kani)`).
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
pub(crate) unsafe fn unshuffle_planes_2_wasm128(p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    let count = p0.len().min(p1.len()).min(dst.len() / 2);
    let n_chunks = count / 16;
    let p0_ptr = p0.as_ptr();
    let p1_ptr = p1.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    for i in 0..n_chunks {
        let off = i * 16;
        // SAFETY: `off + 16 <= count <= p0.len(), p1.len()` and `off * 2 + 32 <= count * 2 <= dst.len()`.
        unsafe {
            let v0 = v128_load(p0_ptr.add(off).cast::<v128>());
            let v1 = v128_load(p1_ptr.add(off).cast::<v128>());
            let out0 = zip1_u8(v0, v1);
            let out1 = zip2_u8(v0, v1);
            v128_store(dst_ptr.add(off * 2).cast::<v128>(), out0);
            v128_store(dst_ptr.add(off * 2 + 16).cast::<v128>(), out1);
        }
    }

    let done = n_chunks * 16;
    for (j, out) in dst[done * 2..count * 2].chunks_exact_mut(2).enumerate() {
        let i = done + j;
        out[0] = p0[i];
        out[1] = p1[i];
    }
}

/// WASM `simd128` 4-byte unshuffle: interleaves 4 byte planes into `dst[..count * 4]`.
///
/// # Safety
/// Caller must run on a `wasm32` target with `simd128` enabled (or under `cfg(kani)`).
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
pub(crate) unsafe fn unshuffle_planes_4_wasm128(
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
    let n_chunks = count / 16;
    let p0_ptr = p0.as_ptr();
    let p1_ptr = p1.as_ptr();
    let p2_ptr = p2.as_ptr();
    let p3_ptr = p3.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    for i in 0..n_chunks {
        let off = i * 16;
        // SAFETY: `off + 16 <= count <= p{0..3}.len()` and `off * 4 + 64 <= count * 4 <= dst.len()`.
        unsafe {
            let v0 = v128_load(p0_ptr.add(off).cast::<v128>());
            let v1 = v128_load(p1_ptr.add(off).cast::<v128>());
            let v2 = v128_load(p2_ptr.add(off).cast::<v128>());
            let v3 = v128_load(p3_ptr.add(off).cast::<v128>());

            let a0 = zip1_u8(v0, v1);
            let a1 = zip2_u8(v0, v1);
            let b0 = zip1_u8(v2, v3);
            let b1 = zip2_u8(v2, v3);

            let out0 = zip1_u16(a0, b0);
            let out1 = zip2_u16(a0, b0);
            let out2 = zip1_u16(a1, b1);
            let out3 = zip2_u16(a1, b1);

            let d = dst_ptr.add(off * 4);
            v128_store(d.cast::<v128>(), out0);
            v128_store(d.add(16).cast::<v128>(), out1);
            v128_store(d.add(32).cast::<v128>(), out2);
            v128_store(d.add(48).cast::<v128>(), out3);
        }
    }

    let done = n_chunks * 16;
    for (j, out) in dst[done * 4..count * 4].chunks_exact_mut(4).enumerate() {
        let i = done + j;
        out[0] = p0[i];
        out[1] = p1[i];
        out[2] = p2[i];
        out[3] = p3[i];
    }
}

/// Interleave 8 `v128` byte planes (already in registers) into 8 contiguous `v128` vectors (128 B).
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
unsafe fn interleave_8x16_vecs_wasm128(v: [v128; 8]) -> [v128; 8] {
    let a0 = zip1_u8(v[0], v[1]);
    let a1 = zip2_u8(v[0], v[1]);
    let b0 = zip1_u8(v[2], v[3]);
    let b1 = zip2_u8(v[2], v[3]);

    let c0 = zip1_u16(a0, b0);
    let c1 = zip2_u16(a0, b0);
    let c2 = zip1_u16(a1, b1);
    let c3 = zip2_u16(a1, b1);

    let a2 = zip1_u8(v[4], v[5]);
    let a3 = zip2_u8(v[4], v[5]);
    let b2 = zip1_u8(v[6], v[7]);
    let b3 = zip2_u8(v[6], v[7]);

    let d0 = zip1_u16(a2, b2);
    let d1 = zip2_u16(a2, b2);
    let d2 = zip1_u16(a3, b3);
    let d3 = zip2_u16(a3, b3);

    [
        zip1_u32(c0, d0),
        zip2_u32(c0, d0),
        zip1_u32(c1, d1),
        zip2_u32(c1, d1),
        zip1_u32(c2, d2),
        zip2_u32(c2, d2),
        zip1_u32(c3, d3),
        zip2_u32(c3, d3),
    ]
}

/// WASM `simd128` 8-byte unshuffle: interleaves 8 byte planes into `dst[..count * 8]`.
///
/// # Safety
/// Caller must run on a `wasm32` target with `simd128` enabled (or under `cfg(kani)`).
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
pub(crate) unsafe fn unshuffle_planes_8_wasm128(planes: [&[u8]; 8], dst: &mut [u8]) {
    let count = planes
        .iter()
        .map(|p| p.len())
        .fold(dst.len() / 8, usize::min);
    let n_chunks = count / 16;
    let ptrs: [*const u8; 8] = core::array::from_fn(|k| planes[k].as_ptr());
    let dst_ptr = dst.as_mut_ptr();

    for i in 0..n_chunks {
        let off = i * 16;
        // SAFETY: `off + 16 <= count <= planes[k].len()` and `off * 8 + 128 <= count * 8 <= dst.len()`.
        unsafe {
            let v: [v128; 8] = core::array::from_fn(|k| v128_load(ptrs[k].add(off).cast::<v128>()));
            let out = interleave_8x16_vecs_wasm128(v);
            let d = dst_ptr.add(off * 8);
            for (k, vec) in out.into_iter().enumerate() {
                v128_store(d.add(k * 16).cast::<v128>(), vec);
            }
        }
    }

    let done = n_chunks * 16;
    for (j, out) in dst[done * 8..count * 8].chunks_exact_mut(8).enumerate() {
        let i = done + j;
        for k in 0..8 {
            out[k] = planes[k][i];
        }
    }
}

/// WASM `simd128` 16-byte unshuffle: interleaves 16 byte planes into `dst[..count * 16]`.
///
/// # Safety
/// Caller must run on a `wasm32` target with `simd128` enabled (or under `cfg(kani)`).
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
pub(crate) unsafe fn unshuffle_planes_16_wasm128(planes: [&[u8]; 16], dst: &mut [u8]) {
    let count = planes
        .iter()
        .map(|p| p.len())
        .fold(dst.len() / 16, usize::min);
    let n_chunks = count / 16;
    let ptrs: [*const u8; 16] = core::array::from_fn(|k| planes[k].as_ptr());
    let dst_ptr = dst.as_mut_ptr();

    for i in 0..n_chunks {
        let off = i * 16;
        // SAFETY: `off + 16 <= count <= planes[k].len()` and `off * 16 + 256 <= count * 16 <= dst.len()`.
        unsafe {
            let v_lo: [v128; 8] =
                core::array::from_fn(|k| v128_load(ptrs[k].add(off).cast::<v128>()));
            let v_hi: [v128; 8] =
                core::array::from_fn(|k| v128_load(ptrs[k + 8].add(off).cast::<v128>()));
            let lo = interleave_8x16_vecs_wasm128(v_lo);
            let hi = interleave_8x16_vecs_wasm128(v_hi);
            let d = dst_ptr.add(off * 16);
            for k in 0..8 {
                let out0 = zip1_u64(lo[k], hi[k]);
                let out1 = zip2_u64(lo[k], hi[k]);
                v128_store(d.add(k * 32).cast::<v128>(), out0);
                v128_store(d.add(k * 32 + 16).cast::<v128>(), out1);
            }
        }
    }

    let done = n_chunks * 16;
    for (j, out) in dst[done * 16..count * 16].chunks_exact_mut(16).enumerate() {
        let i = done + j;
        for k in 0..16 {
            out[k] = planes[k][i];
        }
    }
}

/// Core 16-group (128-byte) WASM `simd128` 8×8 bit-matrix transpose.
///
/// Uses a 3-stage bit-butterfly with `v128_bitselect` across 16 parallel 8×8 bit blocks,
/// followed by [`interleave_8x16_vecs_wasm128`] to lay out the 16 groups contiguously.
///
/// # Safety
/// Caller must ensure `g_start + 16 <= planes[b].len()` for all `b in 0..8`.
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
unsafe fn transpose_16_bit_groups_wasm128(
    ptrs: [*const u8; 8],
    g_start: usize,
    m55: v128,
    m33: v128,
    m0f: v128,
) -> [v128; 8] {
    // SAFETY: Caller guarantees `g_start + 16 <= planes[b].len()` for all `b in 0..8`.
    let (r0, r1, r2, r3, r4, r5, r6, r7) = unsafe {
        (
            v128_load(ptrs[0].add(g_start).cast::<v128>()),
            v128_load(ptrs[1].add(g_start).cast::<v128>()),
            v128_load(ptrs[2].add(g_start).cast::<v128>()),
            v128_load(ptrs[3].add(g_start).cast::<v128>()),
            v128_load(ptrs[4].add(g_start).cast::<v128>()),
            v128_load(ptrs[5].add(g_start).cast::<v128>()),
            v128_load(ptrs[6].add(g_start).cast::<v128>()),
            v128_load(ptrs[7].add(g_start).cast::<v128>()),
        )
    };

    // Stage 1: transpose 2×2 bit sub-blocks (`0x55`, shift 1).
    let t0 = v128_bitselect(r0, u8x16_shl(r1, 1), m55);
    let t1 = v128_bitselect(u8x16_shr(r0, 1), r1, m55);
    let t2 = v128_bitselect(r2, u8x16_shl(r3, 1), m55);
    let t3 = v128_bitselect(u8x16_shr(r2, 1), r3, m55);
    let t4 = v128_bitselect(r4, u8x16_shl(r5, 1), m55);
    let t5 = v128_bitselect(u8x16_shr(r4, 1), r5, m55);
    let t6 = v128_bitselect(r6, u8x16_shl(r7, 1), m55);
    let t7 = v128_bitselect(u8x16_shr(r6, 1), r7, m55);

    // Stage 2: transpose 2×2 sub-blocks of 2-bit pairs (`0x33`, shift 2).
    let q0 = v128_bitselect(t0, u8x16_shl(t2, 2), m33);
    let q1 = v128_bitselect(t1, u8x16_shl(t3, 2), m33);
    let q2 = v128_bitselect(u8x16_shr(t0, 2), t2, m33);
    let q3 = v128_bitselect(u8x16_shr(t1, 2), t3, m33);
    let q4 = v128_bitselect(t4, u8x16_shl(t6, 2), m33);
    let q5 = v128_bitselect(t5, u8x16_shl(t7, 2), m33);
    let q6 = v128_bitselect(u8x16_shr(t4, 2), t6, m33);
    let q7 = v128_bitselect(u8x16_shr(t5, 2), t7, m33);

    // Stage 3: transpose 2×2 sub-blocks of 4-bit nibbles (`0x0F`, shift 4).
    let e = [
        v128_bitselect(q0, u8x16_shl(q4, 4), m0f),
        v128_bitselect(q1, u8x16_shl(q5, 4), m0f),
        v128_bitselect(q2, u8x16_shl(q6, 4), m0f),
        v128_bitselect(q3, u8x16_shl(q7, 4), m0f),
        v128_bitselect(u8x16_shr(q0, 4), q4, m0f),
        v128_bitselect(u8x16_shr(q1, 4), q5, m0f),
        v128_bitselect(u8x16_shr(q2, 4), q6, m0f),
        v128_bitselect(u8x16_shr(q3, 4), q7, m0f),
    ];

    // SAFETY: `simd128` is active in this function.
    unsafe { interleave_8x16_vecs_wasm128(e) }
}

/// WASM `simd128` bit-plane transpose for 16 groups (128 bytes) starting at `g_start`.
///
/// # Safety
/// Caller must ensure each `planes[b]` has length `>= g_start + 16`.
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
pub(crate) unsafe fn transpose_bit_tile16_wasm128(
    planes: &[&[u8]; 8],
    g_start: usize,
    dst: &mut [u8; 128],
) {
    let ptrs: [*const u8; 8] = core::array::from_fn(|b| planes[b].as_ptr());
    let dst_ptr = dst.as_mut_ptr();
    let m55 = u8x16_splat(0x55);
    let m33 = u8x16_splat(0x33);
    let m0f = u8x16_splat(0x0F);
    // SAFETY: Caller guarantees `g_start + 16 <= planes[b].len()` and `dst` is 128 bytes.
    unsafe {
        let out = transpose_16_bit_groups_wasm128(ptrs, g_start, m55, m33, m0f);
        for (k, v) in out.into_iter().enumerate() {
            v128_store(dst_ptr.add(k * 16).cast::<v128>(), v);
        }
    }
}

/// WASM `simd128` bit-plane transpose for `byte_dst.len() / 8` groups (8-byte output per group).
///
/// # Safety
/// Caller must run on a `wasm32` target with `simd128` enabled (or under `cfg(kani)`).
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
pub(crate) unsafe fn transpose_bit_plane_wasm128(planes: &[&[u8]; 8], byte_dst: &mut [u8]) {
    let n_groups = planes
        .iter()
        .map(|p| p.len())
        .fold(byte_dst.len() / 8, usize::min);
    let n_tiles = n_groups / 16;
    let ptrs: [*const u8; 8] = core::array::from_fn(|b| planes[b].as_ptr());
    let dst_ptr = byte_dst.as_mut_ptr();

    let m55 = u8x16_splat(0x55);
    let m33 = u8x16_splat(0x33);
    let m0f = u8x16_splat(0x0F);

    // SAFETY: `t * 16 + 16 <= n_groups <= planes[b].len()` and `t * 128 + 128 <= byte_dst.len()`.
    unsafe {
        for t in 0..n_tiles {
            let out = transpose_16_bit_groups_wasm128(ptrs, t * 16, m55, m33, m0f);
            let d = dst_ptr.add(t * 128);
            for (k, v) in out.into_iter().enumerate() {
                v128_store(d.add(k * 16).cast::<v128>(), v);
            }
        }
    }

    let done = n_tiles * 16;
    for (i, group) in byte_dst[done * 8..n_groups * 8]
        .chunks_exact_mut(8)
        .enumerate()
    {
        group.copy_from_slice(&super::transpose_bit_group(planes, done + i));
    }
}

/// WASM `simd128` tiled bit-unshuffle for fixed element widths `N in {2, 4, 8, 16}` reading from
/// `N` separate byte-plane slices (each `8 * n_groups` bytes).
///
/// # Safety
/// Caller must ensure each slice in `byte_planes` has length `>= 8 * n_groups` and
/// `dst.len() >= n_groups * 8 * N`.
#[cfg_attr(not(kani), target_feature(enable = "simd128"))]
pub(crate) unsafe fn unbitshuffle_tiled_planes_wasm128<const N: usize>(
    byte_planes: [&[u8]; N],
    dst: &mut [u8],
    n_groups: usize,
) {
    let mut tile = [[0u8; 128]; N];
    let n_tiles = n_groups / 16;

    for tile_idx in 0..n_tiles {
        let g_start = tile_idx * 16;
        for (k, plane_dst) in tile.iter_mut().enumerate() {
            let planes = super::bit_planes(byte_planes[k], n_groups);
            // SAFETY: `g_start + 16 <= n_groups == planes[b].len()`.
            unsafe {
                transpose_bit_tile16_wasm128(&planes, g_start, plane_dst);
            }
        }
        let out_slice = &mut dst[tile_idx * 128 * N..(tile_idx + 1) * 128 * N];
        // SAFETY: `simd128` is active in this function.
        unsafe {
            match N {
                2 => unshuffle_planes_2_wasm128(&tile[0], &tile[1], out_slice),
                4 => unshuffle_planes_4_wasm128(&tile[0], &tile[1], &tile[2], &tile[3], out_slice),
                8 => unshuffle_planes_8_wasm128(
                    core::array::from_fn(|k| tile[k].as_slice()),
                    out_slice,
                ),
                16 => unshuffle_planes_16_wasm128(
                    core::array::from_fn(|k| tile[k].as_slice()),
                    out_slice,
                ),
                _ => unreachable!(),
            }
        }
    }

    let done_groups = n_tiles * 16;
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
