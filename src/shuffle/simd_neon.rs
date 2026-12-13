//! Opt-in ARM64 (`aarch64`) NEON kernels for byte-unshuffle and bit-unshuffle (`feature = "simd"`).
//!
//! NEON is mandatory/baseline on `aarch64`, so these kernels require no runtime CPU feature
//! detection and work identically in `no_std` builds.

use crate::simd_intrinsics::neon::*;

/// NEON 2-byte unshuffle: interleaves `p0` and `p1` into `dst[..count * 2]`.
///
/// # Safety
/// Safe to call on any `aarch64` CPU (NEON is baseline).
#[cfg_attr(not(kani), target_feature(enable = "neon"))]
pub(crate) unsafe fn unshuffle_planes_2_neon(p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    let count = p0.len().min(p1.len()).min(dst.len() / 2);
    let n_chunks = count / 16;
    let p0_ptr = p0.as_ptr();
    let p1_ptr = p1.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    for i in 0..n_chunks {
        let off = i * 16;
        // SAFETY: `off + 16 <= count <= p0.len(), p1.len()` and `off * 2 + 32 <= count * 2 <= dst.len()`.
        unsafe {
            let v0 = vld1q_u8(p0_ptr.add(off));
            let v1 = vld1q_u8(p1_ptr.add(off));
            let out0 = vzip1q_u8(v0, v1);
            let out1 = vzip2q_u8(v0, v1);
            vst1q_u8(dst_ptr.add(off * 2), out0);
            vst1q_u8(dst_ptr.add(off * 2 + 16), out1);
        }
    }

    let done = n_chunks * 16;
    for (j, out) in dst[done * 2..count * 2].chunks_exact_mut(2).enumerate() {
        let i = done + j;
        out[0] = p0[i];
        out[1] = p1[i];
    }
}

/// NEON 4-byte unshuffle: interleaves 4 byte planes into `dst[..count * 4]`.
///
/// # Safety
/// Safe to call on any `aarch64` CPU (NEON is baseline).
#[cfg_attr(not(kani), target_feature(enable = "neon"))]
pub(crate) unsafe fn unshuffle_planes_4_neon(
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
            let v0 = vld1q_u8(p0_ptr.add(off));
            let v1 = vld1q_u8(p1_ptr.add(off));
            let v2 = vld1q_u8(p2_ptr.add(off));
            let v3 = vld1q_u8(p3_ptr.add(off));

            let a0 = vreinterpretq_u16_u8(vzip1q_u8(v0, v1));
            let a1 = vreinterpretq_u16_u8(vzip2q_u8(v0, v1));
            let b0 = vreinterpretq_u16_u8(vzip1q_u8(v2, v3));
            let b1 = vreinterpretq_u16_u8(vzip2q_u8(v2, v3));

            let out0 = vreinterpretq_u8_u16(vzip1q_u16(a0, b0));
            let out1 = vreinterpretq_u8_u16(vzip2q_u16(a0, b0));
            let out2 = vreinterpretq_u8_u16(vzip1q_u16(a1, b1));
            let out3 = vreinterpretq_u8_u16(vzip2q_u16(a1, b1));

            let d = dst_ptr.add(off * 4);
            vst1q_u8(d, out0);
            vst1q_u8(d.add(16), out1);
            vst1q_u8(d.add(32), out2);
            vst1q_u8(d.add(48), out3);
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

/// Interleave 8 `uint8x16_t` byte planes (already in registers) into 8 contiguous
/// `uint8x16_t` vectors (128 bytes).
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "neon"))]
unsafe fn interleave_8x16_vecs_neon(v: [uint8x16_t; 8]) -> [uint8x16_t; 8] {
    let a0 = vreinterpretq_u16_u8(vzip1q_u8(v[0], v[1]));
    let a1 = vreinterpretq_u16_u8(vzip2q_u8(v[0], v[1]));
    let b0 = vreinterpretq_u16_u8(vzip1q_u8(v[2], v[3]));
    let b1 = vreinterpretq_u16_u8(vzip2q_u8(v[2], v[3]));

    let c0 = vreinterpretq_u32_u16(vzip1q_u16(a0, b0));
    let c1 = vreinterpretq_u32_u16(vzip2q_u16(a0, b0));
    let c2 = vreinterpretq_u32_u16(vzip1q_u16(a1, b1));
    let c3 = vreinterpretq_u32_u16(vzip2q_u16(a1, b1));

    let a2 = vreinterpretq_u16_u8(vzip1q_u8(v[4], v[5]));
    let a3 = vreinterpretq_u16_u8(vzip2q_u8(v[4], v[5]));
    let b2 = vreinterpretq_u16_u8(vzip1q_u8(v[6], v[7]));
    let b3 = vreinterpretq_u16_u8(vzip2q_u8(v[6], v[7]));

    let d0 = vreinterpretq_u32_u16(vzip1q_u16(a2, b2));
    let d1 = vreinterpretq_u32_u16(vzip2q_u16(a2, b2));
    let d2 = vreinterpretq_u32_u16(vzip1q_u16(a3, b3));
    let d3 = vreinterpretq_u32_u16(vzip2q_u16(a3, b3));

    [
        vreinterpretq_u8_u32(vzip1q_u32(c0, d0)),
        vreinterpretq_u8_u32(vzip2q_u32(c0, d0)),
        vreinterpretq_u8_u32(vzip1q_u32(c1, d1)),
        vreinterpretq_u8_u32(vzip2q_u32(c1, d1)),
        vreinterpretq_u8_u32(vzip1q_u32(c2, d2)),
        vreinterpretq_u8_u32(vzip2q_u32(c2, d2)),
        vreinterpretq_u8_u32(vzip1q_u32(c3, d3)),
        vreinterpretq_u8_u32(vzip2q_u32(c3, d3)),
    ]
}

/// Core 16-element NEON 8-plane interleave returning 8 contiguous `uint8x16_t` vectors (128 bytes).
///
/// # Safety
/// Caller must ensure each pointer in `ptrs` is valid for 16 readable bytes at `off`.
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "neon"))]
unsafe fn interleave_8x16_neon(ptrs: [*const u8; 8], off: usize) -> [uint8x16_t; 8] {
    // SAFETY: Caller guarantees each `ptrs[b].add(off)` is readable for 16 bytes.
    unsafe {
        let v = [
            vld1q_u8(ptrs[0].add(off)),
            vld1q_u8(ptrs[1].add(off)),
            vld1q_u8(ptrs[2].add(off)),
            vld1q_u8(ptrs[3].add(off)),
            vld1q_u8(ptrs[4].add(off)),
            vld1q_u8(ptrs[5].add(off)),
            vld1q_u8(ptrs[6].add(off)),
            vld1q_u8(ptrs[7].add(off)),
        ];
        interleave_8x16_vecs_neon(v)
    }
}

/// NEON 8-byte unshuffle: interleaves 8 byte planes into `dst[..count * 8]`.
///
/// # Safety
/// Safe to call on any `aarch64` CPU (NEON is baseline).
#[cfg_attr(not(kani), target_feature(enable = "neon"))]
pub(crate) unsafe fn unshuffle_planes_8_neon(planes: [&[u8]; 8], dst: &mut [u8]) {
    let count = planes
        .iter()
        .map(|p| p.len())
        .fold(dst.len() / 8, usize::min);
    let n_chunks = count / 16;
    let ptrs: [*const u8; 8] = core::array::from_fn(|b| planes[b].as_ptr());
    let dst_ptr = dst.as_mut_ptr();

    for i in 0..n_chunks {
        let off = i * 16;
        // SAFETY: `off + 16 <= count <= planes[b].len()` and `off * 8 + 128 <= count * 8 <= dst.len()`.
        unsafe {
            let out = interleave_8x16_neon(ptrs, off);
            let d = dst_ptr.add(off * 8);
            for (k, v) in out.into_iter().enumerate() {
                vst1q_u8(d.add(k * 16), v);
            }
        }
    }

    let done = n_chunks * 16;
    for (j, out) in dst[done * 8..count * 8].chunks_exact_mut(8).enumerate() {
        let i = done + j;
        for b in 0..8 {
            out[b] = planes[b][i];
        }
    }
}

/// NEON 16-byte unshuffle: interleaves 16 byte planes into `dst[..count * 16]`.
///
/// # Safety
/// Safe to call on any `aarch64` CPU (NEON is baseline).
#[cfg_attr(not(kani), target_feature(enable = "neon"))]
pub(crate) unsafe fn unshuffle_planes_16_neon(planes: [&[u8]; 16], dst: &mut [u8]) {
    let count = planes
        .iter()
        .map(|p| p.len())
        .fold(dst.len() / 16, usize::min);
    let n_chunks = count / 16;
    let ptrs_lo: [*const u8; 8] = core::array::from_fn(|b| planes[b].as_ptr());
    let ptrs_hi: [*const u8; 8] = core::array::from_fn(|b| planes[b + 8].as_ptr());
    let dst_ptr = dst.as_mut_ptr();

    for i in 0..n_chunks {
        let off = i * 16;
        // SAFETY: `off + 16 <= count <= planes[b].len()` and `off * 16 + 256 <= count * 16 <= dst.len()`.
        unsafe {
            let lo = interleave_8x16_neon(ptrs_lo, off);
            let hi = interleave_8x16_neon(ptrs_hi, off);
            let d = dst_ptr.add(off * 16);
            for k in 0..8 {
                let l = vreinterpretq_u64_u8(lo[k]);
                let h = vreinterpretq_u64_u8(hi[k]);
                let out0 = vreinterpretq_u8_u64(vzip1q_u64(l, h));
                let out1 = vreinterpretq_u8_u64(vzip2q_u64(l, h));
                vst1q_u8(d.add(k * 32), out0);
                vst1q_u8(d.add(k * 32 + 16), out1);
            }
        }
    }

    let done = n_chunks * 16;
    for (j, out) in dst[done * 16..count * 16].chunks_exact_mut(16).enumerate() {
        let i = done + j;
        for b in 0..16 {
            out[b] = planes[b][i];
        }
    }
}

/// Transpose 16 consecutive 8×8 bit groups (128 bytes) in NEON registers using a 3-stage
/// `vbslq_u8` bit-butterfly followed by 8-way `vzip` interleave (zero scalar gathers).
///
/// # Safety
/// Caller must ensure each `ptrs[b].add(off)` is valid for 16 readable bytes.
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "neon"))]
unsafe fn transpose_16_bit_groups_neon(
    ptrs: [*const u8; 8],
    off: usize,
    m55: uint8x16_t,
    m33: uint8x16_t,
    m0f: uint8x16_t,
) -> [uint8x16_t; 8] {
    // SAFETY: Caller guarantees each `ptrs[b].add(off)` is readable for 16 bytes.
    let r = unsafe {
        [
            vld1q_u8(ptrs[0].add(off)),
            vld1q_u8(ptrs[1].add(off)),
            vld1q_u8(ptrs[2].add(off)),
            vld1q_u8(ptrs[3].add(off)),
            vld1q_u8(ptrs[4].add(off)),
            vld1q_u8(ptrs[5].add(off)),
            vld1q_u8(ptrs[6].add(off)),
            vld1q_u8(ptrs[7].add(off)),
        ]
    };

    // Stage 1: swap odd/even bits between adjacent bit-planes (0,1), (2,3), (4,5), (6,7).
    let p0 = vbslq_u8(m55, r[0], vshlq_n_u8::<1>(r[1]));
    let p1 = vbslq_u8(m55, vshrq_n_u8::<1>(r[0]), r[1]);
    let p2 = vbslq_u8(m55, r[2], vshlq_n_u8::<1>(r[3]));
    let p3 = vbslq_u8(m55, vshrq_n_u8::<1>(r[2]), r[3]);
    let p4 = vbslq_u8(m55, r[4], vshlq_n_u8::<1>(r[5]));
    let p5 = vbslq_u8(m55, vshrq_n_u8::<1>(r[4]), r[5]);
    let p6 = vbslq_u8(m55, r[6], vshlq_n_u8::<1>(r[7]));
    let p7 = vbslq_u8(m55, vshrq_n_u8::<1>(r[6]), r[7]);

    // Stage 2: swap 2-bit pairs between (0,2), (1,3), (4,6), (5,7).
    let q0 = vbslq_u8(m33, p0, vshlq_n_u8::<2>(p2));
    let q2 = vbslq_u8(m33, vshrq_n_u8::<2>(p0), p2);
    let q1 = vbslq_u8(m33, p1, vshlq_n_u8::<2>(p3));
    let q3 = vbslq_u8(m33, vshrq_n_u8::<2>(p1), p3);
    let q4 = vbslq_u8(m33, p4, vshlq_n_u8::<2>(p6));
    let q6 = vbslq_u8(m33, vshrq_n_u8::<2>(p4), p6);
    let q5 = vbslq_u8(m33, p5, vshlq_n_u8::<2>(p7));
    let q7 = vbslq_u8(m33, vshrq_n_u8::<2>(p5), p7);

    // Stage 3: swap nibbles between (0,4), (1,5), (2,6), (3,7).
    let e = [
        vbslq_u8(m0f, q0, vshlq_n_u8::<4>(q4)),
        vbslq_u8(m0f, q1, vshlq_n_u8::<4>(q5)),
        vbslq_u8(m0f, q2, vshlq_n_u8::<4>(q6)),
        vbslq_u8(m0f, q3, vshlq_n_u8::<4>(q7)),
        vbslq_u8(m0f, vshrq_n_u8::<4>(q0), q4),
        vbslq_u8(m0f, vshrq_n_u8::<4>(q1), q5),
        vbslq_u8(m0f, vshrq_n_u8::<4>(q2), q6),
        vbslq_u8(m0f, vshrq_n_u8::<4>(q3), q7),
    ];

    // SAFETY: NEON is active in this function.
    unsafe { interleave_8x16_vecs_neon(e) }
}

/// NEON bit-plane transpose for 16 groups (128 bytes) starting at `g_start`.
///
/// # Safety
/// Caller must ensure each `planes[b]` has length `>= g_start + 16`.
#[inline]
#[cfg_attr(not(kani), target_feature(enable = "neon"))]
pub(crate) unsafe fn transpose_bit_tile16_neon(
    planes: &[&[u8]; 8],
    g_start: usize,
    dst: &mut [u8; 128],
) {
    let ptrs: [*const u8; 8] = core::array::from_fn(|b| planes[b].as_ptr());
    let dst_ptr = dst.as_mut_ptr();
    let m55 = vdupq_n_u8(0x55);
    let m33 = vdupq_n_u8(0x33);
    let m0f = vdupq_n_u8(0x0F);
    // SAFETY: Caller guarantees `g_start + 16 <= planes[b].len()` and `dst` is 128 bytes.
    unsafe {
        let out = transpose_16_bit_groups_neon(ptrs, g_start, m55, m33, m0f);
        for (k, v) in out.into_iter().enumerate() {
            vst1q_u8(dst_ptr.add(k * 16), v);
        }
    }
}

/// NEON bit-plane transpose for `byte_dst.len() / 8` groups (8-byte output per group).
///
/// # Safety
/// Safe to call on any `aarch64` CPU (NEON is baseline).
#[cfg_attr(not(kani), target_feature(enable = "neon"))]
pub(crate) unsafe fn transpose_bit_plane_neon(planes: &[&[u8]; 8], byte_dst: &mut [u8]) {
    let n_groups = planes
        .iter()
        .map(|p| p.len())
        .fold(byte_dst.len() / 8, usize::min);
    let n_tiles = n_groups / 16;
    let ptrs: [*const u8; 8] = core::array::from_fn(|b| planes[b].as_ptr());
    let dst_ptr = byte_dst.as_mut_ptr();

    let m55 = vdupq_n_u8(0x55);
    let m33 = vdupq_n_u8(0x33);
    let m0f = vdupq_n_u8(0x0F);

    // SAFETY: `t * 16 + 16 <= n_groups <= planes[b].len()` and `t * 128 + 128 <= byte_dst.len()`.
    unsafe {
        for t in 0..n_tiles {
            let out = transpose_16_bit_groups_neon(ptrs, t * 16, m55, m33, m0f);
            let d = dst_ptr.add(t * 128);
            for (k, v) in out.into_iter().enumerate() {
                vst1q_u8(d.add(k * 16), v);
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

/// NEON tiled bit-unshuffle for fixed element widths `N in {2, 4, 8, 16}` reading from
/// `N` separate byte-plane slices (each `8 * n_groups` bytes).
///
/// # Safety
/// Caller must ensure each slice in `byte_planes` has length `>= 8 * n_groups` and
/// `dst.len() >= n_groups * 8 * N`.
#[cfg_attr(not(kani), target_feature(enable = "neon"))]
pub(crate) unsafe fn unbitshuffle_tiled_planes_neon<const N: usize>(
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
                transpose_bit_tile16_neon(&planes, g_start, plane_dst);
            }
        }
        let out_slice = &mut dst[tile_idx * 128 * N..(tile_idx + 1) * 128 * N];
        // SAFETY: `target_feature = "neon"` is enabled at compile time on `aarch64`
        // (and guaranteed by this `#[target_feature(enable = "neon")]` caller).
        unsafe {
            match N {
                2 => unshuffle_planes_2_neon(&tile[0], &tile[1], out_slice),
                4 => unshuffle_planes_4_neon(&tile[0], &tile[1], &tile[2], &tile[3], out_slice),
                8 => {
                    unshuffle_planes_8_neon(core::array::from_fn(|k| tile[k].as_slice()), out_slice)
                }
                16 => unshuffle_planes_16_neon(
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
