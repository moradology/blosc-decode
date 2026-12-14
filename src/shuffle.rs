//! Byte-shuffle and bit-shuffle inverse filters (Blosc `shuffle` / `bitshuffle`, numcodecs
//! `Shuffle` / `BitShuffle`).
//!
//! All code is safe Rust written so LLVM can auto-vectorize it (including on `wasm32`).

use alloc::vec::Vec;

use crate::Error;

#[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
pub(crate) mod simd;
#[cfg(all(
    feature = "simd",
    any(
        all(
            target_arch = "aarch64",
            target_pointer_width = "64",
            target_feature = "neon"
        ),
        kani
    )
))]
pub(crate) mod simd_neon;
#[cfg(all(
    feature = "simd",
    any(all(target_arch = "wasm32", target_feature = "simd128"), kani)
))]
pub(crate) mod simd_wasm128;

/// Interleave two byte planes into `dst[..count * 2]`.
pub(crate) fn unshuffle_planes_2(p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
    if crate::has_avx2() {
        // SAFETY: `crate::has_avx2()` verified AVX2 support on this CPU.
        unsafe { simd::unshuffle_planes_2_avx2(p0, p1, dst) };
        return;
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time on `aarch64`.
        unsafe { simd_neon::unshuffle_planes_2_neon(p0, p1, dst) };
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    {
        // SAFETY: `simd128` is enabled at compile time on `wasm32`.
        unsafe { simd_wasm128::unshuffle_planes_2_wasm128(p0, p1, dst) };
    }
    #[cfg(not(all(
        not(kani),
        feature = "simd",
        any(
            all(
                target_arch = "aarch64",
                target_pointer_width = "64",
                target_feature = "neon"
            ),
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    )))]
    {
        let count = p0.len().min(p1.len()).min(dst.len() / 2);
        for (i, out) in dst[..count * 2].chunks_exact_mut(2).enumerate() {
            out[0] = p0[i];
            out[1] = p1[i];
        }
    }
}

/// Interleave two fixed-size byte tiles into a `u16` tile (LE byte order).
#[inline(always)]
fn pair_u8_to_u16<const T: usize>(p0: &[u8; T], p1: &[u8; T], out: &mut [u16; T]) {
    for i in 0..T {
        out[i] = u16::from_le_bytes([p0[i], p1[i]]);
    }
}

/// Interleave two fixed-size `u16` tiles into a `u32` tile (LE byte order).
#[inline(always)]
fn pair_u16_to_u32<const T: usize>(lo: &[u16; T], hi: &[u16; T], out: &mut [u32; T]) {
    for i in 0..T {
        out[i] = u32::from(lo[i]) | (u32::from(hi[i]) << 16);
    }
}

/// Interleave two fixed-size `u32` tiles into a `u64` tile (LE byte order).
#[cfg(not(all(
    not(kani),
    feature = "simd",
    any(
        all(
            target_arch = "aarch64",
            target_pointer_width = "64",
            target_feature = "neon"
        ),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
)))]
#[inline(always)]
fn pair_u32_to_u64<const T: usize>(lo: &[u32; T], hi: &[u32; T], out: &mut [u64; T]) {
    for i in 0..T {
        out[i] = u64::from(lo[i]) | (u64::from(hi[i]) << 32);
    }
}

/// Interleave four fixed-size byte tiles into a `u32` tile.
#[inline(always)]
fn pack_4_tile<const T: usize>(
    p0: &[u8; T],
    p1: &[u8; T],
    p2: &[u8; T],
    p3: &[u8; T],
    out: &mut [u32; T],
) {
    let mut lo = [0u16; T];
    let mut hi = [0u16; T];
    pair_u8_to_u16(p0, p1, &mut lo);
    pair_u8_to_u16(p2, p3, &mut hi);
    pair_u16_to_u32(&lo, &hi, out);
}

/// Interleave eight fixed-size byte tiles into a `u64` tile.
#[cfg(not(all(
    not(kani),
    feature = "simd",
    any(
        all(
            target_arch = "aarch64",
            target_pointer_width = "64",
            target_feature = "neon"
        ),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
)))]
#[inline(always)]
fn pack_8_tile<const T: usize>(planes: [&[u8; T]; 8], out: &mut [u64; T]) {
    let mut lo = [0u32; T];
    let mut hi = [0u32; T];
    pack_4_tile(planes[0], planes[1], planes[2], planes[3], &mut lo);
    pack_4_tile(planes[4], planes[5], planes[6], planes[7], &mut hi);
    pair_u32_to_u64(&lo, &hi, out);
}

/// Interleave four byte planes into `dst[..count * 4]` using two-stage 2-way interleaves
/// over L1-resident stack tiles so LLVM auto-vectorizes cleanly on SSE2, AVX2, NEON, and WASM.
pub(crate) fn unshuffle_planes_4(p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], dst: &mut [u8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
    if crate::has_avx2() {
        // SAFETY: `crate::has_avx2()` verified AVX2 support on this CPU.
        unsafe { simd::unshuffle_planes_4_avx2(p0, p1, p2, p3, dst) };
        return;
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time on `aarch64`.
        unsafe { simd_neon::unshuffle_planes_4_neon(p0, p1, p2, p3, dst) };
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    {
        // SAFETY: `simd128` is enabled at compile time on `wasm32`.
        unsafe { simd_wasm128::unshuffle_planes_4_wasm128(p0, p1, p2, p3, dst) };
    }
    #[cfg(not(all(
        not(kani),
        feature = "simd",
        any(
            all(
                target_arch = "aarch64",
                target_pointer_width = "64",
                target_feature = "neon"
            ),
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    )))]
    {
        const T: usize = 64;
        let count = p0
            .len()
            .min(p1.len())
            .min(p2.len())
            .min(p3.len())
            .min(dst.len() / 4);
        let c0 = p0[..count].as_chunks::<T>().0;
        let c1 = p1[..count].as_chunks::<T>().0;
        let c2 = p2[..count].as_chunks::<T>().0;
        let c3 = p3[..count].as_chunks::<T>().0;
        let (dst_tiles, dst_rem) = dst[..count * 4].as_chunks_mut::<{ T * 4 }>();
        let mut words = [0u32; T];

        for (idx, out_tile) in dst_tiles.iter_mut().enumerate() {
            pack_4_tile(&c0[idx], &c1[idx], &c2[idx], &c3[idx], &mut words);
            for (slot, &w) in out_tile.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
                *slot = w.to_le_bytes();
            }
        }

        let done = dst_tiles.len() * T;
        for (j, out) in dst_rem.chunks_exact_mut(4).enumerate() {
            let i = done + j;
            out[0] = p0[i];
            out[1] = p1[i];
            out[2] = p2[i];
            out[3] = p3[i];
        }
    }
}

/// Interleave eight byte planes into `dst[..count * 8]` via 4+4 plane pairing over L1 tiles.
pub(crate) fn unshuffle_planes_8(planes: [&[u8]; 8], dst: &mut [u8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
    if crate::has_avx2() {
        // SAFETY: `crate::has_avx2()` verified AVX2 support on this CPU.
        unsafe { simd::unshuffle_planes_8_avx2(planes, dst) };
        return;
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time on `aarch64`.
        unsafe { simd_neon::unshuffle_planes_8_neon(planes, dst) };
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    {
        // SAFETY: `simd128` is enabled at compile time on `wasm32`.
        unsafe { simd_wasm128::unshuffle_planes_8_wasm128(planes, dst) };
    }
    #[cfg(not(all(
        not(kani),
        feature = "simd",
        any(
            all(
                target_arch = "aarch64",
                target_pointer_width = "64",
                target_feature = "neon"
            ),
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    )))]
    {
        const T: usize = 64;
        let count = planes
            .iter()
            .map(|p| p.len())
            .fold(dst.len() / 8, usize::min);
        let chunks: [&[[u8; T]]; 8] =
            core::array::from_fn(|b| planes[b][..count].as_chunks::<T>().0);
        let (dst_tiles, dst_rem) = dst[..count * 8].as_chunks_mut::<{ T * 8 }>();
        let mut words = [0u64; T];

        for (idx, out_tile) in dst_tiles.iter_mut().enumerate() {
            pack_8_tile(core::array::from_fn(|b| &chunks[b][idx]), &mut words);
            for (slot, &w) in out_tile.as_chunks_mut::<8>().0.iter_mut().zip(words.iter()) {
                *slot = w.to_le_bytes();
            }
        }

        let done = dst_tiles.len() * T;
        for (j, out) in dst_rem.chunks_exact_mut(8).enumerate() {
            let i = done + j;
            for b in 0..8 {
                out[b] = planes[b][i];
            }
        }
    }
}

/// Interleave 16 byte planes into `dst[..count * 16]` via 8+8 plane pairing over L1 tiles.
pub(crate) fn unshuffle_planes_16(planes: [&[u8]; 16], dst: &mut [u8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
    if crate::has_avx2() {
        // SAFETY: `crate::has_avx2()` verified AVX2 support on this CPU.
        unsafe { simd::unshuffle_planes_16_avx2(planes, dst) };
        return;
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time on `aarch64`.
        unsafe { simd_neon::unshuffle_planes_16_neon(planes, dst) };
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    {
        // SAFETY: `simd128` is enabled at compile time on `wasm32`.
        unsafe { simd_wasm128::unshuffle_planes_16_wasm128(planes, dst) };
    }
    #[cfg(not(all(
        not(kani),
        feature = "simd",
        any(
            all(
                target_arch = "aarch64",
                target_pointer_width = "64",
                target_feature = "neon"
            ),
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    )))]
    {
        const T: usize = 64;
        let count = planes
            .iter()
            .map(|p| p.len())
            .fold(dst.len() / 16, usize::min);
        let chunks: [&[[u8; T]]; 16] =
            core::array::from_fn(|b| planes[b][..count].as_chunks::<T>().0);
        let (dst_tiles, dst_rem) = dst[..count * 16].as_chunks_mut::<{ T * 16 }>();
        let mut lo = [0u64; T];
        let mut hi = [0u64; T];

        for (idx, out_tile) in dst_tiles.iter_mut().enumerate() {
            pack_8_tile(core::array::from_fn(|b| &chunks[b][idx]), &mut lo);
            pack_8_tile(core::array::from_fn(|b| &chunks[b + 8][idx]), &mut hi);
            for (slot, (&l, &h)) in out_tile
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(lo.iter().zip(hi.iter()))
            {
                *slot = (u128::from(l) | (u128::from(h) << 64)).to_le_bytes();
            }
        }

        let done = dst_tiles.len() * T;
        for (j, out) in dst_rem.chunks_exact_mut(16).enumerate() {
            let i = done + j;
            for b in 0..16 {
                out[b] = planes[b][i];
            }
        }
    }
}

/// Byte-unshuffle (inverse of `numcodecs.Shuffle` and Blosc byte-shuffle) directly into a
/// caller-supplied slice `dst[..src.len()]` with zero heap allocations and no redundant zero-fill.
///
/// Any trailing bytes of `dst` past `src.len()` are left untouched.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] if `elem_size == 0` and [`Error::OutputTooSmall`] if
/// `dst.len() < src.len()`.
///
/// ```
/// use blosc_decode::shuffle::unshuffle_into;
/// let shuffled = [1u8, 3, 2, 4]; // two 2-byte elements: [1, 2] and [3, 4]
/// let mut out = [0u8; 4];
/// unshuffle_into(&shuffled, &mut out, 2)?;
/// assert_eq!(out, [1, 2, 3, 4]);
/// # Ok::<(), blosc_decode::Error>(())
/// ```
pub fn unshuffle_into(src: &[u8], dst: &mut [u8], elem_size: usize) -> Result<(), Error> {
    if elem_size == 0 {
        return Err(Error::InvalidArgument("elementsize must be >= 1"));
    }
    let Some(dst) = dst.get_mut(..src.len()) else {
        return Err(Error::OutputTooSmall {
            needed: src.len(),
            got: dst.len(),
        });
    };
    if elem_size == 1 || src.is_empty() {
        dst.copy_from_slice(src);
        return Ok(());
    }
    unshuffle_slice(src, dst, elem_size);
    Ok(())
}

/// Byte-unshuffle (inverse of `numcodecs.Shuffle` and Blosc byte-shuffle) into a caller-supplied
/// `Vec<u8>` (resized to `src.len()`, reusing its existing allocation without zeroing when
/// `dst.len() >= src.len()`).
///
/// When writing into a pre-sized slice, stack array, or slab sub-slice, prefer [`unshuffle_into`]
/// to avoid `Vec` resizing altogether.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] if `elem_size == 0`.
///
/// ```
/// use blosc_decode::shuffle::unshuffle_bytes_into;
/// let mut out = Vec::new();
/// unshuffle_bytes_into(&[1, 3, 2, 4], &mut out, 2)?;
/// assert_eq!(out, [1, 2, 3, 4]);
/// # Ok::<(), blosc_decode::Error>(())
/// ```
pub fn unshuffle_bytes_into(src: &[u8], dst: &mut Vec<u8>, elem_size: usize) -> Result<(), Error> {
    if elem_size == 0 {
        return Err(Error::InvalidArgument("elementsize must be >= 1"));
    }
    if elem_size == 1 || src.is_empty() {
        dst.clear();
        dst.extend_from_slice(src);
        return Ok(());
    }
    dst.resize(src.len(), 0);
    unshuffle_slice(src, dst, elem_size);
    Ok(())
}

/// Byte-unshuffle (inverse of `numcodecs.Shuffle` and Blosc byte-shuffle) into a new `Vec<u8>`.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] if `elem_size == 0`.
///
/// ```
/// use blosc_decode::shuffle::unshuffle_bytes;
/// let out = unshuffle_bytes(&[1, 3, 2, 4], 2)?;
/// assert_eq!(out, [1, 2, 3, 4]);
/// # Ok::<(), blosc_decode::Error>(())
/// ```
pub fn unshuffle_bytes(src: &[u8], elem_size: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    unshuffle_bytes_into(src, &mut out, elem_size)?;
    Ok(out)
}

/// Unshuffle element sizes that are multiples of 4 by interleaving four byte planes at a time
/// through [`pack_4_tile`], writing each packed `u32` into its 4-byte lane of every element.
fn unshuffle_planes_multiple_of_4(src: &[u8], dst: &mut [u8], count: usize, elem_size: usize) {
    const T: usize = 64;
    let full = count / T * T;
    let mut words = [0u32; T];

    for g in 0..elem_size / 4 {
        let plane = |b: usize| &src[(4 * g + b) * count..(4 * g + b + 1) * count];
        let (p0, p1, p2, p3) = (plane(0), plane(1), plane(2), plane(3));
        let (c0, c1, c2, c3) = (
            p0.as_chunks::<T>().0,
            p1.as_chunks::<T>().0,
            p2.as_chunks::<T>().0,
            p3.as_chunks::<T>().0,
        );
        for (t, (((a, b), c), d)) in c0.iter().zip(c1).zip(c2).zip(c3).enumerate() {
            pack_4_tile(a, b, c, d, &mut words);
            let base = t * T;
            for (j, &w) in words.iter().enumerate() {
                let o = (base + j) * elem_size + 4 * g;
                dst[o..o + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        for i in full..count {
            let o = i * elem_size + 4 * g;
            dst[o] = p0[i];
            dst[o + 1] = p1[i];
            dst[o + 2] = p2[i];
            dst[o + 3] = p3[i];
        }
    }
}

pub(crate) fn unshuffle_slice(src: &[u8], dst: &mut [u8], elem_size: usize) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(elem_size >= 1);

    let count = src.len() / elem_size;
    match elem_size {
        2 => unshuffle_planes_2(&src[..count], &src[count..2 * count], dst),
        4 => unshuffle_planes_4(
            &src[..count],
            &src[count..2 * count],
            &src[2 * count..3 * count],
            &src[3 * count..4 * count],
            dst,
        ),
        8 => unshuffle_planes_8(
            core::array::from_fn(|b| &src[b * count..(b + 1) * count]),
            dst,
        ),
        16 => unshuffle_planes_16(
            core::array::from_fn(|b| &src[b * count..(b + 1) * count]),
            dst,
        ),
        _ if elem_size.is_multiple_of(4) => {
            unshuffle_planes_multiple_of_4(src, dst, count, elem_size)
        }
        _ => {
            for i in 0..count {
                for b in 0..elem_size {
                    dst[i * elem_size + b] = src[b * count + i];
                }
            }
        }
    }
    let tail = count * elem_size;
    if tail < src.len() {
        dst[tail..].copy_from_slice(&src[tail..]);
    }
}

/// Scratch length in bytes required by [`unbitshuffle_into`] for an input of `len` bytes and
/// element size `elem_size`.
///
/// Returns `0` for standard element widths (`1`, `2`, `4`, `8`, `16`) and whenever fewer than 8
/// elements fit in `len`, since those paths run completely scratch-free in L1-resident stack tiles.
#[inline]
pub const fn unbitshuffle_scratch_len(len: usize, elem_size: usize) -> usize {
    if elem_size == 0 || matches!(elem_size, 1 | 2 | 4 | 8 | 16) {
        return 0;
    }
    (len / elem_size / 8) * 8 * elem_size
}

/// Bit-unshuffle a buffer directly into a caller-supplied slice `dst[..src.len()]` with zero heap
/// allocations and no redundant zero-fill, using `scratch` for non-standard element widths
/// (`elem_size` not in `{1, 2, 4, 8, 16}`).
///
/// Standard widths (`1`, `2`, `4`, `8`, `16`) run completely scratch-free, so callers may pass
/// `&mut []` for `scratch`. For other widths, size `scratch` with
/// [`unbitshuffle_scratch_len`]`(src.len(), elem_size)`. Any trailing bytes of `dst` past
/// `src.len()` are left untouched.
///
/// Groups of 8 elements (`8 * elem_size` bytes) have their bits transposed across the 8 elements;
/// trailing elements `< 8` are byte-unshuffled, and any remaining bytes `< elem_size` are copied.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] if `elem_size == 0`, [`Error::OutputTooSmall`] if
/// `dst.len() < src.len()`, and [`Error::ScratchTooSmall`] if `scratch.len()` is smaller than
/// [`unbitshuffle_scratch_len`]`(src.len(), elem_size)`.
///
/// ```
/// use blosc_decode::shuffle::unbitshuffle_into;
/// // 8 single-byte elements whose bit 0 is set and bits 1..7 are clear.
/// let bitshuffled = [0xFFu8, 0, 0, 0, 0, 0, 0, 0];
/// let mut out = [0u8; 8];
/// unbitshuffle_into(&bitshuffled, &mut out, 1, &mut [])?;
/// assert_eq!(out, [0x01; 8]);
/// # Ok::<(), blosc_decode::Error>(())
/// ```
pub fn unbitshuffle_into(
    src: &[u8],
    dst: &mut [u8],
    elem_size: usize,
    scratch: &mut [u8],
) -> Result<(), Error> {
    if elem_size == 0 {
        return Err(Error::InvalidArgument("elementsize must be >= 1"));
    }
    let Some(dst) = dst.get_mut(..src.len()) else {
        return Err(Error::OutputTooSmall {
            needed: src.len(),
            got: dst.len(),
        });
    };
    let needed_scratch = unbitshuffle_scratch_len(src.len(), elem_size);
    let Some(scratch) = scratch.get_mut(..needed_scratch) else {
        return Err(Error::ScratchTooSmall {
            needed: needed_scratch,
            got: scratch.len(),
        });
    };
    if src.is_empty() {
        return Ok(());
    }
    unbitshuffle_slice(src, dst, elem_size, scratch);
    Ok(())
}

/// Bit-unshuffle a buffer into a caller-supplied `Vec<u8>` (resized to `src.len()`, reusing its
/// existing allocation without zeroing when `dst.len() >= src.len()`), using `scratch` for
/// non-standard element widths (`elem_size` not in `{1, 2, 4, 8, 16}`).
///
/// Groups of 8 elements (`8 * elem_size` bytes) have their bits transposed across the 8 elements;
/// trailing elements `< 8` are byte-unshuffled, and any remaining bytes `< elem_size` are copied.
///
/// Blosc does not use the trailing-element rule: c-blosc stores a block whose element count is
/// not a multiple of 8 as-is. `decompress` therefore bit-unshuffles only blocks with a
/// multiple-of-8 element count and copies the others.
///
/// When writing into a pre-sized slice, stack array, or slab sub-slice, prefer
/// [`unbitshuffle_into`] to avoid `Vec` resizing altogether.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] if `elem_size == 0`.
///
/// ```
/// use blosc_decode::shuffle::unbitshuffle_bytes_into;
/// let mut out = Vec::new();
/// let mut scratch = Vec::new();
/// unbitshuffle_bytes_into(&[0xFF, 0, 0, 0, 0, 0, 0, 0], &mut out, 1, &mut scratch)?;
/// assert_eq!(out, [0x01; 8]);
/// # Ok::<(), blosc_decode::Error>(())
/// ```
pub fn unbitshuffle_bytes_into(
    src: &[u8],
    dst: &mut Vec<u8>,
    elem_size: usize,
    scratch: &mut Vec<u8>,
) -> Result<(), Error> {
    if elem_size == 0 {
        return Err(Error::InvalidArgument("elementsize must be >= 1"));
    }
    if src.is_empty() {
        dst.clear();
        return Ok(());
    }
    let needed_scratch = unbitshuffle_scratch_len(src.len(), elem_size);
    if scratch.len() < needed_scratch {
        scratch.resize(needed_scratch, 0);
    }
    dst.resize(src.len(), 0);
    unbitshuffle_slice(src, dst, elem_size, &mut scratch[..needed_scratch]);
    Ok(())
}

/// Bit-unshuffle a buffer whose bits were transposed across all of its elements into a new
/// `Vec<u8>`.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] if `elem_size == 0`.
///
/// ```
/// use blosc_decode::shuffle::unbitshuffle_bytes;
/// let out = unbitshuffle_bytes(&[0xFF, 0, 0, 0, 0, 0, 0, 0], 1)?;
/// assert_eq!(out, [0x01; 8]);
/// # Ok::<(), blosc_decode::Error>(())
/// ```
pub fn unbitshuffle_bytes(src: &[u8], elem_size: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    unbitshuffle_bytes_into(src, &mut out, elem_size, &mut Vec::new())?;
    Ok(out)
}

/// Stack-tiled allocation-free `unbitshuffle` for fixed element widths `N in {2, 4, 8, 16}`
/// reading directly from `N` separate byte-plane slices (each `8 * n_groups` bytes), so split
/// blocks with verbatim streams can skip copying those streams into `block_scratch`.
pub(crate) fn unbitshuffle_tiled_planes<const N: usize>(
    byte_planes: [&[u8]; N],
    dst: &mut [u8],
    n_groups: usize,
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
    if matches!(N, 2 | 4 | 8 | 16) && crate::has_avx2() {
        assert!(byte_planes.iter().all(|p| n_groups <= p.len() / 8));
        assert!(n_groups <= dst.len() / N / 8);
        // SAFETY: `crate::has_avx2()` verified AVX2 support on this CPU, `N` is non-zero
        // (`2 | 4 | 8 | 16`), and the assertions above guarantee each plane has `>= 8 * n_groups`
        // bytes and `dst.len() >= n_groups * 8 * N` without overflow.
        unsafe { simd::unbitshuffle_tiled_planes_avx2::<N>(byte_planes, dst, n_groups) };
        return;
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ))]
    if matches!(N, 2 | 4 | 8 | 16) {
        assert!(byte_planes.iter().all(|p| n_groups <= p.len() / 8));
        assert!(n_groups <= dst.len() / N / 8);
        // SAFETY: `target_feature = "neon"` is enabled at compile time on `aarch64`, `N` is
        // non-zero (`2 | 4 | 8 | 16`), and the assertions above guarantee each plane has
        // `>= 8 * n_groups` bytes and `dst.len() >= n_groups * 8 * N` without overflow.
        unsafe { simd_neon::unbitshuffle_tiled_planes_neon::<N>(byte_planes, dst, n_groups) };
        return;
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    if matches!(N, 2 | 4 | 8 | 16) {
        assert!(byte_planes.iter().all(|p| n_groups <= p.len() / 8));
        assert!(n_groups <= dst.len() / N / 8);
        // SAFETY: `simd128` is enabled at compile time on `wasm32`, `N` is non-zero
        // (`2 | 4 | 8 | 16`), and the assertions above guarantee each plane has `>= 8 * n_groups`
        // bytes and `dst.len() >= n_groups * 8 * N` without overflow.
        unsafe { simd_wasm128::unbitshuffle_tiled_planes_wasm128::<N>(byte_planes, dst, n_groups) };
        return;
    }
    let mut tile = [[0u8; 256]; N];
    let all_bit_planes: [[&[u8]; 8]; N] =
        core::array::from_fn(|k| bit_planes(byte_planes[k], n_groups));
    let plane_chunks: [[&[[u8; 32]]; 8]; N] = core::array::from_fn(|k| {
        core::array::from_fn(|b| all_bit_planes[k][b].as_chunks::<32>().0)
    });
    let n_tiles = n_groups / 32;

    for tile_idx in 0..n_tiles {
        for (k, plane_dst) in tile.iter_mut().enumerate() {
            let rows: [&[u8; 32]; 8] = core::array::from_fn(|b| &plane_chunks[k][b][tile_idx]);
            transpose_bit_rows32(rows, plane_dst);
        }
        let out_slice = &mut dst[tile_idx * 256 * N..(tile_idx + 1) * 256 * N];
        unshuffle_tile256::<N>(&tile, out_slice);
    }

    let done_groups = n_tiles * 32;
    let rem_groups = n_groups - done_groups;
    if rem_groups > 0 {
        let rem_bytes_per_plane = rem_groups * 8;
        for (k, plane_dst) in tile.iter_mut().enumerate() {
            let planes = &all_bit_planes[k];
            for (i, group) in plane_dst[..rem_bytes_per_plane]
                .chunks_exact_mut(8)
                .enumerate()
            {
                group.copy_from_slice(&transpose_bit_group(planes, done_groups + i));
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

/// Stack-tiled single-allocation-free `unbitshuffle` for fixed element widths `N in {2, 4, 8, 16}`:
/// processes 32 groups (256 elements = `256 * N` bytes <= 4 KiB) per L1D-resident stack tile,
/// running the auto-vectorized 32-group SWAR transpose into the tile and immediately byte-unshuffling
/// into `dst`. Eliminates the 256 KiB–4 MiB `bit_scratch` heap allocation and second memory pass.
fn unbitshuffle_tiled<const N: usize>(src: &[u8], dst: &mut [u8], n_groups: usize) {
    let byte_planes: [&[u8]; N] =
        core::array::from_fn(|k| &src[k * 8 * n_groups..(k + 1) * 8 * n_groups]);
    unbitshuffle_tiled_planes(byte_planes, dst, n_groups);
}

#[inline(always)]
fn unshuffle_tile256<const N: usize>(tile: &[[u8; 256]; N], dst: &mut [u8]) {
    if N == 2 {
        unshuffle_planes_2(&tile[0], &tile[1], dst);
        return;
    }
    if N == 4 {
        unshuffle_planes_4(&tile[0], &tile[1], &tile[2], &tile[3], dst);
        return;
    }
    if N == 8 {
        unshuffle_planes_8(core::array::from_fn(|k| tile[k].as_slice()), dst);
        return;
    }
    if N == 16 {
        unshuffle_planes_16(core::array::from_fn(|k| tile[k].as_slice()), dst);
        return;
    }
    for (i, out) in dst.chunks_exact_mut(N).enumerate() {
        for k in 0..N {
            out[k] = tile[k][i];
        }
    }
}

/// `scratch` is working space for non-standard `elem_size` (not in `{1, 2, 4, 8, 16}`),
/// sized to at least `unbitshuffle_scratch_len(src.len(), elem_size)`; standard widths
/// `{1, 2, 4, 8, 16}` run completely scratch-free in L1D-resident stack tiles.
pub(crate) fn unbitshuffle_slice(src: &[u8], dst: &mut [u8], elem_size: usize, scratch: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(elem_size >= 1);

    let n_elems = src.len() / elem_size;
    let n_groups = n_elems / 8;
    let block_elems = n_groups * 8;
    let block_bytes = block_elems * elem_size;

    if n_groups > 0 {
        let block_src = &src[..block_bytes];
        let block_dst = &mut dst[..block_bytes];
        match elem_size {
            1 => {
                let planes = bit_planes(block_src, n_groups);
                transpose_bit_plane_batch32(&planes, block_dst);
            }
            2 => unbitshuffle_tiled::<2>(block_src, block_dst, n_groups),
            4 => unbitshuffle_tiled::<4>(block_src, block_dst, n_groups),
            8 => unbitshuffle_tiled::<8>(block_src, block_dst, n_groups),
            16 => unbitshuffle_tiled::<16>(block_src, block_dst, n_groups),
            _ => {
                debug_assert!(scratch.len() >= block_bytes);
                let planes = &mut scratch[..block_bytes];
                unbitshuffle_aligned(block_src, block_dst, planes, elem_size, n_groups);
            }
        }
    }

    // Trailing elements (< 8) are byte-unshuffled (standalone `bitshuffle` codec only; see above).
    let rem_elems = n_elems - block_elems;
    if rem_elems > 0 {
        let rem_bytes = rem_elems * elem_size;
        let tail = block_bytes..block_bytes + rem_bytes;
        unshuffle_slice(&src[tail.clone()], &mut dst[tail], elem_size);
    }

    // Any leftover bytes (< elem_size) are copied verbatim.
    let covered = n_elems * elem_size;
    if covered < src.len() {
        dst[covered..].copy_from_slice(&src[covered..]);
    }
}

/// Bit-unshuffle `src` into `dst` using `src` itself as the working buffer (its contents are
/// clobbered), so non-standard element widths need no extra block-sized scratch allocation.
pub(crate) fn unbitshuffle_in_place_src(src: &mut [u8], dst: &mut [u8], elem_size: usize) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(elem_size >= 1);
    if matches!(elem_size, 1 | 2 | 4 | 8 | 16) {
        // Scratch-free widths: empty scratch is never touched.
        unbitshuffle_slice(src, dst, elem_size, &mut []);
        return;
    }
    let n_groups = src.len() / elem_size / 8;
    let block_bytes = n_groups * 8 * elem_size;
    if n_groups > 0 {
        // Bit-transpose `src -> dst` (leaves byte-shuffled data in `dst`), byte-unshuffle
        // `dst -> src`, then copy the result back into `dst`.
        let (block_src, block_dst) = (&mut src[..block_bytes], &mut dst[..block_bytes]);
        for (byte_planes, byte_dst) in block_src
            .chunks_exact(8 * n_groups)
            .zip(block_dst.chunks_exact_mut(8 * n_groups))
        {
            let planes = bit_planes(byte_planes, n_groups);
            transpose_bit_plane_batch32(&planes, byte_dst);
        }
        unshuffle_slice(block_dst, block_src, elem_size);
        block_dst.copy_from_slice(block_src);
    }
    // Same tail handling as `unbitshuffle_slice` (src past `block_bytes` is untouched).
    let n_elems = src.len() / elem_size;
    let rem_elems = n_elems - n_groups * 8;
    if rem_elems > 0 {
        let tail = block_bytes..block_bytes + rem_elems * elem_size;
        unshuffle_slice(&src[tail.clone()], &mut dst[tail], elem_size);
    }
    let covered = n_elems * elem_size;
    if covered < src.len() {
        dst[covered..].copy_from_slice(&src[covered..]);
    }
}

/// Undo the bit transposition into `tmp` (which leaves byte-shuffled data), then byte-unshuffle
/// `tmp` into `dst`.
fn unbitshuffle_aligned(
    src: &[u8],
    dst: &mut [u8],
    tmp: &mut [u8],
    elem_size: usize,
    n_groups: usize,
) {
    for (byte_planes, byte_dst) in src
        .chunks_exact(8 * n_groups)
        .zip(tmp.chunks_exact_mut(8 * n_groups))
    {
        let planes = bit_planes(byte_planes, n_groups);
        transpose_bit_plane_batch32(&planes, byte_dst);
    }
    unshuffle_slice(tmp, dst, elem_size);
}

fn bit_planes(src: &[u8], n_groups: usize) -> [&[u8]; 8] {
    core::array::from_fn(|bit| &src[bit * n_groups..][..n_groups])
}

#[inline(always)]
fn transpose_bit_group_rows(rows: [u8; 8]) -> [u8; 8] {
    let mut x = u64::from_le_bytes(rows);
    let mut t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    (x ^ t ^ (t << 28)).to_le_bytes()
}

/// Transpose 32 consecutive 8×8 bit groups (256 bytes) using a 3-stage bit-butterfly
/// across 32-byte contiguous rows so LLVM auto-vectorizes all loads, bitwise ops, and
/// lane interleaves into NEON/AVX2/WASM128 SIMD instructions with zero scalar gathers.
#[inline(always)]
fn transpose_bit_rows32(rows: [&[u8; 32]; 8], dst: &mut [u8; 256]) {
    let mut p = [[0u8; 32]; 8];
    for pair in 0..4 {
        let a = rows[pair * 2];
        let b = rows[pair * 2 + 1];
        for i in 0..32 {
            p[pair * 2][i] = (a[i] & 0x55) | ((b[i] & 0x55) << 1);
            p[pair * 2 + 1][i] = ((a[i] & 0xAA) >> 1) | (b[i] & 0xAA);
        }
    }

    let mut q = [[0u8; 32]; 8];
    for (x, y) in [(0, 2), (1, 3), (4, 6), (5, 7)] {
        for i in 0..32 {
            let a = p[x][i];
            let b = p[y][i];
            q[x][i] = (a & 0x33) | ((b & 0x33) << 2);
            q[y][i] = ((a & 0xCC) >> 2) | (b & 0xCC);
        }
    }

    let mut e = [[0u8; 32]; 8];
    for (x, y) in [(0, 4), (1, 5), (2, 6), (3, 7)] {
        for i in 0..32 {
            let a = q[x][i];
            let b = q[y][i];
            e[x][i] = (a & 0x0F) | ((b & 0x0F) << 4);
            e[y][i] = ((a & 0xF0) >> 4) | (b & 0xF0);
        }
    }

    for (g, group) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        *group = [
            e[0][g], e[1][g], e[2][g], e[3][g], e[4][g], e[5][g], e[6][g], e[7][g],
        ];
    }
}

/// Transpose 32 consecutive 8×8 bit groups (256 bytes) per iteration using fixed-size chunks
/// so bounds checks are hoisted once per 256 bytes and LLVM auto-vectorizes the bit-butterfly
/// into AVX2/NEON/WASM128 instructions in 100% safe Rust.
#[inline(never)]
fn transpose_bit_plane_batch32(planes: &[&[u8]; 8], byte_dst: &mut [u8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
    if crate::has_avx2() {
        // SAFETY: `crate::has_avx2()` verified AVX2 support on this CPU.
        unsafe { simd::transpose_bit_plane_avx2(planes, byte_dst) };
        return;
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time on `aarch64`.
        unsafe { simd_neon::transpose_bit_plane_neon(planes, byte_dst) };
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    {
        // SAFETY: `simd128` is enabled at compile time on `wasm32`.
        unsafe { simd_wasm128::transpose_bit_plane_wasm128(planes, byte_dst) };
    }
    #[cfg(not(all(
        not(kani),
        feature = "simd",
        any(
            all(
                target_arch = "aarch64",
                target_pointer_width = "64",
                target_feature = "neon"
            ),
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    )))]
    {
        let plane_chunks: [&[[u8; 32]]; 8] =
            core::array::from_fn(|b| planes[b].as_chunks::<32>().0);
        let (dst_tiles, dst_rem) = byte_dst.as_chunks_mut::<256>();

        for (tile_idx, tile) in dst_tiles.iter_mut().enumerate() {
            let rows: [&[u8; 32]; 8] = core::array::from_fn(|b| &plane_chunks[b][tile_idx]);
            transpose_bit_rows32(rows, tile);
        }

        let done = dst_tiles.len() * 32;
        for (i, group) in dst_rem.chunks_exact_mut(8).enumerate() {
            group.copy_from_slice(&transpose_bit_group(planes, done + i));
        }
    }
}

#[inline]
fn transpose_bit_group(planes: &[&[u8]; 8], g: usize) -> [u8; 8] {
    transpose_bit_group_rows([
        planes[0][g],
        planes[1][g],
        planes[2][g],
        planes[3][g],
        planes[4][g],
        planes[5][g],
        planes[6][g],
        planes[7][g],
    ])
}

#[cfg(test)]
mod tests;
