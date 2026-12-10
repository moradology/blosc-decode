//! Byte-shuffle and bit-shuffle inverse filters (Blosc `shuffle` / `bitshuffle`, numcodecs
//! `Shuffle` / `BitShuffle`).
//!
//! All code is safe Rust written so LLVM can auto-vectorize it (including on `wasm32`).

use alloc::vec::Vec;

use crate::Error;

/// Interleave two byte planes into `dst[..count * 2]`.
pub(crate) fn unshuffle_planes_2(p0: &[u8], p1: &[u8], dst: &mut [u8]) {
    let count = p0.len().min(p1.len()).min(dst.len() / 2);
    for (i, out) in dst[..count * 2].chunks_exact_mut(2).enumerate() {
        out[0] = p0[i];
        out[1] = p1[i];
    }
}

/// Interleave four byte planes into `dst[..count * 4]`.
pub(crate) fn unshuffle_planes_4(p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], dst: &mut [u8]) {
    let count = p0
        .len()
        .min(p1.len())
        .min(p2.len())
        .min(p3.len())
        .min(dst.len() / 4);
    for (i, out) in dst[..count * 4].chunks_exact_mut(4).enumerate() {
        out[0] = p0[i];
        out[1] = p1[i];
        out[2] = p2[i];
        out[3] = p3[i];
    }
}

/// Interleave eight byte planes into `dst[..count * 8]`, blocked 16 elements at a time
/// with 4-plane word packing to avoid 8-stream scalar gathers.
pub(crate) fn unshuffle_planes_8(planes: [&[u8]; 8], dst: &mut [u8]) {
    let count = planes
        .iter()
        .map(|p| p.len())
        .fold(dst.len() / 8, usize::min);
    let chunks: [&[[u8; 16]]; 8] = core::array::from_fn(|b| planes[b][..count].as_chunks::<16>().0);
    let (dst_blocks, dst_rem) = dst[..count * 8].as_chunks_mut::<128>();

    for (blk_idx, out_blk) in dst_blocks.iter_mut().enumerate() {
        let q0 = pack_4_planes_16(
            &chunks[0][blk_idx],
            &chunks[1][blk_idx],
            &chunks[2][blk_idx],
            &chunks[3][blk_idx],
        );
        let q1 = pack_4_planes_16(
            &chunks[4][blk_idx],
            &chunks[5][blk_idx],
            &chunks[6][blk_idx],
            &chunks[7][blk_idx],
        );
        for (i, slot) in out_blk.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let w = u64::from(q0[i]) | (u64::from(q1[i]) << 32);
            *slot = w.to_le_bytes();
        }
    }

    let done = dst_blocks.len() * 16;
    for (j, out) in dst_rem.chunks_exact_mut(8).enumerate() {
        let i = done + j;
        for b in 0..8 {
            out[b] = planes[b][i];
        }
    }
}

/// Interleave sixteen byte planes into `dst[..count * 16]` using 4-stream-at-a-time blocking.
pub(crate) fn unshuffle_planes_16(planes: [&[u8]; 16], dst: &mut [u8]) {
    let count = planes
        .iter()
        .map(|p| p.len())
        .fold(dst.len() / 16, usize::min);
    let chunks: [&[[u8; 16]]; 16] =
        core::array::from_fn(|b| planes[b][..count].as_chunks::<16>().0);
    let (dst_blocks, dst_rem) = dst[..count * 16].as_chunks_mut::<256>();

    for (blk_idx, out_blk) in dst_blocks.iter_mut().enumerate() {
        let q0 = pack_4_planes_16(
            &chunks[0][blk_idx],
            &chunks[1][blk_idx],
            &chunks[2][blk_idx],
            &chunks[3][blk_idx],
        );
        let q1 = pack_4_planes_16(
            &chunks[4][blk_idx],
            &chunks[5][blk_idx],
            &chunks[6][blk_idx],
            &chunks[7][blk_idx],
        );
        let q2 = pack_4_planes_16(
            &chunks[8][blk_idx],
            &chunks[9][blk_idx],
            &chunks[10][blk_idx],
            &chunks[11][blk_idx],
        );
        let q3 = pack_4_planes_16(
            &chunks[12][blk_idx],
            &chunks[13][blk_idx],
            &chunks[14][blk_idx],
            &chunks[15][blk_idx],
        );
        for (i, slot) in out_blk.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let w0 = u64::from(q0[i]) | (u64::from(q1[i]) << 32);
            let w1 = u64::from(q2[i]) | (u64::from(q3[i]) << 32);
            slot[0..8].copy_from_slice(&w0.to_le_bytes());
            slot[8..16].copy_from_slice(&w1.to_le_bytes());
        }
    }

    let done = dst_blocks.len() * 16;
    for (j, out) in dst_rem.chunks_exact_mut(16).enumerate() {
        let i = done + j;
        for b in 0..16 {
            out[b] = planes[b][i];
        }
    }
}

/// Byte-unshuffle (inverse of `numcodecs.Shuffle` and Blosc byte-shuffle) into a caller-supplied
/// destination buffer (resized to `src.len()`, reusing its existing allocation without zeroing
/// when `dst.len() >= src.len()`).
pub fn unshuffle_bytes_into(src: &[u8], dst: &mut Vec<u8>, elem_size: usize) -> Result<(), Error> {
    if elem_size == 0 {
        return Err(Error::InvalidArgument("elementsize must be >= 1"));
    }
    dst.resize(src.len(), 0);
    if elem_size == 1 || src.is_empty() {
        dst.copy_from_slice(src);
        return Ok(());
    }
    unshuffle_into(src, dst, elem_size);
    Ok(())
}

/// Byte-unshuffle (inverse of `numcodecs.Shuffle` and Blosc byte-shuffle).
pub fn unshuffle_bytes(src: &[u8], elem_size: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    unshuffle_bytes_into(src, &mut out, elem_size)?;
    Ok(out)
}

pub(crate) fn unshuffle_into(src: &[u8], dst: &mut [u8], elem_size: usize) {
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

#[inline(always)]
fn pack_4_planes_16(p0: &[u8; 16], p1: &[u8; 16], p2: &[u8; 16], p3: &[u8; 16]) -> [u32; 16] {
    core::array::from_fn(|i| u32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]))
}

/// Bit-unshuffle a buffer into a caller-supplied destination buffer (resized to `src.len()`,
/// reusing its existing allocation without zeroing when `dst.len() >= src.len()`), using `scratch`
/// for non-standard element widths (`elem_size` not in `{1, 2, 4, 8, 16}`).
///
/// Groups of 8 elements (`8 * elem_size` bytes) have their bits transposed across the 8 elements;
/// trailing elements `< 8` are byte-unshuffled, and any remaining bytes `< elem_size` are copied.
///
/// Blosc does not use the trailing-element rule: c-blosc stores a block whose element count is
/// not a multiple of 8 as-is. `decompress` therefore calls `unbitshuffle_into` only
/// for blocks with a multiple-of-8 element count and copies the others.
pub fn unbitshuffle_bytes_into(
    src: &[u8],
    dst: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
    elem_size: usize,
) -> Result<(), Error> {
    if elem_size == 0 {
        return Err(Error::InvalidArgument("elementsize must be >= 1"));
    }
    dst.resize(src.len(), 0);
    if src.is_empty() {
        return Ok(());
    }
    unbitshuffle_into(src, dst, elem_size, scratch);
    Ok(())
}

/// Bit-unshuffle a buffer whose bits were transposed across all of its elements.
pub fn unbitshuffle_bytes(src: &[u8], elem_size: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    unbitshuffle_bytes_into(src, &mut out, &mut Vec::new(), elem_size)?;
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
        let (dst_blocks, _) = dst.as_chunks_mut::<256>();
        for (blk_idx, out_blk) in dst_blocks.iter_mut().enumerate() {
            let p = |k: usize| -> &[u8; 16] { &tile[k].as_chunks::<16>().0[blk_idx] };
            let q0 = pack_4_planes_16(p(0), p(1), p(2), p(3));
            let q1 = pack_4_planes_16(p(4), p(5), p(6), p(7));
            let q2 = pack_4_planes_16(p(8), p(9), p(10), p(11));
            let q3 = pack_4_planes_16(p(12), p(13), p(14), p(15));
            for (i, slot) in out_blk.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let w0 = u64::from(q0[i]) | (u64::from(q1[i]) << 32);
                let w1 = u64::from(q2[i]) | (u64::from(q3[i]) << 32);
                slot[0..8].copy_from_slice(&w0.to_le_bytes());
                slot[8..16].copy_from_slice(&w1.to_le_bytes());
            }
        }
        return;
    }
    for (i, out) in dst.chunks_exact_mut(N).enumerate() {
        for k in 0..N {
            out[k] = tile[k][i];
        }
    }
}

/// `scratch` is working space for non-standard `elem_size` (not in `{1, 2, 4, 8, 16}`);
/// standard widths `{1, 2, 4, 8, 16}` run completely scratch-free in L1D-resident stack tiles.
pub(crate) fn unbitshuffle_into(
    src: &[u8],
    dst: &mut [u8],
    elem_size: usize,
    scratch: &mut Vec<u8>,
) {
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
                if scratch.len() < block_bytes {
                    scratch.resize(block_bytes, 0);
                }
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
        unshuffle_into(&src[tail.clone()], &mut dst[tail], elem_size);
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
        // Scratch-free widths: the empty scratch is never grown.
        unbitshuffle_into(src, dst, elem_size, &mut Vec::new());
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
        unshuffle_into(block_dst, block_src, elem_size);
        block_dst.copy_from_slice(block_src);
    }
    // Same tail handling as `unbitshuffle_into` (src past `block_bytes` is untouched).
    let n_elems = src.len() / elem_size;
    let rem_elems = n_elems - n_groups * 8;
    if rem_elems > 0 {
        let tail = block_bytes..block_bytes + rem_elems * elem_size;
        unshuffle_into(&src[tail.clone()], &mut dst[tail], elem_size);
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
    unshuffle_into(tmp, dst, elem_size);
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
    let plane_chunks: [&[[u8; 32]]; 8] = core::array::from_fn(|b| planes[b].as_chunks::<32>().0);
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
