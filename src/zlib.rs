//! Pure-Rust, zero-allocation, one-shot RFC 1950 (zlib) + RFC 1951 (DEFLATE) decoder.
//!
//! [`decompress_into`] decodes a complete zlib stream into a caller-provided buffer using a
//! reusable [`ZlibScratch`] workspace (~14 KiB of Huffman tables that fit in L1d, no heap
//! allocation at all), so it suits any container that stores zlib streams with a known
//! decoded size (Blosc, Zarr `zlib` chunks, TIFF deflate tiles, ...). [`adler32`] exposes
//! the RFC 1950 checksum.
//!
//! Default builds are 100% `#![forbid(unsafe_code)]`; enabling `--features simd` on `x86_64`
//! adds runtime-dispatched AVX2 Adler-32 and an AVX2+BMI2 DEFLATE fastloop.
//!
//! ```
//! use blosc_decode::zlib::{ZlibScratch, adler32, decompress_into};
//! // zlib stream holding one stored (uncompressed) DEFLATE block with "abc".
//! let mut stream = vec![0x78, 0x01, 0x01, 0x03, 0x00, 0xFC, 0xFF, b'a', b'b', b'c'];
//! stream.extend_from_slice(&adler32(b"abc").to_be_bytes());
//!
//! let mut scratch = ZlibScratch::new();
//! let mut out = [0u8; 16];
//! let n = decompress_into(&stream, &mut out, &mut scratch)?;
//! assert_eq!(&out[..n], b"abc");
//! # Ok::<(), blosc_decode::zlib::Error>(())
//! ```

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

#[cfg(test)]
mod tests;

/// Ensure `ZlibScratch` stays well within `blosc::ZLIB_WORKSPACE_BYTES` (64 KiB).
const _: () = assert!(core::mem::size_of::<ZlibScratch>() <= 64 * 1024);

/// Why [`decompress_into`] rejected a zlib stream.
///
/// The contents of the destination buffer are unspecified after an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// The destination buffer is too small for the decoded payload.
    OutputTooSmall,
    /// Truncated input, or a malformed zlib header, DEFLATE bitstream, Huffman table or
    /// distance, or bytes between the end of the DEFLATE data and the Adler-32 trailer.
    Malformed,
    /// The stream sets `FDICT` (requires a preset dictionary, which is unsupported).
    UnsupportedDictionary,
    /// The RFC 1950 Adler-32 trailer does not match the decoded output.
    BadChecksum,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::OutputTooSmall => "zlib output buffer too small",
            Self::Malformed => "malformed or truncated zlib stream",
            Self::UnsupportedDictionary => "zlib stream requires an unsupported preset dictionary",
            Self::BadChecksum => "zlib Adler-32 checksum mismatch",
        })
    }
}

impl core::error::Error for Error {}

// Huffman table dimensions: 11-bit litlen root (8 KiB) + 9-bit offset root (2 KiB)
// keeps table rebuilds fast via sequential doubling while staying hot in L1d.
const PRECODE_TABLEBITS: usize = 7;
const PRECODE_TABLE_SIZE: usize = 1 << PRECODE_TABLEBITS; // 128

pub(super) const LITLEN_TABLEBITS: usize = 11;
pub(super) const LITLEN_TABLEMASK: usize = (1 << LITLEN_TABLEBITS) - 1;
/// 2048 root + 512 subtable entries (libdeflate ENOUGH for 11-bit root, 288 syms, max 15 bits is 2342).
pub(super) const LITLEN_TABLE_SIZE: usize = (1 << LITLEN_TABLEBITS) + 512; // 2560

pub(super) const OFFSET_TABLEBITS: usize = 9;
pub(super) const OFFSET_TABLEMASK: usize = (1 << OFFSET_TABLEBITS) - 1;
/// 512 root + 256 subtable entries (libdeflate ENOUGH for 9-bit root, 32 syms, max 15 bits is 658).
pub(super) const OFFSET_TABLE_SIZE: usize = (1 << OFFSET_TABLEBITS) + 256; // 768

// Packed `u32` entry flags for `litlen_table`:
// - Literal (1-sym): HUFFDEC_LITERAL | (1 << 24) | (lit0 << 8) | cw_len
// - Literal (2-sym): HUFFDEC_LITERAL | (2 << 24) | (lit1 << 16) | (lit0 << 8) | (len0 + len1)
// - Length:          (cw_len << 25) | (len_base << 16) | (extra_mask << 8) | (cw_len + extra)
//                    (cw_len in 1..=11, len_base in 3..=258, extra_mask in 0..=31, total_bits in 1..=16)
// - EOB:      HUFFDEC_EXCEPTIONAL | cw_len                      (cw_len >= 1)
// - Invalid:  HUFFDEC_EXCEPTIONAL                               (cw_len == 0)
// - Subtable: HUFFDEC_EXCEPTIONAL | HUFFDEC_SUBTABLE_POINTER
//             | (sub_start << 16) | (sub_bits << 8) | LITLEN_TABLEBITS
pub(super) const HUFFDEC_LITERAL: u32 = 0x8000_0000;
pub(super) const HUFFDEC_EXCEPTIONAL: u32 = 0x4000_0000;
pub(super) const HUFFDEC_SUBTABLE_POINTER: u32 = 0x2000_0000;

// Packed `u32` entry flags for `offset_table`:
// - Direct:   (dist_base << 16) | (extra << 12) | (cw_len << 8) | (cw_len + extra)
//             (dist_base in 1..=24577 < 32768, extra in 0..=13, cw_len in 1..=9, total in 1..=22)
// - Invalid:  0                                                 (dist_base == 0 -> rejected)
// - Subtable: OFFSET_SUBTABLE_POINTER | (sub_start << 16) | (sub_bits << 8) | OFFSET_TABLEBITS
pub(crate) const OFFSET_SUBTABLE_POINTER: u32 = 0x8000_0000;

/// Bitmasks `(1 << n) - 1` for `n = 0..=15` (avoids variable `shl` in offset extra-bit extraction).
const EXTRA_MASK: [usize; 16] = [
    0x0000, 0x0001, 0x0003, 0x0007, 0x000F, 0x001F, 0x003F, 0x007F, 0x00FF, 0x01FF, 0x03FF, 0x07FF,
    0x0FFF, 0x1FFF, 0x3FFF, 0x7FFF,
];

/// RFC 1951 precode symbol order.
const PRECODE_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// RFC 1951 length base values for symbols 257..=285.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

/// RFC 1951 length extra bits for symbols 257..=285.
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// RFC 1951 distance base values for symbols 0..=29.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

/// RFC 1951 distance extra bits for symbols 0..=29.
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Reusable Huffman decode tables for [`decompress_into`] (~14 KiB inline, never allocates).
///
/// A scratch carries no state between streams; reuse one to avoid re-initializing the tables.
#[derive(Clone)]
pub struct ZlibScratch {
    litlen_table: [u32; LITLEN_TABLE_SIZE],
    offset_table: [u32; OFFSET_TABLE_SIZE],
    precode_table: [u32; PRECODE_TABLE_SIZE],
    lens: [u8; 288 + 32],
    /// True if `litlen_table` and `offset_table` currently hold the RFC 1951 fixed Huffman tables.
    fixed_loaded: bool,
    /// True if `litlen_table` root contains 2-symbol (double-literal) packed entries.
    has_double: bool,
}

impl Default for ZlibScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for ZlibScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ZlibScratch").finish_non_exhaustive()
    }
}

impl ZlibScratch {
    /// Create a zeroed workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            litlen_table: [0; LITLEN_TABLE_SIZE],
            offset_table: [0; OFFSET_TABLE_SIZE],
            precode_table: [0; PRECODE_TABLE_SIZE],
            lens: [0; 288 + 32],
            fixed_loaded: false,
            has_double: false,
        }
    }

    /// Populate `litlen_table` and `offset_table` with RFC 1951 fixed Huffman codes if not already loaded.
    fn load_fixed_tables(&mut self) {
        if self.fixed_loaded {
            return;
        }
        let mut litlen_lens = [0u8; 288];
        litlen_lens[0..144].fill(8);
        litlen_lens[144..256].fill(9);
        litlen_lens[256..280].fill(7);
        litlen_lens[280..288].fill(8);
        self.has_double = build_litlen_table(&litlen_lens, &mut self.litlen_table).unwrap_or(false);

        let offset_lens = [5u8; 32];
        let _ = build_offset_table(&offset_lens, &mut self.offset_table);
        self.fixed_loaded = true;
    }
}

/// Compute the RFC 1950 Adler-32 checksum of `data`.
///
/// ```
/// assert_eq!(blosc_decode::zlib::adler32(b"Wikipedia"), 0x11E6_0398);
/// ```
#[inline]
#[must_use]
pub fn adler32(data: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
    if data.len() >= 64 && crate::has_avx2() {
        // SAFETY: `crate::has_avx2()` verified AVX2 support.
        return unsafe { simd::adler32_avx2(data) };
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ))]
    if data.len() >= 32 {
        // SAFETY: `target_feature = "neon"` is enabled at compile time on `aarch64`.
        return unsafe { simd_neon::adler32_neon(data) };
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    if data.len() >= 32 {
        // SAFETY: `simd128` is enabled at compile time on `wasm32`.
        return unsafe { simd_wasm128::adler32_wasm128(data) };
    }
    adler32_scalar(data)
}

/// Safe scalar RFC 1950 Adler-32 with multiplier-free 8-lane `u16`/`u32` chunked accumulators.
///
/// Each 2048-byte chunk (`256` blocks of `8` bytes) keeps `v_s1: [u16; 8]` within `u16::MAX`
/// (`256 * 255 = 65280 <= 65535`, fitting in one 128-bit XMM register) and accumulates
/// `v_s2: [u32; 8]` with zero multiplications in the inner loop.
fn adler32_scalar(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    const BLOCKS_PER_CHUNK: usize = 256;
    const CHUNK_BYTES: usize = BLOCKS_PER_CHUNK * 8; // 2048

    let mut s1: u32 = 1;
    let mut s2: u32 = 0;

    for chunk in data.chunks(CHUNK_BYTES) {
        let (blocks, rem) = chunk.as_chunks::<8>();
        if !blocks.is_empty() {
            let mut v_s1 = [0u16; 8];
            let mut v_s2 = [0u32; 8];
            for b in blocks {
                for i in 0..8 {
                    v_s2[i] += v_s1[i] as u32;
                    v_s1[i] += b[i] as u16;
                }
            }
            let n_bytes = (blocks.len() as u32) * 8;
            let mut sum_s1: u32 = 0;
            let mut sum_s2_blk: u32 = 0;
            let mut sum_s2_in: u32 = 0;
            for i in 0..8 {
                let lane_s1 = v_s1[i] as u32;
                sum_s1 += lane_s1;
                sum_s2_blk += v_s2[i];
                sum_s2_in += lane_s1 * (8 - i as u32);
            }
            s2 += s1 * n_bytes + (sum_s2_blk << 3) + sum_s2_in;
            s1 += sum_s1;
        }
        for &b in rem {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }

    (s2 << 16) | s1
}

/// Build the 7-bit precode lookup table (`precode_table[..128]`).
/// Precode entries: `(sym << 8) | cw_len`.
fn build_precode_table(
    lens: &[u8; 19],
    table: &mut [u32; PRECODE_TABLE_SIZE],
) -> Result<(), Error> {
    let mut count = [0u16; 8];
    let mut total = 0usize;
    for &l in lens {
        if l > 7 {
            return Err(Error::Malformed);
        }
        if l != 0 {
            count[l as usize] += 1;
            total += 1;
        }
    }
    if total == 0 {
        return Err(Error::Malformed);
    }

    let mut left: i32 = 1;
    for &c in &count[1..=7] {
        left = (left << 1) - (c as i32);
        if left < 0 {
            return Err(Error::Malformed);
        }
    }
    if left != 0 {
        return Err(Error::Malformed);
    }

    let mut offsets = [0u16; 8];
    let mut acc = 0u16;
    for len in 1..=7 {
        offsets[len] = acc;
        acc += count[len];
    }
    let mut sorted = [0u8; 19];
    for (sym, &len) in lens.iter().enumerate() {
        if len != 0 {
            let idx = offsets[len as usize] as usize;
            sorted[idx] = sym as u8;
            offsets[len as usize] += 1;
        }
    }

    let mut code: u32 = 0;
    let mut sym_idx = 0usize;
    let mut cur_size = 1usize;
    for (len, &cnt) in count.iter().enumerate().skip(1) {
        if len > 1 {
            table.copy_within(0..cur_size, cur_size);
        }
        cur_size = 1usize << len;
        let c = cnt as usize;
        if c > 0 {
            let shift = 16 - len;
            for _ in 0..c {
                let sym = sorted[sym_idx] as u32;
                sym_idx += 1;
                let entry = (sym << 8) | (len as u32);
                let rev = ((code as u16).reverse_bits() >> shift) as usize;
                table[rev] = entry;
                code += 1;
            }
        }
        code <<= 1;
    }
    while cur_size < PRECODE_TABLE_SIZE {
        table.copy_within(0..cur_size, cur_size);
        cur_size <<= 1;
    }

    Ok(())
}

/// Encode a single literal/length/EOB symbol into its packed `u32` entry.
#[inline(always)]
pub(crate) fn make_litlen_entry(sym: u16, cw_len: u32) -> u32 {
    if sym < 256 {
        HUFFDEC_LITERAL | (1u32 << 24) | ((sym as u32) << 8) | cw_len
    } else if sym == 256 {
        HUFFDEC_EXCEPTIONAL | cw_len
    } else if sym <= 285 {
        let idx = (sym - 257) as usize;
        let extra = LENGTH_EXTRA[idx] as u32;
        let extra_mask = (1u32 << extra) - 1;
        (cw_len << 25) | ((LENGTH_BASE[idx] as u32) << 16) | (extra_mask << 8) | (cw_len + extra)
    } else {
        HUFFDEC_EXCEPTIONAL
    }
}

/// Encode a single distance symbol into its packed `u32` entry.
#[inline(always)]
pub(crate) fn make_offset_entry(sym: u16, cw_len: u32) -> u32 {
    if sym < 30 {
        let idx = sym as usize;
        let extra = DIST_EXTRA[idx] as u32;
        ((DIST_BASE[idx] as u32) << 16) | (extra << 12) | (cw_len << 8) | (cw_len + extra)
    } else {
        0
    }
}

/// Generic canonical Huffman table builder with 2-level root + subtable layout.
///
/// Uses sequential table-doubling (`copy_within`) instead of strided fills so each root symbol
/// is written once and replicated via contiguous SIMD/memcpy doubling.
#[allow(clippy::too_many_arguments)]
fn build_huffman_table<F, G>(
    lens: &[u8],
    table_bits: usize,
    table: &mut [u32],
    allow_empty: bool,
    allow_single: bool,
    invalid_entry: u32,
    make_entry: F,
    make_subtable_ptr: G,
) -> Result<(), Error>
where
    F: Fn(u16, u32) -> u32,
    G: Fn(usize, usize) -> u32,
{
    let root_size = 1usize << table_bits;
    let mut count = [0u16; 16];
    let mut total = 0usize;
    let mut max_len = 0usize;

    for &l in lens {
        if l > 15 {
            return Err(Error::Malformed);
        }
        if l != 0 {
            let lu = l as usize;
            count[lu] += 1;
            total += 1;
            if lu > max_len {
                max_len = lu;
            }
        }
    }

    if total == 0 {
        if allow_empty {
            table[..root_size].fill(invalid_entry);
            return Ok(());
        }
        return Err(Error::Malformed);
    }

    let mut left: i32 = 1;
    for &c in &count[1..=max_len] {
        left = (left << 1) - (c as i32);
        if left < 0 {
            return Err(Error::Malformed);
        }
    }

    if left > 0 {
        if allow_single && total == 1 && count[1] == 1 {
            table[..root_size].fill(invalid_entry);
            let sym = lens.iter().position(|&l| l == 1).unwrap() as u16;
            let entry = make_entry(sym, 1);
            let mut pos = 0;
            while pos < root_size {
                table[pos] = entry;
                pos += 2;
            }
            return Ok(());
        }
        return Err(Error::Malformed);
    }

    // Counting sort symbols by codeword length.
    let mut offsets = [0u16; 16];
    let mut acc = 0u16;
    for len in 1..=max_len {
        offsets[len] = acc;
        acc += count[len];
    }
    let mut sorted = [0u16; 288];
    for (sym, &len) in lens.iter().enumerate() {
        if len != 0 {
            let idx = offsets[len as usize] as usize;
            sorted[idx] = sym as u16;
            offsets[len as usize] += 1;
        }
    }

    // Populate root table for lengths `1..=root_max` using sequential table-doubling.
    let mut code: u32 = 0;
    let mut sym_idx = 0usize;
    let root_max = max_len.min(table_bits);
    let mut cur_size = 1usize;
    for (len, &cnt) in count.iter().enumerate().take(root_max + 1).skip(1) {
        if len > 1 {
            table.copy_within(0..cur_size, cur_size);
        }
        cur_size = 1usize << len;
        let c = cnt as usize;
        if c > 0 {
            let shift = 16 - len;
            for _ in 0..c {
                let sym = sorted[sym_idx];
                sym_idx += 1;
                let entry = make_entry(sym, len as u32);
                let rev = ((code as u16).reverse_bits() >> shift) as usize;
                table[rev] = entry;
                code += 1;
            }
        }
        code <<= 1;
    }
    while cur_size < root_size {
        table.copy_within(0..cur_size, cur_size);
        cur_size <<= 1;
    }

    if max_len <= table_bits {
        return Ok(());
    }

    build_huffman_subtables(
        &count,
        &sorted,
        sym_idx,
        code,
        table_bits,
        max_len,
        table,
        make_entry,
        make_subtable_ptr,
    )
}

/// Shared subtable builder for lengths `(table_bits + 1)..=max_len`.
#[allow(clippy::too_many_arguments)]
fn build_huffman_subtables<F, G>(
    count: &[u16; 16],
    sorted: &[u16; 288],
    mut sym_idx: usize,
    mut code: u32,
    table_bits: usize,
    max_len: usize,
    table: &mut [u32],
    make_entry: F,
    make_subtable_ptr: G,
) -> Result<(), Error>
where
    F: Fn(u16, u32) -> u32,
    G: Fn(usize, usize) -> u32,
{
    let root_size = 1usize << table_bits;
    let mut cur_prefix: u32 = u32::MAX;
    let mut subtable_next = root_size;
    let mut cur_subtable_base = root_size;
    let mut cur_subtable_size = 0usize;

    for len in (table_bits + 1)..=max_len {
        let c = count[len] as usize;
        if c > 0 {
            let suffix_len = len - table_bits;
            let suffix_mask = (1u32 << suffix_len) - 1;
            let suffix_shift = 16 - suffix_len;
            let step = 1usize << suffix_len;

            for rem_idx in 0..c {
                let sym = sorted[sym_idx];
                sym_idx += 1;
                let prefix = code >> suffix_len;

                if prefix != cur_prefix {
                    cur_prefix = prefix;
                    let rem_at_len = c - rem_idx;
                    let mut sb = suffix_len;
                    let mut avail = (1i32 << sb) - (rem_at_len as i32);
                    while avail > 0 {
                        sb += 1;
                        if table_bits + sb > max_len {
                            break;
                        }
                        avail = (avail << 1) - (count[table_bits + sb] as i32);
                    }
                    let sub_size = 1usize << sb;
                    if subtable_next + sub_size > table.len() {
                        return Err(Error::Malformed);
                    }
                    cur_subtable_base = subtable_next;
                    cur_subtable_size = sub_size;
                    subtable_next += sub_size;

                    let rev_prefix = ((prefix as u16).reverse_bits() >> (16 - table_bits)) as usize;
                    table[rev_prefix] = make_subtable_ptr(cur_subtable_base, sb);
                }

                let entry = make_entry(sym, suffix_len as u32);
                let rev_suffix =
                    (((code & suffix_mask) as u16).reverse_bits() >> suffix_shift) as usize;
                let mut pos = rev_suffix;
                while pos < cur_subtable_size {
                    table[cur_subtable_base + pos] = entry;
                    pos += step;
                }
                code += 1;
            }
        }
        code <<= 1;
    }

    Ok(())
}

/// Build the litlen decode table (`11`-bit root with single-pass table-doubling + 2-symbol
/// double-literal packing + subtables).
fn build_litlen_table(lens: &[u8], table: &mut [u32; LITLEN_TABLE_SIZE]) -> Result<bool, Error> {
    const ROOT_SIZE: usize = 1 << LITLEN_TABLEBITS;
    let mut count = [0u16; 16];
    let mut total = 0usize;
    let mut max_len = 0usize;
    let mut min_lit_len = usize::MAX;
    let mut lit_count = [0usize; 16];

    for (sym, &l) in lens.iter().enumerate() {
        if l > 15 {
            return Err(Error::Malformed);
        }
        if l != 0 {
            let lu = l as usize;
            count[lu] += 1;
            total += 1;
            if lu > max_len {
                max_len = lu;
            }
            if sym < 256 {
                min_lit_len = min_lit_len.min(lu);
                lit_count[lu] += 1;
            }
        }
    }

    if total == 0 {
        return Err(Error::Malformed);
    }

    let mut left: i32 = 1;
    for &c in &count[1..=max_len] {
        left = (left << 1) - (c as i32);
        if left < 0 {
            return Err(Error::Malformed);
        }
    }

    if left > 0 {
        if total == 1 && count[1] == 1 {
            table[..ROOT_SIZE].fill(HUFFDEC_EXCEPTIONAL);
            let sym = lens.iter().position(|&l| l == 1).unwrap() as u16;
            let entry = make_litlen_entry(sym, 1);
            let mut pos = 0;
            while pos < ROOT_SIZE {
                table[pos] = entry;
                pos += 2;
            }
            return Ok(false);
        }
        return Err(Error::Malformed);
    }

    // Counting sort symbols by codeword length.
    let mut offsets = [0u16; 16];
    let mut acc = 0u16;
    for len in 1..=max_len {
        offsets[len] = acc;
        acc += count[len];
    }
    let mut sorted = [0u16; 288];
    for (sym, &len) in lens.iter().enumerate() {
        if len != 0 {
            let idx = offsets[len as usize] as usize;
            sorted[idx] = sym as u16;
            offsets[len as usize] += 1;
        }
    }

    // Only pack 2-symbol double-literals when they cover a meaningful fraction (>= 12.5%) of the
    // root table probability mass; otherwise skip the cross-product and run the 1-byte literal fastpath.
    let do_double = if min_lit_len.saturating_mul(2) <= LITLEN_TABLEBITS {
        let max_l = LITLEN_TABLEBITS - min_lit_len;
        let mut double_slots = 0usize;
        for l1 in min_lit_len..=max_l {
            let c1 = lit_count[l1];
            if c1 == 0 {
                continue;
            }
            for (l2, &c2) in lit_count
                .iter()
                .enumerate()
                .take(LITLEN_TABLEBITS - l1 + 1)
                .skip(min_lit_len)
            {
                if c2 != 0 {
                    double_slots += c1 * c2 * (1usize << (LITLEN_TABLEBITS - l1 - l2));
                }
            }
        }
        double_slots >= (ROOT_SIZE >> 3)
    } else {
        false
    };
    let max_double_l = if do_double {
        LITLEN_TABLEBITS - min_lit_len
    } else {
        0
    };

    // Per-length slices of short literals `(rev, sym)` recorded during the root pass so
    // double-literals of total length `len = l1 + l2` are written once right before doubling.
    let mut short_lits = [(0u16, 0u8); 256];
    let mut short_start = [0usize; LITLEN_TABLEBITS + 1];
    let mut short_end = [0usize; LITLEN_TABLEBITS + 1];
    let mut short_cursor = 0usize;

    let mut code: u32 = 0;
    let mut sym_idx = 0usize;
    let loop_max = if do_double {
        LITLEN_TABLEBITS
    } else {
        max_len.min(LITLEN_TABLEBITS)
    };
    let mut cur_size = 1usize;

    for len in 1..=loop_max {
        if len > 1 {
            table.copy_within(0..cur_size, cur_size);
        }
        cur_size = 1usize << len;

        short_start[len] = short_cursor;
        let c = count[len] as usize;
        if c > 0 {
            let shift = 16 - len;
            let record_short = len <= max_double_l;
            for _ in 0..c {
                let sym = sorted[sym_idx];
                sym_idx += 1;
                let entry = make_litlen_entry(sym, len as u32);
                let rev = ((code as u16).reverse_bits() >> shift) as usize;
                table[rev] = entry;
                if record_short && sym < 256 {
                    short_lits[short_cursor] = (rev as u16, sym as u8);
                    short_cursor += 1;
                }
                code += 1;
            }
        }
        short_end[len] = short_cursor;

        if do_double && len >= min_lit_len * 2 {
            let l1_max = len - min_lit_len;
            for l1 in min_lit_len..=l1_max {
                let l2 = len - l1;
                let s1_start = short_start[l1];
                let s1_end = short_end[l1];
                let s2_start = short_start[l2];
                let s2_end = short_end[l2];
                if s1_start == s1_end || s2_start == s2_end {
                    continue;
                }
                for &(rev1, sym1) in &short_lits[s1_start..s1_end] {
                    let rev1_u = rev1 as usize;
                    let base = HUFFDEC_LITERAL | (2u32 << 24) | ((sym1 as u32) << 8) | (len as u32);
                    for &(rev2, sym2) in &short_lits[s2_start..s2_end] {
                        table[rev1_u | ((rev2 as usize) << l1)] = base | ((sym2 as u32) << 16);
                    }
                }
            }
        }

        if len <= max_len {
            code <<= 1;
        }
    }

    while cur_size < ROOT_SIZE {
        table.copy_within(0..cur_size, cur_size);
        cur_size <<= 1;
    }

    if max_len <= LITLEN_TABLEBITS {
        return Ok(do_double);
    }

    build_huffman_subtables(
        &count,
        &sorted,
        sym_idx,
        code,
        LITLEN_TABLEBITS,
        max_len,
        table,
        make_litlen_entry,
        |sub_start, sub_bits| {
            HUFFDEC_EXCEPTIONAL
                | HUFFDEC_SUBTABLE_POINTER
                | ((sub_start as u32) << 16)
                | ((sub_bits as u32) << 8)
                | (LITLEN_TABLEBITS as u32)
        },
    )?;

    Ok(do_double)
}

/// Build the offset decode table (`9`-bit root + subtables).
fn build_offset_table(lens: &[u8], table: &mut [u32; OFFSET_TABLE_SIZE]) -> Result<(), Error> {
    build_huffman_table(
        lens,
        OFFSET_TABLEBITS,
        table,
        true,
        true,
        0,
        make_offset_entry,
        |sub_start, sub_bits| {
            OFFSET_SUBTABLE_POINTER
                | ((sub_start as u32) << 16)
                | ((sub_bits as u32) << 8)
                | (OFFSET_TABLEBITS as u32)
        },
    )
}

/// Refill `bitbuf` 1 byte at a time up to `<= 63` bits (exact, never overreads past `src.len()`).
#[inline(always)]
fn refill_slow(src: &[u8], in_pos: &mut usize, bitbuf: &mut u64, bits: &mut u32) {
    while *bits <= 55 && *in_pos < src.len() {
        *bitbuf |= (src[*in_pos] as u64) << *bits;
        *in_pos += 1;
        *bits += 8;
    }
}

#[inline(always)]
fn refill_header(src: &[u8], in_pos: &mut usize, bitbuf: &mut u64, bits: &mut u32) {
    if src.len() - *in_pos >= 8 {
        refill_fast(src, in_pos, bitbuf, bits);
    } else {
        refill_slow(src, in_pos, bitbuf, bits);
    }
}

/// Read `n` bits (`1..=16`), failing on truncated input.
#[inline(always)]
fn read_bits(
    src: &[u8],
    in_pos: &mut usize,
    bitbuf: &mut u64,
    bits: &mut u32,
    n: u32,
) -> Result<u32, Error> {
    if *bits < n {
        refill_header(src, in_pos, bitbuf, bits);
        if *bits < n {
            return Err(Error::Malformed);
        }
    }
    let val = (*bitbuf as u32) & ((1u32 << n) - 1);
    *bitbuf >>= n;
    *bits -= n;
    Ok(val)
}

/// Branchless 64-bit fastloop refill.
/// Caller must ensure `in_pos + 8 <= src.len()` and `*bits <= 63`.
#[inline(always)]
fn refill_fast(src: &[u8], in_pos: &mut usize, bitbuf: &mut u64, bits: &mut u32) {
    let chunk: [u8; 8] = src[*in_pos..*in_pos + 8].try_into().unwrap();
    let word = u64::from_le_bytes(chunk);
    *bitbuf |= word << *bits;
    *in_pos += ((63 - *bits) >> 3) as usize;
    *bits |= 56;
}

/// Cold helper for `length > 32` matches with `dist >= 32`.
#[inline(never)]
fn copy_match_long32(dst: &mut [u8], op: usize, dist: usize, rem_len: usize) {
    let mp = op - dist;
    let rem = (rem_len + 31) & !31;
    if dist >= rem {
        let (left, right) = dst.split_at_mut(op);
        if let (Some(s), Some(d)) = (left.get(mp..mp + rem), right.get_mut(..rem)) {
            let (sc, _) = s.as_chunks::<32>();
            let (dc, _) = d.as_chunks_mut::<32>();
            for (dst_c, src_c) in dc.iter_mut().zip(sc.iter()) {
                *dst_c = *src_c;
            }
        }
        return;
    }
    let mut cur_mp = mp;
    let mut cur_op = op;
    let end_op = op + rem_len;
    while cur_op < end_op {
        let t: [u8; 32] = dst[cur_mp..cur_mp + 32].try_into().unwrap();
        dst[cur_op..cur_op + 32].copy_from_slice(&t);
        cur_mp += 32;
        cur_op += 32;
    }
}

/// Cold helper for `dist == 1` matches longer than 32 bytes.
#[inline(never)]
fn copy_match_rle1_long(dst: &mut [u8], mut op: usize, rem_len: usize, b: u8) {
    let pat = [b; 32];
    let end_op = op + rem_len;
    while op < end_op {
        dst[op..op + 32].copy_from_slice(&pat);
        op += 32;
    }
}

/// Cold helper for `2 <= dist < 32` matches.
#[inline(never)]
fn copy_match_small(dst: &mut [u8], op: usize, dist: usize, length: usize) {
    if dist < 16 {
        crate::lz4::copy_small_offset::<true>(dst, op, dist, length);
        return;
    }
    let mut cur_mp = op - dist;
    let mut cur_op = op;
    let end_op = op + length;
    while cur_op < end_op {
        let t: [u8; 16] = dst[cur_mp..cur_mp + 16].try_into().unwrap();
        dst[cur_op..cur_op + 16].copy_from_slice(&t);
        cur_mp += 16;
        cur_op += 16;
    }
}

/// Fast DEFLATE match copier for `3 <= length <= 258` with `>= 64` bytes slack past `op + length`.
///
/// Unconditionally writes 32 bytes for `dist >= 32` and `dist == 1` (single bounds check, zero
/// `length > 16` branch) and outlines `length > 32` / `2 <= dist < 32` to keep fastloop register
/// pressure minimal.
#[inline(always)]
fn copy_match_deflate_fast(dst: &mut [u8], op: usize, dist: usize, length: usize) {
    if dist >= 32 {
        let mp = op - dist;
        let t: [u8; 32] = dst[mp..mp + 32].try_into().unwrap();
        dst[op..op + 32].copy_from_slice(&t);
        if length > 32 {
            copy_match_long32(dst, op + 32, dist, length - 32);
        }
    } else if dist == 1 {
        let b = dst[op - 1];
        let pat = [b; 32];
        dst[op..op + 32].copy_from_slice(&pat);
        if length > 32 {
            copy_match_rle1_long(dst, op + 32, length - 32, b);
        }
    } else {
        copy_match_small(dst, op, dist, length);
    }
}

/// Decode one complete RFC 1950 zlib stream (`src` holds exactly the stream: 2-byte header,
/// DEFLATE data, 4-byte Adler-32 trailer) into `dst`, returning the number of bytes written.
///
/// Matches may reach back at most the window the header declares (`CINFO`).
///
/// # Errors
///
/// [`Error::OutputTooSmall`] if `dst` cannot hold the output, [`Error::BadChecksum`] for an
/// Adler-32 mismatch, [`Error::UnsupportedDictionary`] if `FDICT` is set, and
/// [`Error::Malformed`] for anything else (bad header, corrupt or truncated DEFLATE data,
/// bytes after the final block). The contents of `dst` are unspecified after an error.
pub fn decompress_into(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut ZlibScratch,
) -> Result<usize, Error> {
    if src.len() < 6 {
        return Err(Error::Malformed);
    }

    // RFC 1950 header validation.
    let cmf = src[0];
    let flg = src[1];
    let cm = cmf & 0x0F;
    let cinfo = cmf >> 4;
    let fdict = (flg >> 5) & 1;
    if cm != 8 || cinfo > 7 || !((cmf as u16) * 256 + (flg as u16)).is_multiple_of(31) {
        return Err(Error::Malformed);
    }
    if fdict != 0 {
        return Err(Error::UnsupportedDictionary);
    }

    let window_size = 1usize << (cinfo + 8);
    let deflate_src = &src[2..src.len() - 4];
    let (consumed, out_pos) = inflate_raw(deflate_src, window_size, dst, scratch)?;
    if consumed != deflate_src.len() {
        return Err(Error::Malformed);
    }

    // Verify RFC 1950 big-endian Adler-32 trailer.
    let t = src.len() - 4;
    let expected_adler = u32::from_be_bytes([src[t], src[t + 1], src[t + 2], src[t + 3]]);
    let actual_adler = adler32(&dst[..out_pos]);
    if actual_adler != expected_adler {
        return Err(Error::BadChecksum);
    }

    Ok(out_pos)
}

/// Core RFC 1951 raw DEFLATE decoder returning `(bytes_consumed, bytes_written)`.
///
/// Matches may reach back at most `window_size` bytes within `dst`.
fn inflate_raw(
    deflate_src: &[u8],
    window_size: usize,
    dst: &mut [u8],
    scratch: &mut ZlibScratch,
) -> Result<(usize, usize), Error> {
    let mut in_pos: usize = 0;
    let mut out_pos: usize = 0;
    let mut bitbuf: u64 = 0;
    let mut bits: u32 = 0;

    loop {
        let bfinal = read_bits(deflate_src, &mut in_pos, &mut bitbuf, &mut bits, 1)?;
        let btype = read_bits(deflate_src, &mut in_pos, &mut bitbuf, &mut bits, 2)?;

        match btype {
            // BTYPE = 00: Stored (uncompressed) block.
            0 => {
                in_pos -= (bits >> 3) as usize;
                bitbuf = 0;
                bits = 0;

                if in_pos + 4 > deflate_src.len() {
                    return Err(Error::Malformed);
                }
                let len = u16::from_le_bytes([deflate_src[in_pos], deflate_src[in_pos + 1]]);
                let nlen = u16::from_le_bytes([deflate_src[in_pos + 2], deflate_src[in_pos + 3]]);
                if len != !nlen {
                    return Err(Error::Malformed);
                }
                in_pos += 4;

                let len = len as usize;
                if in_pos + len > deflate_src.len() {
                    return Err(Error::Malformed);
                }
                if out_pos + len > dst.len() {
                    return Err(Error::OutputTooSmall);
                }
                dst[out_pos..out_pos + len].copy_from_slice(&deflate_src[in_pos..in_pos + len]);
                in_pos += len;
                out_pos += len;
            }

            // BTYPE = 01: Fixed Huffman block.
            1 => {
                scratch.load_fixed_tables();
                decode_huffman_block(
                    deflate_src,
                    &mut in_pos,
                    &mut bitbuf,
                    &mut bits,
                    dst,
                    &mut out_pos,
                    &scratch.litlen_table,
                    &scratch.offset_table,
                    scratch.has_double,
                    window_size,
                )?;
            }

            // BTYPE = 10: Dynamic Huffman block.
            2 => {
                scratch.fixed_loaded = false;
                let hlit =
                    read_bits(deflate_src, &mut in_pos, &mut bitbuf, &mut bits, 5)? as usize + 257;
                let hdist =
                    read_bits(deflate_src, &mut in_pos, &mut bitbuf, &mut bits, 5)? as usize + 1;
                let hclen =
                    read_bits(deflate_src, &mut in_pos, &mut bitbuf, &mut bits, 4)? as usize + 4;

                // RFC 1951 §3.2.7: HLIT is in 257..=286; HDIST is 5 bits + 1 (1..=32), where
                // reserved distance symbols 30 and 31 may appear in the header with zero (or
                // unused) code lengths and are rejected by `make_offset_entry` if ever emitted.
                if hlit > 286 {
                    return Err(Error::Malformed);
                }

                let mut precode_lens = [0u8; 19];
                for &sym in &PRECODE_ORDER[..hclen] {
                    precode_lens[sym] =
                        read_bits(deflate_src, &mut in_pos, &mut bitbuf, &mut bits, 3)? as u8;
                }
                build_precode_table(&precode_lens, &mut scratch.precode_table)?;

                let total_lens = hlit + hdist;
                let mut i = 0usize;
                while i < total_lens {
                    if bits < 7 {
                        refill_header(deflate_src, &mut in_pos, &mut bitbuf, &mut bits);
                    }
                    let entry = scratch.precode_table[(bitbuf as usize) & (PRECODE_TABLE_SIZE - 1)];
                    let cw_len = entry & 0xFF;
                    if cw_len == 0 || bits < cw_len {
                        return Err(Error::Malformed);
                    }
                    bitbuf >>= cw_len;
                    bits -= cw_len;
                    let sym = (entry >> 8) as u8;

                    if sym < 16 {
                        scratch.lens[i] = sym;
                        i += 1;
                    } else if sym == 16 {
                        if i == 0 {
                            return Err(Error::Malformed);
                        }
                        let rep =
                            3 + read_bits(deflate_src, &mut in_pos, &mut bitbuf, &mut bits, 2)?
                                as usize;
                        if i + rep > total_lens {
                            return Err(Error::Malformed);
                        }
                        let prev = scratch.lens[i - 1];
                        scratch.lens[i..i + rep].fill(prev);
                        i += rep;
                    } else if sym == 17 {
                        let rep =
                            3 + read_bits(deflate_src, &mut in_pos, &mut bitbuf, &mut bits, 3)?
                                as usize;
                        if i + rep > total_lens {
                            return Err(Error::Malformed);
                        }
                        scratch.lens[i..i + rep].fill(0);
                        i += rep;
                    } else {
                        let rep = 11
                            + read_bits(deflate_src, &mut in_pos, &mut bitbuf, &mut bits, 7)?
                                as usize;
                        if i + rep > total_lens {
                            return Err(Error::Malformed);
                        }
                        scratch.lens[i..i + rep].fill(0);
                        i += rep;
                    }
                }

                if scratch.lens[256] == 0 {
                    return Err(Error::Malformed);
                }

                scratch.has_double =
                    build_litlen_table(&scratch.lens[..hlit], &mut scratch.litlen_table)?;
                build_offset_table(&scratch.lens[hlit..total_lens], &mut scratch.offset_table)?;

                decode_huffman_block(
                    deflate_src,
                    &mut in_pos,
                    &mut bitbuf,
                    &mut bits,
                    dst,
                    &mut out_pos,
                    &scratch.litlen_table,
                    &scratch.offset_table,
                    scratch.has_double,
                    window_size,
                )?;
            }

            _ => return Err(Error::Malformed),
        }

        if bfinal != 0 {
            break;
        }
    }

    let final_pos = in_pos - ((bits >> 3) as usize);
    Ok((final_pos, out_pos))
}

/// Decode a raw RFC 1951 DEFLATE stream from `src` into `dst`, returning `(bytes_consumed, bytes_written)`.
///
/// Unlike [`decompress_into`], trailing bytes after the final DEFLATE block are permitted and
/// left unconsumed (the caller can check `bytes_consumed == src.len()` if exact framing is
/// required).
///
/// # Errors
///
/// [`Error::OutputTooSmall`] if `dst` cannot hold the output, and [`Error::Malformed`] for
/// corrupt or truncated DEFLATE data.
pub fn decompress_raw_into(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut ZlibScratch,
) -> Result<(usize, usize), Error> {
    inflate_raw(src, 32_768, dst, scratch)
}

/// Slice-by-8 IEEE 802.3 CRC-32 lookup tables (polynomial `0xEDB8_8320`, 8 KiB static).
const CRC32_TABLES: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut j = 1usize;
    while j < 8 {
        let mut i = 0usize;
        while i < 256 {
            let prev = t[j - 1][i];
            t[j][i] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            i += 1;
        }
        j += 1;
    }
    t
};

/// Compute the IEEE 802.3 CRC-32 checksum (used by RFC 1952 GZIP) using slice-by-8.
#[must_use]
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    let chunks = data.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][(lo >> 24) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][(hi >> 24) as usize];
    }
    for &b in rem {
        crc = (crc >> 8) ^ CRC32_TABLES[0][((crc ^ u32::from(b)) & 0xFF) as usize];
    }
    !crc
}

/// Decode one or more concatenated RFC 1952 GZIP members from `src` into `dst`, returning the
/// total number of decompressed bytes written.
///
/// Validates the GZIP header (`ID1=0x1f`, `ID2=0x8b`, `CM=8`, reserved `FLG` bits zero, optional
/// `FEXTRA`/`FNAME`/`FCOMMENT`/`FHCRC`), inflates each member's raw DEFLATE stream, and verifies
/// each member's `CRC32` and `ISIZE` (`len mod 2^32`) trailer.
///
/// # Errors
///
/// [`Error::OutputTooSmall`] if `dst` cannot hold the output, [`Error::BadChecksum`] on a
/// `FHCRC`, `CRC32`, or `ISIZE` mismatch, and [`Error::Malformed`] for truncated or corrupt
/// headers, DEFLATE data, or trailing bytes.
pub fn decompress_gzip_into(
    mut src: &[u8],
    dst: &mut [u8],
    scratch: &mut ZlibScratch,
) -> Result<usize, Error> {
    if src.is_empty() {
        return Err(Error::Malformed);
    }
    let mut total_out = 0usize;
    while !src.is_empty() {
        if src.len() < 18 || src[0] != 0x1F || src[1] != 0x8B || src[2] != 8 {
            return Err(Error::Malformed);
        }
        let flg = src[3];
        if (flg & 0xE0) != 0 {
            return Err(Error::Malformed);
        }
        let mut pos = 10usize;
        // FEXTRA
        if (flg & 0x04) != 0 {
            if pos + 2 > src.len() {
                return Err(Error::Malformed);
            }
            let xlen = u16::from_le_bytes([src[pos], src[pos + 1]]) as usize;
            pos += 2;
            if pos + xlen > src.len() {
                return Err(Error::Malformed);
            }
            pos += xlen;
        }
        // FNAME (NUL-terminated)
        if (flg & 0x08) != 0 {
            let nul = src[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or(Error::Malformed)?;
            pos += nul + 1;
        }
        // FCOMMENT (NUL-terminated)
        if (flg & 0x10) != 0 {
            let nul = src[pos..]
                .iter()
                .position(|&b| b == 0)
                .ok_or(Error::Malformed)?;
            pos += nul + 1;
        }
        // FHCRC (CRC16 = low 16 bits of CRC32 over header bytes before FHCRC)
        if (flg & 0x02) != 0 {
            if pos + 2 > src.len() {
                return Err(Error::Malformed);
            }
            let expected_hcrc = u16::from_le_bytes([src[pos], src[pos + 1]]);
            let actual_hcrc = (crc32(&src[..pos]) & 0xFFFF) as u16;
            if actual_hcrc != expected_hcrc {
                return Err(Error::BadChecksum);
            }
            pos += 2;
        }
        if pos + 8 > src.len() {
            return Err(Error::Malformed);
        }

        let (consumed, written) = inflate_raw(&src[pos..], 32_768, &mut dst[total_out..], scratch)?;
        let trailer_pos = pos + consumed;
        if trailer_pos + 8 > src.len() {
            return Err(Error::Malformed);
        }
        let expected_crc = u32::from_le_bytes([
            src[trailer_pos],
            src[trailer_pos + 1],
            src[trailer_pos + 2],
            src[trailer_pos + 3],
        ]);
        let expected_isize = u32::from_le_bytes([
            src[trailer_pos + 4],
            src[trailer_pos + 5],
            src[trailer_pos + 6],
            src[trailer_pos + 7],
        ]);
        let member_out = &dst[total_out..total_out + written];
        if crc32(member_out) != expected_crc || (written as u32) != expected_isize {
            return Err(Error::BadChecksum);
        }
        total_out += written;
        src = &src[trailer_pos + 8..];
    }
    Ok(total_out)
}

/// Decode a single fixed or dynamic Huffman block using the fastloop + exact tail loop.
#[allow(clippy::too_many_arguments)]
fn decode_huffman_block(
    src: &[u8],
    in_pos_io: &mut usize,
    bitbuf_io: &mut u64,
    bits_io: &mut u32,
    dst: &mut [u8],
    out_pos_io: &mut usize,
    litlen_table: &[u32; LITLEN_TABLE_SIZE],
    offset_table: &[u32; OFFSET_TABLE_SIZE],
    has_double: bool,
    window_size: usize,
) -> Result<(), Error> {
    let mut in_pos = *in_pos_io;
    let mut bitbuf = *bitbuf_io;
    let mut bits = *bits_io;
    let mut out_pos = *out_pos_io;

    const FASTLOOP_IN_MARGIN: usize = 32;
    const FASTLOOP_OUT_MARGIN: usize = 258 + 64 + 32;

    let mut hit_eob = false;

    #[cfg(all(
        feature = "simd",
        any(
            all(target_arch = "x86_64", target_pointer_width = "64"),
            all(
                not(kani),
                target_arch = "aarch64",
                target_pointer_width = "64",
                target_feature = "neon"
            ),
            all(not(kani), target_arch = "wasm32", target_feature = "simd128")
        )
    ))]
    let mut ran_simd = false;
    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "x86_64", target_pointer_width = "64"),
            all(
                not(kani),
                target_arch = "aarch64",
                target_pointer_width = "64",
                target_feature = "neon"
            ),
            all(not(kani), target_arch = "wasm32", target_feature = "simd128")
        )
    )))]
    let ran_simd = false;
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
    if src.len() > 32 && dst.len() > FASTLOOP_OUT_MARGIN && simd::has_avx2_bmi2() {
        hit_eob = if has_double {
            // SAFETY: `simd::has_avx2_bmi2()` verified AVX2 and BMI2 support on this CPU,
            // and `litlen_table`/`offset_table` were built by `build_litlen_table`/`build_offset_table`.
            unsafe {
                simd::decode_huffman_fastloop_avx2_bmi2::<true>(
                    src,
                    &mut in_pos,
                    &mut bitbuf,
                    &mut bits,
                    dst,
                    &mut out_pos,
                    litlen_table,
                    offset_table,
                    window_size,
                )?
            }
        } else {
            // SAFETY: `simd::has_avx2_bmi2()` verified AVX2 and BMI2 support on this CPU,
            // and `litlen_table`/`offset_table` were built by `build_litlen_table`/`build_offset_table`.
            unsafe {
                simd::decode_huffman_fastloop_avx2_bmi2::<false>(
                    src,
                    &mut in_pos,
                    &mut bitbuf,
                    &mut bits,
                    dst,
                    &mut out_pos,
                    litlen_table,
                    offset_table,
                    window_size,
                )?
            }
        };
        ran_simd = true;
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ))]
    if src.len() > 32 && dst.len() > FASTLOOP_OUT_MARGIN {
        hit_eob = if has_double {
            // SAFETY: `target_feature = "neon"` is enabled at compile time on `aarch64`, and
            // `litlen_table`/`offset_table` were built by `build_litlen_table`/`build_offset_table`.
            unsafe {
                simd_neon::decode_huffman_fastloop_neon::<true>(
                    src,
                    &mut in_pos,
                    &mut bitbuf,
                    &mut bits,
                    dst,
                    &mut out_pos,
                    litlen_table,
                    offset_table,
                    window_size,
                )?
            }
        } else {
            // SAFETY: `target_feature = "neon"` is enabled at compile time on `aarch64`, and
            // `litlen_table`/`offset_table` were built by `build_litlen_table`/`build_offset_table`.
            unsafe {
                simd_neon::decode_huffman_fastloop_neon::<false>(
                    src,
                    &mut in_pos,
                    &mut bitbuf,
                    &mut bits,
                    dst,
                    &mut out_pos,
                    litlen_table,
                    offset_table,
                    window_size,
                )?
            }
        };
        ran_simd = true;
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    if src.len() > 32 && dst.len() > FASTLOOP_OUT_MARGIN {
        hit_eob = if has_double {
            // SAFETY: `simd128` is enabled at compile time on `wasm32`, and
            // `litlen_table`/`offset_table` were built by `build_litlen_table`/`build_offset_table`.
            unsafe {
                simd_wasm128::decode_huffman_fastloop_wasm128::<true>(
                    src,
                    &mut in_pos,
                    &mut bitbuf,
                    &mut bits,
                    dst,
                    &mut out_pos,
                    litlen_table,
                    offset_table,
                    window_size,
                )?
            }
        } else {
            // SAFETY: `simd128` is enabled at compile time on `wasm32`, and
            // `litlen_table`/`offset_table` were built by `build_litlen_table`/`build_offset_table`.
            unsafe {
                simd_wasm128::decode_huffman_fastloop_wasm128::<false>(
                    src,
                    &mut in_pos,
                    &mut bitbuf,
                    &mut bits,
                    dst,
                    &mut out_pos,
                    litlen_table,
                    offset_table,
                    window_size,
                )?
            }
        };
        ran_simd = true;
    }

    // --- Safe fastloop (monomorphized on `has_double` so high-entropy blocks emit 1B stores) ---
    if !ran_simd && src.len() > FASTLOOP_IN_MARGIN && dst.len() > FASTLOOP_OUT_MARGIN {
        hit_eob = if has_double {
            decode_huffman_fastloop_safe::<true>(
                src,
                &mut in_pos,
                &mut bitbuf,
                &mut bits,
                dst,
                &mut out_pos,
                litlen_table,
                offset_table,
                window_size,
            )?
        } else {
            decode_huffman_fastloop_safe::<false>(
                src,
                &mut in_pos,
                &mut bitbuf,
                &mut bits,
                dst,
                &mut out_pos,
                litlen_table,
                offset_table,
                window_size,
            )?
        };
    }

    // Clear any over-read bits sitting above `bits` in `bitbuf` before entering slow loop or exiting.
    debug_assert!(bits <= 63);
    bitbuf &= (1u64 << bits) - 1;

    // --- Exact tail/slow loop (outlined so fastloop keeps minimal stack/register pressure) ---
    if !hit_eob {
        decode_huffman_tail(
            src,
            &mut in_pos,
            &mut bitbuf,
            &mut bits,
            dst,
            &mut out_pos,
            litlen_table,
            offset_table,
            window_size,
        )?;
    }

    *in_pos_io = in_pos;
    *bitbuf_io = bitbuf;
    *bits_io = bits;
    *out_pos_io = out_pos;
    Ok(())
}

/// Safe-Rust DEFLATE Huffman fastloop, monomorphized on `HAS_DOUBLE` so high-entropy / fixed
/// blocks emit single-byte literal stores with constant `+1` increments.
#[allow(clippy::too_many_arguments)]
fn decode_huffman_fastloop_safe<const HAS_DOUBLE: bool>(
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
    const FASTLOOP_OUT_MARGIN: usize = 258 + 64 + 32;

    let mut in_pos = *in_pos_io;
    let mut bitbuf = *bitbuf_io;
    let mut bits = *bits_io;
    let mut out_pos = *out_pos_io;

    let in_fast_limit = src.len() - FASTLOOP_IN_MARGIN;
    let out_fast_limit = dst.len() - FASTLOOP_OUT_MARGIN;
    let mut hit_eob = false;

    if in_pos < in_fast_limit && out_pos < out_fast_limit {
        refill_fast(src, &mut in_pos, &mut bitbuf, &mut bits);
        let mut entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];

        while in_pos < in_fast_limit && out_pos < out_fast_limit {
            // Fast literal path: up to 4 root-table literal lookups (up to 8 bytes with double-literals)
            // per refill (`<= 44` bits consumed from `>= 56` bits).
            if (entry as i32) < 0 {
                if HAS_DOUBLE {
                    let b0 = ((entry >> 8) as u16).to_le_bytes();
                    let n0 = ((entry >> 24) & 3) as usize;
                    bitbuf = bitbuf.wrapping_shr(entry);
                    bits -= entry & 0xFF;
                    entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
                    dst[out_pos..out_pos + 2].copy_from_slice(&b0);
                    out_pos += n0;
                } else {
                    let lit0 = (entry >> 8) as u8;
                    bitbuf = bitbuf.wrapping_shr(entry);
                    bits -= entry & 0xFF;
                    entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
                    dst[out_pos] = lit0;
                    out_pos += 1;
                }

                if (entry as i32) < 0 {
                    if HAS_DOUBLE {
                        let b1 = ((entry >> 8) as u16).to_le_bytes();
                        let n1 = ((entry >> 24) & 3) as usize;
                        bitbuf = bitbuf.wrapping_shr(entry);
                        bits -= entry & 0xFF;
                        entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
                        dst[out_pos..out_pos + 2].copy_from_slice(&b1);
                        out_pos += n1;
                    } else {
                        let lit1 = (entry >> 8) as u8;
                        bitbuf = bitbuf.wrapping_shr(entry);
                        bits -= entry & 0xFF;
                        entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
                        dst[out_pos] = lit1;
                        out_pos += 1;
                    }

                    if (entry as i32) < 0 {
                        if HAS_DOUBLE {
                            let b2 = ((entry >> 8) as u16).to_le_bytes();
                            let n2 = ((entry >> 24) & 3) as usize;
                            bitbuf = bitbuf.wrapping_shr(entry);
                            bits -= entry & 0xFF;
                            entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
                            dst[out_pos..out_pos + 2].copy_from_slice(&b2);
                            out_pos += n2;
                        } else {
                            let lit2 = (entry >> 8) as u8;
                            bitbuf = bitbuf.wrapping_shr(entry);
                            bits -= entry & 0xFF;
                            entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
                            dst[out_pos] = lit2;
                            out_pos += 1;
                        }

                        if (entry as i32) < 0 {
                            if HAS_DOUBLE {
                                let b3 = ((entry >> 8) as u16).to_le_bytes();
                                let n3 = ((entry >> 24) & 3) as usize;
                                bitbuf = bitbuf.wrapping_shr(entry);
                                bits -= entry & 0xFF;
                                entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
                                dst[out_pos..out_pos + 2].copy_from_slice(&b3);
                                out_pos += n3;
                            } else {
                                let lit3 = (entry >> 8) as u8;
                                bitbuf = bitbuf.wrapping_shr(entry);
                                bits -= entry & 0xFF;
                                entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
                                dst[out_pos] = lit3;
                                out_pos += 1;
                            }
                            refill_fast(src, &mut in_pos, &mut bitbuf, &mut bits);
                            continue;
                        }
                    }
                    // Decoded 2 or 3 literal entries (`<= 33` bits): refill before match.
                    refill_fast(src, &mut in_pos, &mut bitbuf, &mut bits);
                }
            }

            // Handle exceptional entries (subtable pointer, EOB, or invalid symbol).
            if (entry & HUFFDEC_EXCEPTIONAL) != 0 {
                if (entry & HUFFDEC_SUBTABLE_POINTER) != 0 {
                    if bits < 48 {
                        refill_fast(src, &mut in_pos, &mut bitbuf, &mut bits);
                    }
                    bitbuf >>= LITLEN_TABLEBITS;
                    bits -= LITLEN_TABLEBITS as u32;
                    let sub_start = ((entry >> 16) & 0x1FFF) as usize;
                    let sub_mask = EXTRA_MASK[((entry >> 8) & 0xF) as usize];
                    entry = litlen_table[sub_start + ((bitbuf as usize) & sub_mask)];

                    if (entry as i32) < 0 {
                        let lit = (entry >> 8) as u8;
                        bitbuf = bitbuf.wrapping_shr(entry);
                        bits -= entry & 0xFF;
                        dst[out_pos] = lit;
                        out_pos += 1;
                        refill_fast(src, &mut in_pos, &mut bitbuf, &mut bits);
                        entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
                        continue;
                    }
                    if (entry & HUFFDEC_EXCEPTIONAL) != 0 {
                        let cw_len = entry & 0xFF;
                        if cw_len == 0 {
                            return Err(Error::Malformed);
                        }
                        bitbuf = bitbuf.wrapping_shr(cw_len);
                        bits -= cw_len;
                        hit_eob = true;
                        break;
                    }
                } else {
                    let cw_len = entry & 0xFF;
                    if cw_len == 0 {
                        return Err(Error::Malformed);
                    }
                    bitbuf = bitbuf.wrapping_shr(cw_len);
                    bits -= cw_len;
                    hit_eob = true;
                    break;
                }
            }

            // Advance `bitbuf` past length+extra first so `offset_table` load overlaps length decode.
            let saved_len = bitbuf;
            bitbuf = bitbuf.wrapping_shr(entry);
            bits -= entry & 0xFF;

            let mut oentry = offset_table[(bitbuf as usize) & OFFSET_TABLEMASK];
            let length = (((entry >> 16) & 0x1FF) as usize)
                + ((saved_len.wrapping_shr(entry >> 25) as usize)
                    & (((entry >> 8) & 0x1F) as usize));

            if (oentry as i32) < 0 {
                bitbuf >>= OFFSET_TABLEBITS;
                bits -= OFFSET_TABLEBITS as u32;
                let sub_start = ((oentry >> 16) & 0x7FFF) as usize;
                let sub_mask = EXTRA_MASK[((oentry >> 8) & 0xF) as usize];
                oentry = offset_table[sub_start + ((bitbuf as usize) & sub_mask)];
            }

            let saved_dist = bitbuf;
            bitbuf = bitbuf.wrapping_shr(oentry);
            bits -= oentry & 0xFF;
            let dist = ((oentry >> 16) as usize)
                + ((saved_dist.wrapping_shr((oentry >> 8) & 0xF) as usize)
                    & EXTRA_MASK[((oentry >> 12) & 0xF) as usize]);

            if dist.wrapping_sub(1) >= out_pos.min(window_size) {
                return Err(Error::Malformed);
            }

            // Preload next `litlen_table` entry before refilling so load overlaps refill + copy.
            if bits < LITLEN_TABLEBITS as u32 {
                refill_fast(src, &mut in_pos, &mut bitbuf, &mut bits);
                entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
            } else {
                entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
                refill_fast(src, &mut in_pos, &mut bitbuf, &mut bits);
            }

            copy_match_deflate_fast(dst, out_pos, dist, length);
            out_pos += length;
        }
    }

    *in_pos_io = in_pos;
    *bitbuf_io = bitbuf;
    *bits_io = bits;
    *out_pos_io = out_pos;
    Ok(hit_eob)
}

/// Exact byte-by-byte tail/fallback Huffman decoder for the final bytes of a block or tiny inputs.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_huffman_tail(
    src: &[u8],
    in_pos_io: &mut usize,
    bitbuf_io: &mut u64,
    bits_io: &mut u32,
    dst: &mut [u8],
    out_pos_io: &mut usize,
    litlen_table: &[u32; LITLEN_TABLE_SIZE],
    offset_table: &[u32; OFFSET_TABLE_SIZE],
    window_size: usize,
) -> Result<(), Error> {
    let mut in_pos = *in_pos_io;
    let mut bitbuf = *bitbuf_io;
    let mut bits = *bits_io;
    let mut out_pos = *out_pos_io;

    loop {
        refill_slow(src, &mut in_pos, &mut bitbuf, &mut bits);

        let mut entry = litlen_table[(bitbuf as usize) & LITLEN_TABLEMASK];
        if (entry & HUFFDEC_EXCEPTIONAL) != 0 && (entry & HUFFDEC_SUBTABLE_POINTER) != 0 {
            if bits < LITLEN_TABLEBITS as u32 {
                return Err(Error::Malformed);
            }
            bitbuf >>= LITLEN_TABLEBITS;
            bits -= LITLEN_TABLEBITS as u32;
            let sub_start = ((entry >> 16) & 0x1FFF) as usize;
            let sub_mask = EXTRA_MASK[((entry >> 8) & 0xF) as usize];
            entry = litlen_table[sub_start + ((bitbuf as usize) & sub_mask)];
        }

        if (entry as i32) < 0 {
            let cw_len = entry & 0xFF;
            if bits < cw_len {
                return Err(Error::Malformed);
            }
            let count = ((entry >> 24) & 3) as usize;
            if out_pos + count > dst.len() {
                return Err(Error::OutputTooSmall);
            }
            bitbuf >>= cw_len;
            bits -= cw_len;
            dst[out_pos] = (entry >> 8) as u8;
            if count == 2 {
                dst[out_pos + 1] = (entry >> 16) as u8;
            }
            out_pos += count;
            continue;
        }

        if (entry & HUFFDEC_EXCEPTIONAL) != 0 {
            let cw_len = entry & 0xFF;
            if cw_len == 0 || bits < cw_len {
                return Err(Error::Malformed);
            }
            bitbuf >>= cw_len;
            bits -= cw_len;
            break;
        }

        let total_bits = entry & 0xFF;
        if bits < total_bits {
            return Err(Error::Malformed);
        }
        let saved_len = bitbuf;
        bitbuf >>= total_bits;
        bits -= total_bits;
        let length = (((entry >> 16) & 0x1FF) as usize)
            + ((saved_len.wrapping_shr(entry >> 25) as usize) & (((entry >> 8) & 0x1F) as usize));

        refill_slow(src, &mut in_pos, &mut bitbuf, &mut bits);

        let mut oentry = offset_table[(bitbuf as usize) & OFFSET_TABLEMASK];
        if (oentry as i32) < 0 {
            if bits < OFFSET_TABLEBITS as u32 {
                return Err(Error::Malformed);
            }
            bitbuf >>= OFFSET_TABLEBITS;
            bits -= OFFSET_TABLEBITS as u32;
            let sub_start = ((oentry >> 16) & 0x7FFF) as usize;
            let sub_mask = EXTRA_MASK[((oentry >> 8) & 0xF) as usize];
            oentry = offset_table[sub_start + ((bitbuf as usize) & sub_mask)];
        }

        let ototal_bits = oentry & 0xFF;
        if ototal_bits == 0 || bits < ototal_bits {
            return Err(Error::Malformed);
        }
        let saved_dist = bitbuf;
        bitbuf >>= ototal_bits;
        bits -= ototal_bits;
        let dist = ((oentry >> 16) as usize)
            + ((saved_dist.wrapping_shr((oentry >> 8) & 0xF) as usize)
                & EXTRA_MASK[((oentry >> 12) & 0xF) as usize]);

        if dist == 0 || dist > out_pos || dist > window_size {
            return Err(Error::Malformed);
        }
        if out_pos + length > dst.len() {
            return Err(Error::OutputTooSmall);
        }

        crate::lz4::copy_match_general(dst, out_pos, dist, length);
        out_pos += length;
    }

    *in_pos_io = in_pos;
    *bitbuf_io = bitbuf;
    *bits_io = bits;
    *out_pos_io = out_pos;
    Ok(())
}
