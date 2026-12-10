//! Pure-Rust, zero-steady-state-allocation, 1-shot RFC 8878 Zstandard decoder.
//!
//! Designed around a reusable [`ZstdScratch`] workspace (~144 KiB peak including the
//! retained 128 KiB literals buffer, zero `malloc` in steady state), a 4-stream interleaved
//! `u64` backward Huffman decoder, compile-time predefined FSE tables, and a fused FSE
//! sequence decode + execution fastloop that writes directly into `dst` (no ring buffer or
//! intermediate `Vec<Sequence>`).
//!
//! 100% `#![forbid(unsafe_code)]` and `no_std + alloc` compatible.

use alloc::vec::Vec;

#[cfg(test)]
mod tests;

/// RFC 8878 Zstandard frame magic number (little-endian `28 B5 2F FD`).
const ZSTD_MAGIC: u32 = 0xFD2F_B528;

/// Maximum uncompressed size of a single Zstandard block (128 KiB).
pub(crate) const MAX_BLOCK_SIZE: usize = 128 * 1024;

/// Padding slack appended to `literals_buf` so the sequence fastloop can perform wild
/// 16-byte / 32-byte copies without per-sequence end-of-literals checks.
const LITERALS_SLACK: usize = 64;

/// Maximum Huffman table accuracy log (RFC 8878 Section 4.2.1.3).
const HUF_MAX_LOG: usize = 11;
const HUF_TABLE_SIZE: usize = 1 << HUF_MAX_LOG; // 2048

/// Maximum FSE accuracy logs (RFC 8878 Section 3.1.1.3.2.2 & 4.2.1.2).
const LL_MAX_LOG: u8 = 9;
const OF_MAX_LOG: u8 = 8;
const ML_MAX_LOG: u8 = 9;
const HUF_FSE_MAX_LOG: u8 = 6;

const LL_MAX_SYMBOL: usize = 35;
const OF_MAX_SYMBOL: usize = 31;
const ML_MAX_SYMBOL: usize = 52;
const HUF_WEIGHT_MAX_SYMBOL: usize = 12;

/// Why [`decompress_into`] or [`validate_frame_header`] rejected a Zstandard frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Error {
    /// Output buffer is too small for the decoded payload.
    OutputTooSmall,
    /// Malformed frame header, block header, Huffman tree, FSE table, sequence, or trailing bytes.
    Malformed,
    /// RFC 8878 XXH64 content checksum mismatch.
    BadChecksum,
    /// Frame requires an external dictionary (`Dictionary_ID != 0`).
    UnsupportedDictionary,
    /// Declared window size exceeds the caller's cap.
    WindowTooLarge,
}

/// Parsed RFC 8878 frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameHeader {
    /// Byte offset where the first block header starts.
    pub(crate) header_len: usize,
    /// Effective window size in bytes.
    pub(crate) window_size: u64,
    /// Maximum allowed block size (`min(window_size, 128 KiB)`).
    pub(crate) block_max_size: usize,
    /// Declared `Frame_Content_Size`, if present.
    pub(crate) content_size: Option<u64>,
    /// Whether a 4-byte XXH64 content checksum follows the last block.
    pub(crate) has_checksum: bool,
}

/// Pre-baked sequence FSE table entry (8 bytes).
///
/// Combines the FSE state transition (`next_state`, `nb_bits`) with the symbol's
/// sequence baseline (`base_value`) and extra-bit count (`nb_add_bits`) so each sequence
/// step needs only one table load per stream.
#[derive(Debug, Clone, Copy, Default)]
struct SeqFseEntry {
    base_value: u32,
    next_state: u16,
    nb_add_bits: u8,
    nb_bits: u8,
}

/// FSE table entry for decoding FSE-compressed Huffman weights (max log 6 -> 64 entries).
#[derive(Debug, Clone, Copy, Default)]
struct HufFseEntry {
    next_state: u16,
    symbol: u8,
    nb_bits: u8,
}

/// Reusable workspace for Zstandard decompression (~14.5 KiB inline + up to 128 KiB
/// retained literals buffer). Zero heap allocations in steady state.
#[derive(Debug)]
pub(crate) struct ZstdScratch {
    ll_table: [SeqFseEntry; 1 << LL_MAX_LOG],
    of_table: [SeqFseEntry; 1 << OF_MAX_LOG],
    ml_table: [SeqFseEntry; 1 << ML_MAX_LOG],
    huf_table: [u16; HUF_TABLE_SIZE],
    huf_fse_table: [HufFseEntry; 1 << HUF_FSE_MAX_LOG],
    literals_buf: Vec<u8>,
    ll_log: u8,
    of_log: u8,
    ml_log: u8,
    ll_ready: bool,
    of_ready: bool,
    ml_ready: bool,
    huf_ready: bool,
}

impl Default for ZstdScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl ZstdScratch {
    /// Create a fresh workspace with an empty literals buffer (allocated lazily on first
    /// RLE/Huffman literals block).
    pub(crate) fn new() -> Self {
        Self {
            ll_table: [SeqFseEntry::default(); 1 << LL_MAX_LOG],
            of_table: [SeqFseEntry::default(); 1 << OF_MAX_LOG],
            ml_table: [SeqFseEntry::default(); 1 << ML_MAX_LOG],
            huf_table: [0u16; HUF_TABLE_SIZE],
            huf_fse_table: [HufFseEntry::default(); 1 << HUF_FSE_MAX_LOG],
            literals_buf: Vec::new(),
            ll_log: 0,
            of_log: 0,
            ml_log: 0,
            ll_ready: false,
            of_ready: false,
            ml_ready: false,
            huf_ready: false,
        }
    }

    #[inline]
    fn reset_frame(&mut self) {
        self.ll_ready = false;
        self.of_ready = false;
        self.ml_ready = false;
        self.huf_ready = false;
    }

    /// Ensure `literals_buf` has at least `len + LITERALS_SLACK` bytes without shrinking
    /// or reallocating once warmed to the peak literals size.
    #[inline]
    fn prepare_literals_buf(&mut self, len: usize) {
        let needed = len + LITERALS_SLACK;
        if self.literals_buf.len() < needed {
            let extra = needed - self.literals_buf.capacity();
            if extra > 0 {
                self.literals_buf.reserve_exact(extra);
            }
            self.literals_buf.resize(needed, 0);
        }
    }
}

// Compile-time check that `ZstdScratch` + max literals buffer stays well within 256 KiB.
const _: () =
    assert!(core::mem::size_of::<ZstdScratch>() + MAX_BLOCK_SIZE + LITERALS_SLACK <= 256 * 1024);

// ---------------------------------------------------------------------------
// RFC 8878 static tables & compile-time predefined FSE tables
// ---------------------------------------------------------------------------

const LL_BASELINE: [u32; 36] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64,
    128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];

const LL_EXTRA_BITS: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16,
];

const ML_BASELINE: [u32; 53] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027,
    2051, 4099, 8195, 16387, 32771, 65539,
];

const ML_EXTRA_BITS: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

const LL_DEFAULT_DIST: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];

const OF_DEFAULT_DIST: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];

const ML_DEFAULT_DIST: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];

#[derive(Clone, Copy)]
enum SeqKind {
    Ll,
    Of,
    Ml,
}

const fn seq_symbol_info(kind: SeqKind, sym: usize) -> (u32, u8) {
    match kind {
        SeqKind::Ll => (LL_BASELINE[sym], LL_EXTRA_BITS[sym]),
        SeqKind::Of => (1u32 << sym, sym as u8),
        SeqKind::Ml => (ML_BASELINE[sym], ML_EXTRA_BITS[sym]),
    }
}

const fn build_const_seq_fse<const N: usize>(
    dist: &[i16],
    table_log: u8,
    kind: SeqKind,
) -> [SeqFseEntry; N] {
    let table_size = 1usize << table_log;
    let table_mask = table_size - 1;
    let step = (table_size >> 1) + (table_size >> 3) + 3;
    let mut table_sym = [0u8; N];
    let mut sym_next = [0u16; 64];
    let mut high_threshold = table_size - 1;

    let mut s = 0;
    while s < dist.len() {
        let c = dist[s];
        if c == -1 {
            table_sym[high_threshold] = s as u8;
            high_threshold = high_threshold.wrapping_sub(1);
            sym_next[s] = 1;
        } else if c > 0 {
            sym_next[s] = c as u16;
        }
        s += 1;
    }

    let mut pos = 0usize;
    let mut s = 0;
    while s < dist.len() {
        let c = dist[s];
        if c > 0 {
            let mut k = 0;
            while k < c {
                table_sym[pos] = s as u8;
                pos = (pos + step) & table_mask;
                while pos > high_threshold {
                    pos = (pos + step) & table_mask;
                }
                k += 1;
            }
        }
        s += 1;
    }
    assert!(pos == 0);

    let mut out = [SeqFseEntry {
        base_value: 0,
        next_state: 0,
        nb_add_bits: 0,
        nb_bits: 0,
    }; N];
    let mut i = 0;
    while i < table_size {
        let sym = table_sym[i] as usize;
        let next_state = sym_next[sym] as usize;
        sym_next[sym] += 1;
        let high_bit = 31 - (next_state as u32).leading_zeros();
        let nb_bits = table_log - (high_bit as u8);
        let new_state_base = ((next_state << nb_bits) - table_size) as u16;
        let (base_value, nb_add_bits) = seq_symbol_info(kind, sym);
        out[i] = SeqFseEntry {
            base_value,
            next_state: new_state_base,
            nb_add_bits,
            nb_bits,
        };
        i += 1;
    }
    out
}

const PREDEFINED_LL_TABLE: [SeqFseEntry; 64] =
    build_const_seq_fse::<64>(&LL_DEFAULT_DIST, 6, SeqKind::Ll);
const PREDEFINED_OF_TABLE: [SeqFseEntry; 32] =
    build_const_seq_fse::<32>(&OF_DEFAULT_DIST, 5, SeqKind::Of);
const PREDEFINED_ML_TABLE: [SeqFseEntry; 64] =
    build_const_seq_fse::<64>(&ML_DEFAULT_DIST, 6, SeqKind::Ml);

// ---------------------------------------------------------------------------
// Frame header parsing & validation
// ---------------------------------------------------------------------------

/// Validate a Zstandard frame header before allocating [`ZstdScratch`].
///
/// Rejects skippable frames, bad magic, reserved bits, non-zero dictionary IDs,
/// `Frame_Content_Size` mismatching `expected_size` (when provided), and windows
/// exceeding `max_window`.
pub(crate) fn validate_frame_header(
    src: &[u8],
    expected_size: Option<usize>,
    max_window: usize,
) -> Result<FrameHeader, Error> {
    let Some((&magic_bytes, mut rest)) = src.split_first_chunk::<4>() else {
        return Err(Error::Malformed);
    };
    if u32::from_le_bytes(magic_bytes) != ZSTD_MAGIC {
        return Err(Error::Malformed);
    }

    let Some((&fhd, r)) = rest.split_first() else {
        return Err(Error::Malformed);
    };
    rest = r;

    let fcs_flag = fhd >> 6;
    let single_segment = (fhd & 0x20) != 0;
    // Bit 4 is Unused (ignored). Bit 3 is Reserved (must be 0).
    if (fhd & 0x08) != 0 {
        return Err(Error::Malformed);
    }
    let has_checksum = (fhd & 0x04) != 0;
    let dict_id_flag = fhd & 0x03;

    let mut window_size = 0u64;
    if !single_segment {
        let Some((&wd, r)) = rest.split_first() else {
            return Err(Error::Malformed);
        };
        rest = r;
        let exponent = u32::from(wd >> 3);
        let mantissa = u64::from(wd & 7);
        let base = 1u64 << (10 + exponent);
        window_size = base + (base >> 3) * mantissa;
    }

    let dict_len = [0usize, 1, 2, 4][usize::from(dict_id_flag)];
    if dict_len > 0 {
        let Some((dict_bytes, r)) = rest.split_at_checked(dict_len) else {
            return Err(Error::Malformed);
        };
        rest = r;
        let mut le = [0u8; 8];
        le[..dict_len].copy_from_slice(dict_bytes);
        if u64::from_le_bytes(le) != 0 {
            return Err(Error::UnsupportedDictionary);
        }
    }

    let fcs_len = match fcs_flag {
        0 if single_segment => 1,
        0 => 0,
        1 => 2,
        2 => 4,
        _ => 8,
    };

    let mut content_size = None;
    if fcs_len > 0 {
        let Some((fcs_bytes, r)) = rest.split_at_checked(fcs_len) else {
            return Err(Error::Malformed);
        };
        rest = r;
        let mut le = [0u8; 8];
        le[..fcs_len].copy_from_slice(fcs_bytes);
        let mut fcs = u64::from_le_bytes(le);
        if fcs_len == 2 {
            fcs += 256;
        }
        if let Some(exp) = expected_size
            && fcs != exp as u64
        {
            return Err(Error::Malformed);
        }
        content_size = Some(fcs);
        if single_segment {
            window_size = fcs;
        }
    }

    if window_size > max_window as u64 {
        return Err(Error::WindowTooLarge);
    }

    let block_max_size = window_size.min(MAX_BLOCK_SIZE as u64) as usize;
    let header_len = src.len() - rest.len();

    Ok(FrameHeader {
        header_len,
        window_size,
        block_max_size,
        content_size,
        has_checksum,
    })
}

// ---------------------------------------------------------------------------
// Public crate-internal entry points
// ---------------------------------------------------------------------------

/// Decode a single RFC 8878 Zstandard frame from `src` into `dst`, validating the header
/// against `max_window`. Returns the number of bytes written.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn decompress_into(
    src: &[u8],
    dst: &mut [u8],
    max_window: usize,
    scratch: &mut ZstdScratch,
) -> Result<usize, Error> {
    let hdr = validate_frame_header(src, None, max_window)?;
    decompress_parsed_into(src, dst, hdr, scratch)
}

/// Decode a Zstandard frame whose header has already been validated by
/// [`validate_frame_header`].
pub(crate) fn decompress_parsed_into(
    src: &[u8],
    dst: &mut [u8],
    hdr: FrameHeader,
    scratch: &mut ZstdScratch,
) -> Result<usize, Error> {
    if let Some(fcs) = hdr.content_size
        && fcs > dst.len() as u64
    {
        return Err(Error::OutputTooSmall);
    }

    scratch.reset_frame();
    let mut pos = hdr.header_len;
    let mut out_pos = 0usize;
    let mut rep = [1usize, 4, 8];

    loop {
        if pos + 3 > src.len() {
            return Err(Error::Malformed);
        }
        let bh =
            u32::from(src[pos]) | (u32::from(src[pos + 1]) << 8) | (u32::from(src[pos + 2]) << 16);
        pos += 3;

        let last_block = (bh & 1) != 0;
        let block_type = (bh >> 1) & 3;
        let block_size = (bh >> 3) as usize;

        match block_type {
            0 => {
                // Raw_Block
                if block_size > hdr.block_max_size {
                    return Err(Error::Malformed);
                }
                let Some(block_src) = src.get(pos..pos + block_size) else {
                    return Err(Error::Malformed);
                };
                pos += block_size;
                let Some(out_slice) = dst.get_mut(out_pos..out_pos + block_size) else {
                    return Err(Error::OutputTooSmall);
                };
                out_slice.copy_from_slice(block_src);
                out_pos += block_size;
            }
            1 => {
                // RLE_Block
                if block_size > hdr.block_max_size {
                    return Err(Error::Malformed);
                }
                let Some(&byte) = src.get(pos) else {
                    return Err(Error::Malformed);
                };
                pos += 1;
                let Some(out_slice) = dst.get_mut(out_pos..out_pos + block_size) else {
                    return Err(Error::OutputTooSmall);
                };
                out_slice.fill(byte);
                out_pos += block_size;
            }
            2 => {
                // Compressed_Block
                if block_size > hdr.block_max_size {
                    return Err(Error::Malformed);
                }
                let Some(block_src) = src.get(pos..pos + block_size) else {
                    return Err(Error::Malformed);
                };
                pos += block_size;
                let block_start = out_pos;
                out_pos = decode_compressed_block(
                    block_src,
                    dst,
                    out_pos,
                    hdr.window_size,
                    hdr.block_max_size,
                    &mut rep,
                    scratch,
                )?;
                if out_pos - block_start > hdr.block_max_size {
                    return Err(Error::Malformed);
                }
            }
            _ => {
                // Reserved block type (3)
                return Err(Error::Malformed);
            }
        }

        if last_block {
            break;
        }
    }

    if hdr.has_checksum {
        let Some((&ck_bytes, rest)) = src[pos..].split_first_chunk::<4>() else {
            return Err(Error::Malformed);
        };
        if !rest.is_empty() {
            return Err(Error::Malformed);
        }
        let expected_ck = u32::from_le_bytes(ck_bytes);
        let actual_ck = xxh64(&dst[..out_pos], 0) as u32;
        if actual_ck != expected_ck {
            return Err(Error::BadChecksum);
        }
    } else if pos != src.len() {
        return Err(Error::Malformed);
    }

    if let Some(fcs) = hdr.content_size
        && out_pos as u64 != fcs
    {
        return Err(Error::Malformed);
    }

    Ok(out_pos)
}

// ---------------------------------------------------------------------------
// Compressed block decoding: Literals + Sequences
// ---------------------------------------------------------------------------

enum LiteralsSource<'a> {
    Raw(&'a [u8]),
    Scratch(usize),
}

fn decode_compressed_block(
    block_src: &[u8],
    dst: &mut [u8],
    out_pos: usize,
    window_size: u64,
    block_max_size: usize,
    rep: &mut [usize; 3],
    scratch: &mut ZstdScratch,
) -> Result<usize, Error> {
    if block_src.is_empty() {
        return Err(Error::Malformed);
    }
    let (lit_source, seq_offset) = decode_literals(block_src, block_max_size, scratch)?;
    let seq_src = &block_src[seq_offset..];
    match lit_source {
        LiteralsSource::Raw(lits) => decode_sequences(
            seq_src,
            lits,
            lits.len(),
            dst,
            out_pos,
            window_size,
            block_max_size,
            rep,
            scratch,
        ),
        LiteralsSource::Scratch(lit_len) => {
            // Split borrow: `scratch.literals_buf` holds the decoded literals (with +64B slack),
            // while `decode_sequences` updates FSE tables in `scratch`.
            // To keep borrows completely clean and zero-copy, parse sequence headers first,
            // then borrow `&scratch.literals_buf` alongside `&scratch.{ll,of,ml}_table`.
            decode_sequences_scratch_lits(
                seq_src,
                lit_len,
                dst,
                out_pos,
                window_size,
                block_max_size,
                rep,
                scratch,
            )
        }
    }
}

fn decode_literals<'a>(
    src: &'a [u8],
    block_max_size: usize,
    scratch: &mut ZstdScratch,
) -> Result<(LiteralsSource<'a>, usize), Error> {
    let b0 = src[0];
    let lit_type = b0 & 3;
    let size_format = (b0 >> 2) & 3;

    match lit_type {
        0 | 1 => {
            // Raw (0) or RLE (1)
            let (regen_size, hdr_len) = match size_format {
                0 | 2 => ((b0 >> 3) as usize, 1),
                1 => {
                    if src.len() < 2 {
                        return Err(Error::Malformed);
                    }
                    let v = u16::from_le_bytes([src[0], src[1]]);
                    ((v >> 4) as usize, 2)
                }
                _ => {
                    if src.len() < 3 {
                        return Err(Error::Malformed);
                    }
                    let v =
                        u32::from(src[0]) | (u32::from(src[1]) << 8) | (u32::from(src[2]) << 16);
                    ((v >> 4) as usize, 3)
                }
            };
            if regen_size > block_max_size {
                return Err(Error::Malformed);
            }
            if lit_type == 0 {
                let end = hdr_len + regen_size;
                let Some(lits) = src.get(hdr_len..end) else {
                    return Err(Error::Malformed);
                };
                Ok((LiteralsSource::Raw(lits), end))
            } else {
                let Some(&byte) = src.get(hdr_len) else {
                    return Err(Error::Malformed);
                };
                scratch.prepare_literals_buf(regen_size);
                scratch.literals_buf[..regen_size].fill(byte);
                Ok((LiteralsSource::Scratch(regen_size), hdr_len + 1))
            }
        }
        2 | 3 => {
            // Compressed (2) or Treeless (3)
            let (single_stream, regen_size, comp_size, hdr_len) = match size_format {
                0 | 1 => {
                    if src.len() < 3 {
                        return Err(Error::Malformed);
                    }
                    let v =
                        u32::from(src[0]) | (u32::from(src[1]) << 8) | (u32::from(src[2]) << 16);
                    let regen = ((v >> 4) & 0x3FF) as usize;
                    let comp = ((v >> 14) & 0x3FF) as usize;
                    (size_format == 0, regen, comp, 3)
                }
                2 => {
                    if src.len() < 4 {
                        return Err(Error::Malformed);
                    }
                    let v = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                    let regen = ((v >> 4) & 0x3FFF) as usize;
                    let comp = ((v >> 18) & 0x3FFF) as usize;
                    (false, regen, comp, 4)
                }
                _ => {
                    if src.len() < 5 {
                        return Err(Error::Malformed);
                    }
                    let v = u64::from(src[0])
                        | (u64::from(src[1]) << 8)
                        | (u64::from(src[2]) << 16)
                        | (u64::from(src[3]) << 24)
                        | (u64::from(src[4]) << 32);
                    let regen = ((v >> 4) & 0x3FFFF) as usize;
                    let comp = ((v >> 22) & 0x3FFFF) as usize;
                    (false, regen, comp, 5)
                }
            };

            if regen_size > block_max_size {
                return Err(Error::Malformed);
            }
            let end = hdr_len + comp_size;
            let Some(mut comp_data) = src.get(hdr_len..end) else {
                return Err(Error::Malformed);
            };

            if lit_type == 2 {
                let tree_bytes = decode_huffman_tree(comp_data, scratch)?;
                comp_data = &comp_data[tree_bytes..];
                scratch.huf_ready = true;
            } else if !scratch.huf_ready {
                return Err(Error::Malformed);
            }

            scratch.prepare_literals_buf(regen_size);
            if single_stream {
                huf_decode_1stream(
                    comp_data,
                    &mut scratch.literals_buf[..regen_size],
                    &scratch.huf_table,
                )?;
            } else {
                huf_decode_4streams(
                    comp_data,
                    &mut scratch.literals_buf[..regen_size],
                    &scratch.huf_table,
                )?;
            }

            Ok((LiteralsSource::Scratch(regen_size), end))
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Backward u64 bitstream reader
// ---------------------------------------------------------------------------

struct BackBitReader<'a> {
    src: &'a [u8],
    ptr: usize,
    container: u64,
    bits_consumed: u32,
}

impl<'a> BackBitReader<'a> {
    #[inline(always)]
    fn new(src: &'a [u8]) -> Result<Self, Error> {
        let len = src.len();
        if len == 0 {
            return Err(Error::Malformed);
        }
        let last = src[len - 1];
        if last == 0 {
            return Err(Error::Malformed);
        }
        let pad_bits = last.leading_zeros() + 1;
        if len >= 8 {
            let ptr = len - 8;
            let chunk: [u8; 8] = src[ptr..len].try_into().unwrap();
            Ok(Self {
                src,
                ptr,
                container: u64::from_le_bytes(chunk),
                bits_consumed: pad_bits,
            })
        } else {
            let mut buf = [0u8; 8];
            buf[..len].copy_from_slice(src);
            Ok(Self {
                src,
                ptr: 0,
                container: u64::from_le_bytes(buf),
                bits_consumed: ((8 - len) as u32) * 8 + pad_bits,
            })
        }
    }

    /// Read `n` bits (`0 <= n <= 32`) without reloading.
    #[inline(always)]
    fn read_bits_unchecked(&mut self, n: u8) -> u32 {
        let val = ((self.container << (self.bits_consumed & 63)) >> (63 - n)) >> 1;
        self.bits_consumed += u32::from(n);
        val as u32
    }

    /// Branchless fast reload when `self.ptr >= 8`.
    #[inline(always)]
    fn reload_fast(&mut self) {
        let bytes = (self.bits_consumed >> 3) as usize;
        self.ptr -= bytes;
        self.bits_consumed &= 7;
        let chunk: [u8; 8] = self.src[self.ptr..self.ptr + 8].try_into().unwrap();
        self.container = u64::from_le_bytes(chunk);
    }

    /// General reload handling both `ptr >= 8` and the final `< 8` bytes.
    /// Returns `false` if the stream has overflowed (`bits_consumed > 64` at `ptr == 0`).
    #[inline(always)]
    fn reload(&mut self) -> bool {
        if self.bits_consumed > 64 {
            return false;
        }
        let bytes = (self.bits_consumed >> 3) as usize;
        if self.ptr >= bytes {
            self.ptr -= bytes;
            self.bits_consumed &= 7;
            if self.src.len() >= 8 {
                let chunk: [u8; 8] = self.src[self.ptr..self.ptr + 8].try_into().unwrap();
                self.container = u64::from_le_bytes(chunk);
            }
            true
        } else {
            self.bits_consumed -= (self.ptr as u32) * 8;
            self.ptr = 0;
            if self.src.len() >= 8 {
                let chunk: [u8; 8] = self.src[0..8].try_into().unwrap();
                self.container = u64::from_le_bytes(chunk);
            }
            true
        }
    }

    /// Total unread bits remaining in the bitstream (may be negative after an over-read).
    #[inline(always)]
    fn bits_remaining(&self) -> isize {
        (self.ptr as isize) * 8 + (64 - self.bits_consumed as isize)
    }

    /// Verify that all bits in the bitstream were consumed exactly.
    #[inline(always)]
    fn is_exact_end(&self) -> bool {
        self.bits_remaining() == 0
    }
}

// ---------------------------------------------------------------------------
// Huffman tree decoding & 1-stream / 4-stream interleaved decoders
// ---------------------------------------------------------------------------

fn decode_huffman_tree(src: &[u8], scratch: &mut ZstdScratch) -> Result<usize, Error> {
    let Some(&header_byte) = src.first() else {
        return Err(Error::Malformed);
    };

    let mut weights = [0u8; 256];
    let (num_weights, consumed) = if header_byte >= 128 {
        // Direct 4-bit weights
        let n = (header_byte - 127) as usize; // 1..=128
        let byte_len = n.div_ceil(2);
        let Some(data) = src.get(1..1 + byte_len) else {
            return Err(Error::Malformed);
        };
        for i in 0..n {
            let b = data[i >> 1];
            weights[i] = if (i & 1) == 0 { b >> 4 } else { b & 0x0F };
        }
        (n, 1 + byte_len)
    } else {
        // FSE-compressed weights
        let comp_size = header_byte as usize;
        let Some(fse_data) = src.get(1..1 + comp_size) else {
            return Err(Error::Malformed);
        };
        let (table_log, hdr_bytes) =
            read_fse_huf_weights_table(fse_data, &mut scratch.huf_fse_table)?;
        let stream = &fse_data[hdr_bytes..];
        let mut br = BackBitReader::new(stream)?;
        if br.bits_remaining() < 2 * (table_log as isize) {
            return Err(Error::Malformed);
        }
        let mut state1 = br.read_bits_unchecked(table_log) as usize;
        let mut state2 = br.read_bits_unchecked(table_log) as usize;
        if !br.reload() {
            return Err(Error::Malformed);
        }

        let mut n = 0usize;
        let table = &scratch.huf_fse_table;
        loop {
            if n >= 255 {
                return Err(Error::Malformed);
            }
            let e1 = table[state1];
            weights[n] = e1.symbol;
            n += 1;
            if br.bits_remaining() < e1.nb_bits as isize {
                if n >= 255 {
                    return Err(Error::Malformed);
                }
                weights[n] = table[state2].symbol;
                n += 1;
                break;
            }
            state1 = e1.next_state as usize + br.read_bits_unchecked(e1.nb_bits) as usize;
            if !br.reload() {
                return Err(Error::Malformed);
            }

            if n >= 255 {
                return Err(Error::Malformed);
            }
            let e2 = table[state2];
            weights[n] = e2.symbol;
            n += 1;
            if br.bits_remaining() < e2.nb_bits as isize {
                if n >= 255 {
                    return Err(Error::Malformed);
                }
                weights[n] = table[state1].symbol;
                n += 1;
                break;
            }
            state2 = e2.next_state as usize + br.read_bits_unchecked(e2.nb_bits) as usize;
            if !br.reload() {
                return Err(Error::Malformed);
            }
        }
        (n, 1 + comp_size)
    };

    if num_weights == 0 || num_weights > 255 {
        return Err(Error::Malformed);
    }

    // Reconstruct the implicit last weight and verify Kraft inequality.
    let mut weight_sum = 0u32;
    let mut rank_count = [0usize; HUF_MAX_LOG + 1];
    for &w in &weights[..num_weights] {
        if w as usize > HUF_MAX_LOG {
            return Err(Error::Malformed);
        }
        if w > 0 {
            weight_sum += 1u32 << (w - 1);
            rank_count[w as usize] += 1;
        }
    }
    if weight_sum == 0 {
        return Err(Error::Malformed);
    }

    let table_log = (32 - weight_sum.leading_zeros()) as usize;
    if table_log == 0 || table_log > HUF_MAX_LOG {
        return Err(Error::Malformed);
    }
    let leftover = (1u32 << table_log) - weight_sum;
    if !leftover.is_power_of_two() {
        return Err(Error::Malformed);
    }
    let last_weight = leftover.trailing_zeros() as u8 + 1;
    if last_weight as usize > HUF_MAX_LOG {
        return Err(Error::Malformed);
    }
    weights[num_weights] = last_weight;
    rank_count[last_weight as usize] += 1;
    let total_symbols = num_weights + 1;

    // Build flat 11-bit canonical lookup table (2048 entries, 4 KiB).
    // Entry layout: `(symbol << 8) | num_bits`.
    let scale = HUF_MAX_LOG - table_log;
    let mut rank_idx = [0usize; HUF_MAX_LOG + 2];
    let mut idx = 0usize;
    for w in 1..=HUF_MAX_LOG {
        rank_idx[w] = idx;
        idx += rank_count[w] << (w - 1 + scale);
    }
    if idx != HUF_TABLE_SIZE {
        return Err(Error::Malformed);
    }

    let huf_table = &mut scratch.huf_table;
    for (sym, &w) in weights[..total_symbols].iter().enumerate() {
        if w > 0 {
            let nb = (table_log + 1 - w as usize) as u16;
            let entry = ((sym as u16) << 8) | nb;
            let span = 1usize << (HUF_MAX_LOG - nb as usize);
            let start = rank_idx[w as usize];
            rank_idx[w as usize] = start + span;
            huf_table[start..start + span].fill(entry);
        }
    }

    Ok(consumed)
}

/// Decode a 1-stream Huffman literals block into `dst`.
fn huf_decode_1stream(
    src: &[u8],
    dst: &mut [u8],
    table: &[u16; HUF_TABLE_SIZE],
) -> Result<(), Error> {
    let mut br = BackBitReader::new(src)?;
    let mut op = 0usize;
    let out_len = dst.len();

    // Fast loop: 4 symbols per reload while `ptr >= 8` and `op + 4 <= out_len`.
    // Each symbol consumes <= 11 bits, so 4 symbols consume <= 44 bits; after reload
    // `bits_consumed <= 7`, so `7 + 44 = 51 <= 64`.
    while br.ptr >= 8 && op + 4 <= out_len {
        let mut c = br.container << (br.bits_consumed & 63);
        let e0 = table[(c >> 53) as usize];
        let nb0 = (e0 & 0xFF) as u32;
        c <<= nb0;
        let e1 = table[(c >> 53) as usize];
        let nb1 = (e1 & 0xFF) as u32;
        c <<= nb1;
        let e2 = table[(c >> 53) as usize];
        let nb2 = (e2 & 0xFF) as u32;
        c <<= nb2;
        let e3 = table[(c >> 53) as usize];
        let nb3 = (e3 & 0xFF) as u32;

        dst[op] = (e0 >> 8) as u8;
        dst[op + 1] = (e1 >> 8) as u8;
        dst[op + 2] = (e2 >> 8) as u8;
        dst[op + 3] = (e3 >> 8) as u8;
        op += 4;

        br.bits_consumed += nb0 + nb1 + nb2 + nb3;
        br.reload_fast();
    }

    huf_decode_tail(&mut br, &mut dst[op..], table)
}

/// Finish decoding a single Huffman stream safely to exact end-of-stream.
#[inline]
fn huf_decode_tail(
    br: &mut BackBitReader<'_>,
    dst: &mut [u8],
    table: &[u16; HUF_TABLE_SIZE],
) -> Result<(), Error> {
    for out_byte in dst.iter_mut() {
        if !br.reload() {
            return Err(Error::Malformed);
        }
        let c = br.container << (br.bits_consumed & 63);
        let entry = table[(c >> 53) as usize];
        let nb = (entry & 0xFF) as u32;
        if br.bits_remaining() < nb as isize {
            return Err(Error::Malformed);
        }
        *out_byte = (entry >> 8) as u8;
        br.bits_consumed += nb;
    }
    if !br.is_exact_end() {
        return Err(Error::Malformed);
    }
    Ok(())
}

/// Decode a 4-stream Huffman literals block into `dst`, interleaving all 4 independent
/// `u64` bit-containers in one hot loop so the CPU overlaps all 4 table-lookup chains.
fn huf_decode_4streams(
    src: &[u8],
    dst: &mut [u8],
    table: &[u16; HUF_TABLE_SIZE],
) -> Result<(), Error> {
    if src.len() < 6 {
        return Err(Error::Malformed);
    }
    let s1 = u16::from_le_bytes([src[0], src[1]]) as usize;
    let s2 = u16::from_le_bytes([src[2], src[3]]) as usize;
    let s3 = u16::from_le_bytes([src[4], src[5]]) as usize;
    let streams_data = &src[6..];
    let sum = s1
        .checked_add(s2)
        .and_then(|v| v.checked_add(s3))
        .ok_or(Error::Malformed)?;
    if sum >= streams_data.len() {
        return Err(Error::Malformed);
    }

    let in0 = &streams_data[..s1];
    let in1 = &streams_data[s1..s1 + s2];
    let in2 = &streams_data[s1 + s2..sum];
    let in3 = &streams_data[sum..];

    let total = dst.len();
    let part = total.div_ceil(4);
    if 3 * part > total {
        return Err(Error::Malformed);
    }

    let (d0, rest) = dst.split_at_mut(part);
    let (d1, rest) = rest.split_at_mut(part);
    let (d2, d3) = rest.split_at_mut(part);

    let mut b0 = BackBitReader::new(in0)?;
    let mut b1 = BackBitReader::new(in1)?;
    let mut b2 = BackBitReader::new(in2)?;
    let mut b3 = BackBitReader::new(in3)?;

    let mut op = 0usize;
    let fast_limit = d3.len();

    // Hot 4-stream interleaved x 4-unrolled loop (16 output bytes per reload cycle).
    while op + 4 <= fast_limit && b0.ptr >= 8 && b1.ptr >= 8 && b2.ptr >= 8 && b3.ptr >= 8 {
        let mut c0 = b0.container << (b0.bits_consumed & 63);
        let mut c1 = b1.container << (b1.bits_consumed & 63);
        let mut c2 = b2.container << (b2.bits_consumed & 63);
        let mut c3 = b3.container << (b3.bits_consumed & 63);

        // Symbol 0 across all 4 streams
        let e00 = table[(c0 >> 53) as usize];
        let e10 = table[(c1 >> 53) as usize];
        let e20 = table[(c2 >> 53) as usize];
        let e30 = table[(c3 >> 53) as usize];
        let n00 = (e00 & 0xFF) as u32;
        let n10 = (e10 & 0xFF) as u32;
        let n20 = (e20 & 0xFF) as u32;
        let n30 = (e30 & 0xFF) as u32;
        c0 <<= n00;
        c1 <<= n10;
        c2 <<= n20;
        c3 <<= n30;

        // Symbol 1
        let e01 = table[(c0 >> 53) as usize];
        let e11 = table[(c1 >> 53) as usize];
        let e21 = table[(c2 >> 53) as usize];
        let e31 = table[(c3 >> 53) as usize];
        let n01 = (e01 & 0xFF) as u32;
        let n11 = (e11 & 0xFF) as u32;
        let n21 = (e21 & 0xFF) as u32;
        let n31 = (e31 & 0xFF) as u32;
        c0 <<= n01;
        c1 <<= n11;
        c2 <<= n21;
        c3 <<= n31;

        // Symbol 2
        let e02 = table[(c0 >> 53) as usize];
        let e12 = table[(c1 >> 53) as usize];
        let e22 = table[(c2 >> 53) as usize];
        let e32 = table[(c3 >> 53) as usize];
        let n02 = (e02 & 0xFF) as u32;
        let n12 = (e12 & 0xFF) as u32;
        let n22 = (e22 & 0xFF) as u32;
        let n32 = (e32 & 0xFF) as u32;
        c0 <<= n02;
        c1 <<= n12;
        c2 <<= n22;
        c3 <<= n32;

        // Symbol 3
        let e03 = table[(c0 >> 53) as usize];
        let e13 = table[(c1 >> 53) as usize];
        let e23 = table[(c2 >> 53) as usize];
        let e33 = table[(c3 >> 53) as usize];
        let n03 = (e03 & 0xFF) as u32;
        let n13 = (e13 & 0xFF) as u32;
        let n23 = (e23 & 0xFF) as u32;
        let n33 = (e33 & 0xFF) as u32;

        d0[op..op + 4].copy_from_slice(&[
            (e00 >> 8) as u8,
            (e01 >> 8) as u8,
            (e02 >> 8) as u8,
            (e03 >> 8) as u8,
        ]);
        d1[op..op + 4].copy_from_slice(&[
            (e10 >> 8) as u8,
            (e11 >> 8) as u8,
            (e12 >> 8) as u8,
            (e13 >> 8) as u8,
        ]);
        d2[op..op + 4].copy_from_slice(&[
            (e20 >> 8) as u8,
            (e21 >> 8) as u8,
            (e22 >> 8) as u8,
            (e23 >> 8) as u8,
        ]);
        d3[op..op + 4].copy_from_slice(&[
            (e30 >> 8) as u8,
            (e31 >> 8) as u8,
            (e32 >> 8) as u8,
            (e33 >> 8) as u8,
        ]);
        op += 4;

        b0.bits_consumed += n00 + n01 + n02 + n03;
        b1.bits_consumed += n10 + n11 + n12 + n13;
        b2.bits_consumed += n20 + n21 + n22 + n23;
        b3.bits_consumed += n30 + n31 + n32 + n33;
        b0.reload_fast();
        b1.reload_fast();
        b2.reload_fast();
        b3.reload_fast();
    }

    huf_decode_tail(&mut b0, &mut d0[op..], table)?;
    huf_decode_tail(&mut b1, &mut d1[op..], table)?;
    huf_decode_tail(&mut b2, &mut d2[op..], table)?;
    huf_decode_tail(&mut b3, &mut d3[op..], table)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// FSE distribution reading & table construction (RFC 8878 Section 4.1.1)
// ---------------------------------------------------------------------------

/// Read an FSE normalized-count header from the start of `src`.
/// Returns `(accuracy_log, num_symbols, bytes_consumed)`.
fn read_fse_norm_counts(
    src: &[u8],
    max_symbol: usize,
    max_log: u8,
    counts: &mut [i16],
) -> Result<(u8, usize, usize), Error> {
    if src.is_empty() {
        return Err(Error::Malformed);
    }

    let mut byte_pos = 0usize;
    let mut bit_buf = 0u64;
    let mut bit_count_in_buf = 0u32;

    macro_rules! refill {
        () => {
            while bit_count_in_buf <= 56 && byte_pos < src.len() {
                bit_buf |= u64::from(src[byte_pos]) << bit_count_in_buf;
                byte_pos += 1;
                bit_count_in_buf += 8;
            }
        };
    }

    refill!();
    if bit_count_in_buf < 4 {
        return Err(Error::Malformed);
    }
    let accuracy_log = ((bit_buf & 0x0F) as u8) + 5;
    bit_buf >>= 4;
    bit_count_in_buf -= 4;
    let mut total_bits_read = 4usize;

    if accuracy_log > max_log {
        return Err(Error::Malformed);
    }

    let mut remaining = (1i32 << accuracy_log) + 1;
    let mut threshold = 1i32 << accuracy_log;
    let mut nb_bits = u32::from(accuracy_log) + 1;
    let mut sym = 0usize;
    let mut previous0 = false;

    while remaining > 1 && sym <= max_symbol {
        if previous0 {
            loop {
                refill!();
                if bit_count_in_buf < 2 {
                    return Err(Error::Malformed);
                }
                let repeat = (bit_buf & 3) as usize;
                bit_buf >>= 2;
                bit_count_in_buf -= 2;
                total_bits_read += 2;
                let end = sym + repeat;
                if end > max_symbol + 1 {
                    return Err(Error::Malformed);
                }
                counts[sym..end].fill(0);
                sym = end;
                if repeat < 3 {
                    break;
                }
            }
            if sym > max_symbol {
                break;
            }
        }

        refill!();
        let max_val = (2 * threshold - 1) - remaining;
        let small_bits = nb_bits - 1;
        if bit_count_in_buf < small_bits {
            return Err(Error::Malformed);
        }
        let small_mask = (1u64 << small_bits) - 1;
        let val = (bit_buf & small_mask) as i32;
        let count = if val < max_val {
            bit_buf >>= small_bits;
            bit_count_in_buf -= small_bits;
            total_bits_read += small_bits as usize;
            val - 1
        } else {
            if bit_count_in_buf < nb_bits {
                return Err(Error::Malformed);
            }
            let full_mask = (1u64 << nb_bits) - 1;
            let mut full_val = (bit_buf & full_mask) as i32;
            bit_buf >>= nb_bits;
            bit_count_in_buf -= nb_bits;
            total_bits_read += nb_bits as usize;
            if full_val >= threshold {
                full_val -= max_val;
            }
            full_val - 1
        };

        remaining -= count.abs();
        if remaining < 1 {
            return Err(Error::Malformed);
        }
        counts[sym] = count as i16;
        sym += 1;
        previous0 = count == 0;

        while remaining < threshold {
            nb_bits -= 1;
            threshold >>= 1;
        }
    }

    if remaining != 1 {
        return Err(Error::Malformed);
    }

    let bytes_consumed = total_bits_read.div_ceil(8);
    if bytes_consumed > src.len() {
        return Err(Error::Malformed);
    }
    Ok((accuracy_log, sym, bytes_consumed))
}

fn read_fse_huf_weights_table(
    src: &[u8],
    table: &mut [HufFseEntry; 1 << HUF_FSE_MAX_LOG],
) -> Result<(u8, usize), Error> {
    let mut counts = [0i16; HUF_WEIGHT_MAX_SYMBOL + 1];
    let (table_log, num_syms, bytes_consumed) =
        read_fse_norm_counts(src, HUF_WEIGHT_MAX_SYMBOL, HUF_FSE_MAX_LOG, &mut counts)?;

    let table_size = 1usize << table_log;
    let table_mask = table_size - 1;
    let step = (table_size >> 1) + (table_size >> 3) + 3;
    let mut table_sym = [0u8; 1 << HUF_FSE_MAX_LOG];
    let mut sym_next = [0u16; HUF_WEIGHT_MAX_SYMBOL + 1];
    let mut high_threshold = table_size - 1;

    for (s, &c) in counts[..num_syms].iter().enumerate() {
        if c == -1 {
            table_sym[high_threshold] = s as u8;
            high_threshold = high_threshold.wrapping_sub(1);
            sym_next[s] = 1;
        } else if c > 0 {
            sym_next[s] = c as u16;
        }
    }

    let mut pos = 0usize;
    for (s, &c) in counts[..num_syms].iter().enumerate() {
        if c > 0 {
            for _ in 0..c {
                table_sym[pos] = s as u8;
                pos = (pos + step) & table_mask;
                while pos > high_threshold {
                    pos = (pos + step) & table_mask;
                }
            }
        }
    }
    if pos != 0 {
        return Err(Error::Malformed);
    }

    for i in 0..table_size {
        let sym = table_sym[i] as usize;
        let next_state = sym_next[sym] as usize;
        sym_next[sym] += 1;
        let high_bit = 31 - (next_state as u32).leading_zeros();
        let nb_bits = table_log - high_bit as u8;
        let new_state_base = ((next_state << nb_bits) - table_size) as u16;
        table[i] = HufFseEntry {
            next_state: new_state_base,
            symbol: sym as u8,
            nb_bits,
        };
    }

    Ok((table_log, bytes_consumed))
}

fn read_seq_fse_table(
    src: &[u8],
    max_symbol: usize,
    max_log: u8,
    kind: SeqKind,
    table: &mut [SeqFseEntry],
) -> Result<(u8, usize), Error> {
    let mut counts = [0i16; 64];
    let (table_log, num_syms, bytes_consumed) =
        read_fse_norm_counts(src, max_symbol, max_log, &mut counts)?;

    let table_size = 1usize << table_log;
    let table_mask = table_size - 1;
    let step = (table_size >> 1) + (table_size >> 3) + 3;
    let mut table_sym = [0u8; 512];
    let mut sym_next = [0u16; 64];
    let mut high_threshold = table_size - 1;

    for (s, &c) in counts[..num_syms].iter().enumerate() {
        if c == -1 {
            table_sym[high_threshold] = s as u8;
            high_threshold = high_threshold.wrapping_sub(1);
            sym_next[s] = 1;
        } else if c > 0 {
            sym_next[s] = c as u16;
        }
    }

    let mut pos = 0usize;
    for (s, &c) in counts[..num_syms].iter().enumerate() {
        if c > 0 {
            for _ in 0..c {
                table_sym[pos] = s as u8;
                pos = (pos + step) & table_mask;
                while pos > high_threshold {
                    pos = (pos + step) & table_mask;
                }
            }
        }
    }
    if pos != 0 {
        return Err(Error::Malformed);
    }

    for i in 0..table_size {
        let sym = table_sym[i] as usize;
        let next_state = sym_next[sym] as usize;
        sym_next[sym] += 1;
        let high_bit = 31 - (next_state as u32).leading_zeros();
        let nb_bits = table_log - high_bit as u8;
        let new_state_base = ((next_state << nb_bits) - table_size) as u16;
        let (base_value, nb_add_bits) = seq_symbol_info(kind, sym);
        table[i] = SeqFseEntry {
            base_value,
            next_state: new_state_base,
            nb_add_bits,
            nb_bits,
        };
    }

    Ok((table_log, bytes_consumed))
}

// ---------------------------------------------------------------------------
// Sequences header parsing & fused FSE decode + execution fastloop
// ---------------------------------------------------------------------------

/// Parse the sequences header and update FSE tables in `scratch`.
/// Returns `(num_sequences, bitstream_offset)`.
fn parse_sequences_header(src: &[u8], scratch: &mut ZstdScratch) -> Result<(usize, usize), Error> {
    let Some(&b0) = src.first() else {
        return Err(Error::Malformed);
    };
    let (num_seq, mut pos) = if b0 == 0 {
        if src.len() != 1 {
            return Err(Error::Malformed);
        }
        return Ok((0, 1));
    } else if b0 < 128 {
        (b0 as usize, 1)
    } else if b0 < 255 {
        if src.len() < 2 {
            return Err(Error::Malformed);
        }
        ((((b0 - 128) as usize) << 8) + src[1] as usize, 2)
    } else {
        if src.len() < 3 {
            return Err(Error::Malformed);
        }
        (src[1] as usize + ((src[2] as usize) << 8) + 0x7F00, 3)
    };

    let Some(&modes) = src.get(pos) else {
        return Err(Error::Malformed);
    };
    pos += 1;
    // Reserved bits [1..0] must be 0.
    if (modes & 3) != 0 {
        return Err(Error::Malformed);
    }

    let ll_mode = (modes >> 6) & 3;
    let of_mode = (modes >> 4) & 3;
    let ml_mode = (modes >> 2) & 3;

    // 1. Literals Length table
    match ll_mode {
        0 => {
            scratch.ll_table[..64].copy_from_slice(&PREDEFINED_LL_TABLE);
            scratch.ll_log = 6;
            scratch.ll_ready = true;
        }
        1 => {
            let Some(&sym) = src.get(pos) else {
                return Err(Error::Malformed);
            };
            pos += 1;
            if sym as usize > LL_MAX_SYMBOL {
                return Err(Error::Malformed);
            }
            let (base_value, nb_add_bits) = seq_symbol_info(SeqKind::Ll, sym as usize);
            scratch.ll_table[0] = SeqFseEntry {
                base_value,
                next_state: 0,
                nb_add_bits,
                nb_bits: 0,
            };
            scratch.ll_log = 0;
            scratch.ll_ready = true;
        }
        2 => {
            let (log, n) = read_seq_fse_table(
                &src[pos..],
                LL_MAX_SYMBOL,
                LL_MAX_LOG,
                SeqKind::Ll,
                &mut scratch.ll_table,
            )?;
            pos += n;
            scratch.ll_log = log;
            scratch.ll_ready = true;
        }
        _ => {
            if !scratch.ll_ready {
                return Err(Error::Malformed);
            }
        }
    }

    // 2. Offset table
    match of_mode {
        0 => {
            scratch.of_table[..32].copy_from_slice(&PREDEFINED_OF_TABLE);
            scratch.of_log = 5;
            scratch.of_ready = true;
        }
        1 => {
            let Some(&sym) = src.get(pos) else {
                return Err(Error::Malformed);
            };
            pos += 1;
            if sym as usize > OF_MAX_SYMBOL {
                return Err(Error::Malformed);
            }
            let (base_value, nb_add_bits) = seq_symbol_info(SeqKind::Of, sym as usize);
            scratch.of_table[0] = SeqFseEntry {
                base_value,
                next_state: 0,
                nb_add_bits,
                nb_bits: 0,
            };
            scratch.of_log = 0;
            scratch.of_ready = true;
        }
        2 => {
            let (log, n) = read_seq_fse_table(
                &src[pos..],
                OF_MAX_SYMBOL,
                OF_MAX_LOG,
                SeqKind::Of,
                &mut scratch.of_table,
            )?;
            pos += n;
            scratch.of_log = log;
            scratch.of_ready = true;
        }
        _ => {
            if !scratch.of_ready {
                return Err(Error::Malformed);
            }
        }
    }

    // 3. Match Length table
    match ml_mode {
        0 => {
            scratch.ml_table[..64].copy_from_slice(&PREDEFINED_ML_TABLE);
            scratch.ml_log = 6;
            scratch.ml_ready = true;
        }
        1 => {
            let Some(&sym) = src.get(pos) else {
                return Err(Error::Malformed);
            };
            pos += 1;
            if sym as usize > ML_MAX_SYMBOL {
                return Err(Error::Malformed);
            }
            let (base_value, nb_add_bits) = seq_symbol_info(SeqKind::Ml, sym as usize);
            scratch.ml_table[0] = SeqFseEntry {
                base_value,
                next_state: 0,
                nb_add_bits,
                nb_bits: 0,
            };
            scratch.ml_log = 0;
            scratch.ml_ready = true;
        }
        2 => {
            let (log, n) = read_seq_fse_table(
                &src[pos..],
                ML_MAX_SYMBOL,
                ML_MAX_LOG,
                SeqKind::Ml,
                &mut scratch.ml_table,
            )?;
            pos += n;
            scratch.ml_log = log;
            scratch.ml_ready = true;
        }
        _ => {
            if !scratch.ml_ready {
                return Err(Error::Malformed);
            }
        }
    }

    Ok((num_seq, pos))
}

#[allow(clippy::too_many_arguments)]
fn decode_sequences(
    seq_src: &[u8],
    lits: &[u8],
    lits_len: usize,
    dst: &mut [u8],
    out_pos: usize,
    window_size: u64,
    block_max_size: usize,
    rep: &mut [usize; 3],
    scratch: &mut ZstdScratch,
) -> Result<usize, Error> {
    let (num_seq, bs_off) = parse_sequences_header(seq_src, scratch)?;
    execute_sequences(
        &seq_src[bs_off..],
        num_seq,
        lits,
        lits_len,
        dst,
        out_pos,
        window_size,
        block_max_size,
        rep,
        &scratch.ll_table,
        &scratch.of_table,
        &scratch.ml_table,
        scratch.ll_log,
        scratch.of_log,
        scratch.ml_log,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_sequences_scratch_lits(
    seq_src: &[u8],
    lits_len: usize,
    dst: &mut [u8],
    out_pos: usize,
    window_size: u64,
    block_max_size: usize,
    rep: &mut [usize; 3],
    scratch: &mut ZstdScratch,
) -> Result<usize, Error> {
    let (num_seq, bs_off) = parse_sequences_header(seq_src, scratch)?;
    execute_sequences(
        &seq_src[bs_off..],
        num_seq,
        &scratch.literals_buf,
        lits_len,
        dst,
        out_pos,
        window_size,
        block_max_size,
        rep,
        &scratch.ll_table,
        &scratch.of_table,
        &scratch.ml_table,
        scratch.ll_log,
        scratch.of_log,
        scratch.ml_log,
    )
}

/// Branchless extraction of `n` (`0..=32`) MSBs from `c`, shifting `c` left by `n`.
#[inline(always)]
fn take_bits(c: &mut u64, n: u8) -> u32 {
    let val = ((*c >> 1) >> (63 - n)) as u32;
    *c <<= n;
    val
}

/// Branchless extraction of `n` (`0..=32`) MSBs from `c` without updating `c`.
#[inline(always)]
fn peek_bits(c: u64, n: u8) -> u32 {
    ((c >> 1) >> (63 - n)) as u32
}

#[cold]
#[inline(never)]
fn copy_match_long_fallback(dst: &mut [u8], op: usize, offset: usize, length: usize) {
    crate::lz4::copy_match_fastloop(dst, op, offset, length);
}

#[cold]
#[inline(never)]
fn copy_small_offset_fallback(dst: &mut [u8], op: usize, offset: usize, length: usize) {
    crate::lz4::copy_small_offset::<true>(dst, op, offset, length);
}

#[cold]
#[inline(never)]
fn copy_match_exact_fallback(dst: &mut [u8], op: usize, offset: usize, length: usize) {
    crate::lz4::copy_match_general(dst, op, offset, length);
}

#[cold]
#[inline(never)]
fn decode_rare_seq_bits(
    src: &[u8],
    ptr: &mut usize,
    container: &mut u64,
    bits_consumed: &mut u32,
    ll_e: SeqFseEntry,
    of_e: SeqFseEntry,
    ml_e: SeqFseEntry,
) -> Result<(u32, usize, usize, usize, usize, usize), Error> {
    let mut br = BackBitReader {
        src,
        ptr: *ptr,
        container: *container,
        bits_consumed: *bits_consumed,
    };
    let add_bits = of_e.nb_add_bits + ml_e.nb_add_bits + ll_e.nb_add_bits;
    let of_extra = br.read_bits_unchecked(of_e.nb_add_bits);
    if add_bits > 56 {
        if br.ptr >= 8 {
            br.reload_fast();
        } else if !br.reload() {
            return Err(Error::Malformed);
        }
    }
    let ml_extra = br.read_bits_unchecked(ml_e.nb_add_bits);
    let ll_extra = br.read_bits_unchecked(ll_e.nb_add_bits);

    if br.ptr >= 8 {
        br.reload_fast();
    } else if !br.reload() {
        return Err(Error::Malformed);
    }
    let ll_state = ll_e.next_state as usize + br.read_bits_unchecked(ll_e.nb_bits) as usize;
    let ml_state = ml_e.next_state as usize + br.read_bits_unchecked(ml_e.nb_bits) as usize;
    let of_state = of_e.next_state as usize + br.read_bits_unchecked(of_e.nb_bits) as usize;

    *ptr = br.ptr;
    *container = br.container;
    *bits_consumed = br.bits_consumed;
    Ok((
        of_e.base_value + of_extra,
        (ml_e.base_value + ml_extra) as usize,
        (ll_e.base_value + ll_extra) as usize,
        ll_state,
        ml_state,
        of_state,
    ))
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_sequences_tail(
    mut br: BackBitReader<'_>,
    mut seq_idx: usize,
    num_seq: usize,
    lits: &[u8],
    lits_len: usize,
    mut lit_pos: usize,
    dst: &mut [u8],
    mut out_pos: usize,
    block_limit: usize,
    max_offset: usize,
    rep: &mut [usize; 3],
    ll_table: &[SeqFseEntry; 1 << LL_MAX_LOG],
    of_table: &[SeqFseEntry; 1 << OF_MAX_LOG],
    ml_table: &[SeqFseEntry; 1 << ML_MAX_LOG],
    mut ll_state: usize,
    mut of_state: usize,
    mut ml_state: usize,
) -> Result<usize, Error> {
    let last_seq = num_seq - 1;
    let mut rep0 = rep[0];
    let mut rep1 = rep[1];
    let mut rep2 = rep[2];

    while seq_idx < num_seq {
        let ll_e = ll_table[ll_state & 511];
        let of_e = of_table[of_state & 255];
        let ml_e = ml_table[ml_state & 511];

        if !br.reload() {
            return Err(Error::Malformed);
        }

        let of_extra = br.read_bits_unchecked(of_e.nb_add_bits);
        if of_e.nb_add_bits + ml_e.nb_add_bits + ll_e.nb_add_bits > 56 && !br.reload() {
            return Err(Error::Malformed);
        }
        let ml_extra = br.read_bits_unchecked(ml_e.nb_add_bits);
        let ll_extra = br.read_bits_unchecked(ll_e.nb_add_bits);

        let offset_value = of_e.base_value + of_extra;
        let match_len = (ml_e.base_value + ml_extra) as usize;
        let lit_len = (ll_e.base_value + ll_extra) as usize;

        if seq_idx < last_seq {
            if !br.reload() {
                return Err(Error::Malformed);
            }
            ll_state = ll_e.next_state as usize + br.read_bits_unchecked(ll_e.nb_bits) as usize;
            ml_state = ml_e.next_state as usize + br.read_bits_unchecked(ml_e.nb_bits) as usize;
            of_state = of_e.next_state as usize + br.read_bits_unchecked(of_e.nb_bits) as usize;
        }

        let offset = if offset_value > 3 {
            let off = (offset_value - 3) as usize;
            rep2 = rep1;
            rep1 = rep0;
            rep0 = off;
            off
        } else {
            let idx = (offset_value as usize) - usize::from(lit_len != 0);
            if idx == 0 {
                rep0
            } else {
                let off = if idx == 1 {
                    rep1
                } else if idx == 2 {
                    rep2
                } else {
                    if rep0 <= 1 {
                        return Err(Error::Malformed);
                    }
                    rep0 - 1
                };
                rep2 = if idx == 1 { rep2 } else { rep1 };
                rep1 = rep0;
                rep0 = off;
                off
            }
        };

        let lit_end = lit_pos.checked_add(lit_len).ok_or(Error::Malformed)?;
        if lit_end > lits_len {
            return Err(Error::Malformed);
        }
        let match_start_pos = out_pos.checked_add(lit_len).ok_or(Error::Malformed)?;
        let seq_end = match_start_pos
            .checked_add(match_len)
            .ok_or(Error::Malformed)?;
        if seq_end > dst.len() {
            return Err(Error::OutputTooSmall);
        }
        if seq_end > block_limit || offset == 0 || offset > match_start_pos || offset > max_offset {
            return Err(Error::Malformed);
        }

        if lit_len > 0 {
            dst[out_pos..match_start_pos].copy_from_slice(&lits[lit_pos..lit_end]);
            lit_pos = lit_end;
            out_pos = match_start_pos;
        }
        crate::lz4::copy_match_general(dst, out_pos, offset, match_len);
        out_pos = seq_end;

        seq_idx += 1;
    }

    if !br.is_exact_end() {
        return Err(Error::Malformed);
    }

    let rem_lits = lits_len - lit_pos;
    if rem_lits > 0 {
        let final_pos = out_pos.checked_add(rem_lits).ok_or(Error::Malformed)?;
        if final_pos > dst.len() {
            return Err(Error::OutputTooSmall);
        }
        if final_pos > block_limit {
            return Err(Error::Malformed);
        }
        dst[out_pos..final_pos].copy_from_slice(&lits[lit_pos..lits_len]);
        out_pos = final_pos;
    }

    rep[0] = rep0;
    rep[1] = rep1;
    rep[2] = rep2;
    Ok(out_pos)
}

/// Fused FSE sequence decode + execution fastloop.
///
/// Decodes each sequence directly from the backward `u64` bitstream and immediately
/// writes literals + match bytes into `dst` (zero intermediate `Vec<Sequence>`).
#[allow(clippy::too_many_arguments)]
fn execute_sequences(
    bitstream: &[u8],
    num_seq: usize,
    lits: &[u8],
    lits_len: usize,
    dst: &mut [u8],
    mut out_pos: usize,
    window_size: u64,
    block_max_size: usize,
    rep: &mut [usize; 3],
    ll_table: &[SeqFseEntry; 1 << LL_MAX_LOG],
    of_table: &[SeqFseEntry; 1 << OF_MAX_LOG],
    ml_table: &[SeqFseEntry; 1 << ML_MAX_LOG],
    ll_log: u8,
    of_log: u8,
    ml_log: u8,
) -> Result<usize, Error> {
    if num_seq == 0 {
        let Some(out_slice) = dst.get_mut(out_pos..out_pos + lits_len) else {
            return Err(Error::OutputTooSmall);
        };
        out_slice.copy_from_slice(&lits[..lits_len]);
        return Ok(out_pos + lits_len);
    }

    let mut br_init = BackBitReader::new(bitstream)?;
    let init_bits = (ll_log as isize) + (of_log as isize) + (ml_log as isize);
    if br_init.bits_remaining() < init_bits {
        return Err(Error::Malformed);
    }
    let mut ll_state = br_init.read_bits_unchecked(ll_log) as usize;
    let mut of_state = br_init.read_bits_unchecked(of_log) as usize;
    let mut ml_state = br_init.read_bits_unchecked(ml_log) as usize;

    // Keep bitstream cursor in scalar registers so it never spills to the stack in the hot loop.
    let mut br_ptr = br_init.ptr;
    let mut br_container = br_init.container;
    let mut br_bits = br_init.bits_consumed;

    let mut rep0 = rep[0];
    let mut rep1 = rep[1];
    let mut rep2 = rep[2];
    let mut lit_pos = 0usize;
    let block_limit = out_pos.saturating_add(block_max_size).min(dst.len());
    let dst_fast_limit = block_limit.saturating_sub(64);
    let max_offset = window_size as usize;

    let mut seq_idx = 0usize;
    let last_seq = num_seq - 1;

    while seq_idx < last_seq && br_ptr >= 8 && out_pos <= dst_fast_limit {
        let ll_e = ll_table[ll_state & 511];
        let of_e = of_table[of_state & 255];
        let ml_e = ml_table[ml_state & 511];

        // Branchless 8-byte backward reload in registers.
        let bytes = (br_bits >> 3) as usize;
        br_ptr -= bytes;
        br_bits &= 7;
        let chunk: [u8; 8] = bitstream[br_ptr..br_ptr + 8].try_into().unwrap();
        br_container = u64::from_le_bytes(chunk);

        let (offset_value, match_len, lit_len) = if (ml_e.nb_add_bits | ll_e.nb_add_bits) == 0 {
            let mut c = br_container << br_bits;
            let of_extra = take_bits(&mut c, of_e.nb_add_bits);

            ll_state = ll_e.next_state as usize + take_bits(&mut c, ll_e.nb_bits) as usize;
            ml_state = ml_e.next_state as usize + take_bits(&mut c, ml_e.nb_bits) as usize;
            of_state = of_e.next_state as usize + peek_bits(c, of_e.nb_bits) as usize;

            br_bits +=
                u32::from(of_e.nb_add_bits) + u32::from(ll_e.nb_bits + ml_e.nb_bits + of_e.nb_bits);

            (
                of_e.base_value + of_extra,
                ml_e.base_value as usize,
                ll_e.base_value as usize,
            )
        } else {
            let add_bits = of_e.nb_add_bits + ml_e.nb_add_bits + ll_e.nb_add_bits;
            if add_bits <= 31 {
                let mut c = br_container << br_bits;
                let of_extra = take_bits(&mut c, of_e.nb_add_bits);
                let ml_extra = take_bits(&mut c, ml_e.nb_add_bits);
                let ll_extra = take_bits(&mut c, ll_e.nb_add_bits);

                ll_state = ll_e.next_state as usize + take_bits(&mut c, ll_e.nb_bits) as usize;
                ml_state = ml_e.next_state as usize + take_bits(&mut c, ml_e.nb_bits) as usize;
                of_state = of_e.next_state as usize + peek_bits(c, of_e.nb_bits) as usize;

                br_bits +=
                    u32::from(add_bits) + u32::from(ll_e.nb_bits + ml_e.nb_bits + of_e.nb_bits);

                (
                    of_e.base_value + of_extra,
                    (ml_e.base_value + ml_extra) as usize,
                    (ll_e.base_value + ll_extra) as usize,
                )
            } else {
                let (ov, ml, ll, nll, nml, nof) = decode_rare_seq_bits(
                    bitstream,
                    &mut br_ptr,
                    &mut br_container,
                    &mut br_bits,
                    ll_e,
                    of_e,
                    ml_e,
                )?;
                ll_state = nll;
                ml_state = nml;
                of_state = nof;
                (ov, ml, ll)
            }
        };

        // Resolve offset with branchless `lit_len == 0` adjustment and `rep2` update.
        let offset = if offset_value > 3 {
            let off = (offset_value - 3) as usize;
            rep2 = rep1;
            rep1 = rep0;
            rep0 = off;
            off
        } else {
            let idx = (offset_value as usize) - usize::from(lit_len != 0);
            if idx == 0 {
                rep0
            } else {
                let off = if idx == 1 {
                    rep1
                } else if idx == 2 {
                    rep2
                } else {
                    if rep0 <= 1 {
                        return Err(Error::Malformed);
                    }
                    rep0 - 1
                };
                rep2 = if idx == 1 { rep2 } else { rep1 };
                rep1 = rep0;
                rep0 = off;
                off
            }
        };

        let lit_end = lit_pos + lit_len;
        let match_start_pos = out_pos + lit_len;
        let seq_end = match_start_pos + match_len;
        let max_lookback = match_start_pos.min(max_offset);

        if lit_end > lits_len || seq_end > block_limit || offset.wrapping_sub(1) >= max_lookback {
            return Err(if seq_end > dst.len() {
                Error::OutputTooSmall
            } else {
                Error::Malformed
            });
        }

        if seq_end <= dst_fast_limit {
            if lit_len <= 16 && lit_pos + 16 <= lits.len() {
                dst[out_pos..out_pos + 16].copy_from_slice(&lits[lit_pos..lit_pos + 16]);
            } else if lit_len > 0 {
                dst[out_pos..match_start_pos].copy_from_slice(&lits[lit_pos..lit_end]);
            }
            lit_pos = lit_end;
            out_pos = match_start_pos;

            if offset >= 16 {
                let match_pos = out_pos - offset;
                dst.copy_within(match_pos..match_pos + 16, out_pos);
                if match_len > 16 {
                    if offset >= 32 && match_len <= 32 {
                        dst.copy_within(match_pos + 16..match_pos + 32, out_pos + 16);
                    } else {
                        copy_match_long_fallback(dst, out_pos + 16, offset, match_len - 16);
                    }
                }
            } else if offset == 1 {
                let p16 = [dst[out_pos - 1]; 16];
                dst[out_pos..out_pos + 16].copy_from_slice(&p16);
                if match_len > 16 {
                    dst[out_pos + 16..out_pos + 32].copy_from_slice(&p16);
                    if match_len > 32 {
                        copy_small_offset_fallback(dst, out_pos + 32, 1, match_len - 32);
                    }
                }
            } else {
                copy_small_offset_fallback(dst, out_pos, offset, match_len);
            }
            out_pos = seq_end;
        } else {
            if lit_len > 0 {
                dst[out_pos..match_start_pos].copy_from_slice(&lits[lit_pos..lit_end]);
                lit_pos = lit_end;
                out_pos = match_start_pos;
            }
            copy_match_exact_fallback(dst, out_pos, offset, match_len);
            out_pos = seq_end;
        }

        seq_idx += 1;
    }

    rep[0] = rep0;
    rep[1] = rep1;
    rep[2] = rep2;

    execute_sequences_tail(
        BackBitReader {
            src: bitstream,
            ptr: br_ptr,
            container: br_container,
            bits_consumed: br_bits,
        },
        seq_idx,
        num_seq,
        lits,
        lits_len,
        lit_pos,
        dst,
        out_pos,
        block_limit,
        max_offset,
        rep,
        ll_table,
        of_table,
        ml_table,
        ll_state,
        of_state,
        ml_state,
    )
}

// ---------------------------------------------------------------------------
// Fast 4-accumulator XXH64 (safe Rust, >10 GB/s)
// ---------------------------------------------------------------------------

const XXH_P1: u64 = 0x9E37_79B1_85EB_CA87;
const XXH_P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const XXH_P3: u64 = 0x1656_67B1_9E37_79F9;
const XXH_P4: u64 = 0x85EB_CA77_C2B2_AE63;
const XXH_P5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline(always)]
fn xxh64_round(acc: u64, input: u64) -> u64 {
    acc.wrapping_add(input.wrapping_mul(XXH_P2))
        .rotate_left(31)
        .wrapping_mul(XXH_P1)
}

#[inline(always)]
fn xxh64_merge_round(acc: u64, val: u64) -> u64 {
    (acc ^ xxh64_round(0, val))
        .wrapping_mul(XXH_P1)
        .wrapping_add(XXH_P4)
}

pub(crate) fn xxh64(data: &[u8], seed: u64) -> u64 {
    let mut h: u64;
    let mut chunks = data.chunks_exact(32);

    if data.len() >= 32 {
        let mut v1 = seed.wrapping_add(XXH_P1).wrapping_add(XXH_P2);
        let mut v2 = seed.wrapping_add(XXH_P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(XXH_P1);

        for c in &mut chunks {
            let k1 = u64::from_le_bytes(c[0..8].try_into().unwrap());
            let k2 = u64::from_le_bytes(c[8..16].try_into().unwrap());
            let k3 = u64::from_le_bytes(c[16..24].try_into().unwrap());
            let k4 = u64::from_le_bytes(c[24..32].try_into().unwrap());
            v1 = xxh64_round(v1, k1);
            v2 = xxh64_round(v2, k2);
            v3 = xxh64_round(v3, k3);
            v4 = xxh64_round(v4, k4);
        }

        h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        h = xxh64_merge_round(h, v1);
        h = xxh64_merge_round(h, v2);
        h = xxh64_merge_round(h, v3);
        h = xxh64_merge_round(h, v4);
    } else {
        h = seed.wrapping_add(XXH_P5);
    }

    h = h.wrapping_add(data.len() as u64);

    let mut rem = chunks.remainder();
    while let Some((chunk, rest)) = rem.split_first_chunk::<8>() {
        let k1 = xxh64_round(0, u64::from_le_bytes(*chunk));
        h = (h ^ k1)
            .rotate_left(27)
            .wrapping_mul(XXH_P1)
            .wrapping_add(XXH_P4);
        rem = rest;
    }

    if let Some((chunk, rest)) = rem.split_first_chunk::<4>() {
        h = (h ^ u64::from(u32::from_le_bytes(*chunk)).wrapping_mul(XXH_P1))
            .rotate_left(23)
            .wrapping_mul(XXH_P2)
            .wrapping_add(XXH_P3);
        rem = rest;
    }

    for &b in rem {
        h = (h ^ u64::from(b).wrapping_mul(XXH_P5))
            .rotate_left(11)
            .wrapping_mul(XXH_P1);
    }

    h ^= h >> 33;
    h = h.wrapping_mul(XXH_P2);
    h ^= h >> 29;
    h = h.wrapping_mul(XXH_P3);
    h ^= h >> 32;
    h
}
