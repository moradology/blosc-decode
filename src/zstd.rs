//! Pure-Rust RFC 8878 Zstandard frame decoder: one-shot, allocation-free in steady state,
//! `no_std + alloc`, and `#![forbid(unsafe_code)]` by default (with opt-in `simd`
//! runtime-dispatched AVX2+BMI1+BMI2 acceleration on `x86_64`).
//!
//! This is the decoder behind Blosc's `zstd` sub-codec, exposed for formats that store
//! plain Zstandard frames (Parquet, Zarr v3 `zstd`, Arrow IPC, TIFF, ...). Frames are
//! decoded straight into a caller-provided buffer, so the window costs no extra memory.
//!
//! * [`decompress_into`] decodes exactly one frame; bytes after it are an error.
//! * [`decompress_frames_into`] decodes concatenated frames and skips skippable frames.
//! * [`decompress_prefix_into`] decodes only the first `dst.len()` bytes of a frame, from a
//!   possibly truncated `src`, and stops there.
//! * [`decompress_capped`] and [`decompress_frames_capped`] return a `Vec` grown block by
//!   block up to a caller cap, for when the output size is not known up front.
//! * [`validate_frame_header`] parses a frame header, e.g. to size the output buffer from
//!   [`FrameHeader::content_size`] before decoding.
//! * [`ZstdScratch`] holds the decoding tables and the literals buffer. Reusing one makes
//!   decoding allocation-free after the first block; it carries no state between frames.
//!
//! ```
//! use blosc_decode::zstd::{self, ZstdScratch};
//! # fn main() -> Result<(), zstd::Error> {
//! // A frame declaring a 5-byte content size: a raw block "hi", then an RLE block "!!!".
//! let frame = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 5, 0x10, 0, 0, b'h', b'i', 0x1B, 0, 0, b'!'];
//! const MAX_WINDOW: usize = 8 << 20; // reject frames that declare a larger window
//! const MAX_OUTPUT: usize = 16 << 20; // limit output to 16 MiB
//!
//! let size = zstd::validate_frame_header(&frame, MAX_WINDOW)?.content_size().unwrap_or(0);
//! let size = usize::try_from(size).ok().filter(|&n| n <= MAX_OUTPUT).ok_or(zstd::Error::OutputTooSmall)?;
//! let mut out = vec![0u8; size];
//! let mut scratch = ZstdScratch::new(); // reuse across frames: no allocations once warm
//! let n = zstd::decompress_into(&frame, &mut out, MAX_WINDOW, &mut scratch)?;
//! assert_eq!(&out[..n], b"hi!!!");
//! # Ok(())
//! # }
//! ```
//!
//! # Hostile input
//!
//! Malformed, truncated or oversized input is rejected with an [`Error`]; it never panics
//! and never touches memory outside `src`, `dst` and the scratch:
//!
//! * The declared window must not exceed the caller's `max_window`, and output never
//!   exceeds `dst.len()` (a declared `Frame_Content_Size` larger than `dst` is rejected
//!   before decoding).
//! * Except for supplied dictionary history, matches must stay within the
//!   frame window. Block sizes, literal counts, Huffman and FSE tables, and the
//!   bitstreams (which must be consumed exactly) are all validated.
//! * The XXH64 content checksum is verified whenever the frame carries one.
//! * Use [`decompress_capped`] for bounded allocation or [`decompress_with_dict_capped`]
//!   with a parsed [`ZstdDictionary`] for frames using trained dictionaries.
//!
//! Bytes of `dst` past the returned length may be overwritten, and the contents of `dst` are
//! unspecified after an error.
//!
//! # Implementation notes
//!
//! Literals use a 4-stream interleaved Huffman decoder with 11-bit single-symbol tables
//! (5 symbols per reload with sentinel-bit tracking; opt-in `simd` adds an AVX2+BMI1+BMI2
//! fastloop on `x86_64`), and zero-sequence blocks decode directly into `dst`.
//! Sequences are decoded and executed in one fused loop (no intermediate sequence buffer)
//! that reads each sequence with a single 8-byte bitstream reload and copies literals and
//! matches with 16/32-byte wild copies (or AVX2+BMI2 with `feature = "simd"` on `x86_64`)
//! while far from the end of the block; everything near the end of the block or out of the
//! ordinary takes an exactly bounds-checked path. Raw literals are read in place from the
//! input, so they cost no copy and no allocation.

use alloc::vec::Vec;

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

/// RFC 8878 Zstandard frame magic number (little-endian `28 B5 2F FD`).
const ZSTD_MAGIC: u32 = 0xFD2F_B528;

/// Maximum uncompressed size of a single Zstandard block (128 KiB).
pub(crate) const MAX_BLOCK_SIZE: usize = 128 * 1024;

/// Readable padding after the literals of a block, so the sequence fastloop can copy
/// literals in 16-byte chunks without per-sequence end-of-literals checks.
/// Precomputed `(high_bit << 12) | ((next_state << (9 - high_bit)) - 512)` for
/// `next_state` in `1..=1023` (1024-entry table; the counter reaches up to `1023`),
/// eliminating `bsr` and variable `shl %cl` per state.
pub(crate) const FSE_NEXT_LUT: [u16; 1024] = {
    let mut t = [0u16; 1024];
    let mut i = 1usize;
    while i < 1024 {
        let hb = i.ilog2() as usize;
        let base9 = (i << (9 - hb)) - 512;
        t[i] = (base9 as u16) | ((hb as u16) << 12);
        i += 1;
    }
    t
};

pub(crate) const LITERALS_SLACK: usize = 64;

/// Maximum Huffman table accuracy log (RFC 8878 Section 4.2.1.3).
pub(crate) const HUF_MAX_LOG: usize = 11;
pub(crate) const HUF_TABLE_SIZE: usize = 1 << HUF_MAX_LOG; // 2048

/// Maximum FSE accuracy logs (RFC 8878 Section 3.1.1.3.2.2 & 4.2.1.2).
pub(crate) const LL_MAX_LOG: u8 = 9;
pub(crate) const OF_MAX_LOG: u8 = 8;
pub(crate) const ML_MAX_LOG: u8 = 9;
const HUF_FSE_MAX_LOG: u8 = 6;

const LL_MAX_SYMBOL: usize = 35;
const OF_MAX_SYMBOL: usize = 31;
const ML_MAX_SYMBOL: usize = 52;
const HUF_WEIGHT_MAX_SYMBOL: usize = 12;

/// Why a Zstandard frame was rejected.
///
/// The contents of the destination buffer are unspecified after an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// The destination buffer is too small for the decoded payload (or for the
    /// `Frame_Content_Size` the header declares).
    OutputTooSmall,
    /// The input is truncated or contains a malformed frame header, block header, Huffman
    /// tree, FSE table, sequence or bitstream.
    Malformed,
    /// The input does not start with the Zstandard frame magic number (`28 B5 2F FD`).
    BadMagic,
    /// The input starts with a skippable frame where a Zstandard frame was required.
    /// [`decompress_frames_into`] skips these.
    SkippableFrame,
    /// The XXH64 content checksum stored after the last block does not match the output.
    BadChecksum,
    /// The frame declares a non-zero `Dictionary_ID`; no dictionary was supplied.
    UnsupportedDictionary,
    /// The frame's window size exceeds the caller's `max_window` cap.
    WindowTooLarge,
    /// The number of decoded bytes differs from the header's `Frame_Content_Size`.
    ContentSizeMismatch,
    /// Bytes follow the end of the frame (use [`decompress_frames_into`] for concatenated
    /// frames).
    TrailingData,
    /// The output, dictionary or literals workspace could not be allocated.
    AllocationFailed,
    /// Invalid formatted dictionary, including raw content.
    InvalidDictionary,
    /// The frame names a different dictionary.
    DictionaryMismatch,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::OutputTooSmall => "zstd output buffer too small",
            Self::Malformed => "malformed or truncated zstd frame",
            Self::BadMagic => "not a zstd frame (bad magic number)",
            Self::SkippableFrame => "unexpected zstd skippable frame",
            Self::BadChecksum => "zstd content checksum mismatch",
            Self::UnsupportedDictionary => "zstd frame requires an unsupported dictionary",
            Self::WindowTooLarge => "zstd frame window exceeds the configured cap",
            Self::ContentSizeMismatch => "zstd decoded size differs from Frame_Content_Size",
            Self::TrailingData => "trailing bytes after zstd frame",
            Self::AllocationFailed => "zstd allocation failed",
            Self::InvalidDictionary => {
                "invalid formatted zstd dictionary (raw content unsupported)"
            }
            Self::DictionaryMismatch => "zstd dictionary ID mismatch",
        })
    }
}

impl core::error::Error for Error {}

/// A parsed and validated RFC 8878 frame header (see [`validate_frame_header`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameHeader {
    header_len: usize,
    window_size: u64,
    block_max_size: usize,
    content_size: Option<u64>,
    has_checksum: bool,
}

impl FrameHeader {
    /// Length in bytes of the frame header (magic number included); the first block header
    /// starts at this offset.
    #[must_use]
    pub const fn header_len(&self) -> usize {
        self.header_len
    }

    /// Effective window size in bytes: the most history a match may reference, and the
    /// value checked against `max_window`. For single-segment frames this equals the
    /// content size.
    #[must_use]
    pub const fn window_size(&self) -> u64 {
        self.window_size
    }

    /// Largest decompressed size of any block in the frame: `min(window_size, 128 KiB)`.
    #[must_use]
    pub const fn block_max_size(&self) -> usize {
        self.block_max_size
    }

    /// Declared `Frame_Content_Size` (exact decompressed size), if the header carries one.
    #[must_use]
    pub const fn content_size(&self) -> Option<u64> {
        self.content_size
    }

    /// Whether a 4-byte XXH64 content checksum follows the last block (it is always
    /// verified when present).
    #[must_use]
    pub const fn has_checksum(&self) -> bool {
        self.has_checksum
    }
}

/// Pre-baked sequence FSE table entry (8 bytes).
///
/// Combines the FSE state transition (`next_state`, `nb_bits`) with the symbol's
/// sequence baseline (`base_value`) and extra-bit count (`nb_add_bits`) so each sequence
/// step needs only one table load per stream.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SeqFseEntry {
    pub(crate) base_value: u32,
    pub(crate) next_state: u16,
    pub(crate) nb_add_bits: u8,
    pub(crate) nb_bits: u8,
}

/// FSE table entry for decoding FSE-compressed Huffman weights (max log 6 -> 64 entries).
#[derive(Debug, Clone, Copy, Default)]
struct HufFseEntry {
    next_state: u16,
    symbol: u8,
    nb_bits: u8,
}

/// Reusable decoder workspace: FSE and Huffman tables (~14.5 KiB inline) plus a literals
/// buffer for RLE- and Huffman-coded literals that grows once to at most 128 KiB + 64 bytes
/// (raw literals are read in place and never touch it).
///
/// Reusing one scratch across calls makes steady-state decoding allocation-free. A scratch
/// carries no state between frames, so any frame can be decoded with any scratch.
///
/// The struct is large; box it (`Box::new(ZstdScratch::new())`) if it should not live on the
/// stack.
#[derive(Clone)]
pub struct ZstdScratch {
    seq: SeqTables,
    huf_table: [u16; HUF_TABLE_SIZE],
    huf_table2: [u32; HUF_TABLE_SIZE],
    huf_fse_table: [HufFseEntry; 1 << HUF_FSE_MAX_LOG],
    /// Decoded literals of the current block plus [`LITERALS_SLACK`] bytes of padding.
    literals_buf: Vec<u8>,
    /// Shortest Huffman codeword length (`1..=HUF_MAX_LOG`) in `huf_table`.
    huf_min_bits: u8,
    /// Whether `huf_table` holds a tree usable by a Treeless literals section.
    huf_ready: bool,
    /// Whether `huf_table2` / `huf_x2_good` have been evaluated for the current `huf_table`.
    huf_table2_ready: bool,
    /// Whether the current `huf_table` has enough 2-symbol entries to justify `4X2` decode.
    huf_x2_good: bool,
}

/// FSE decoding tables of the sequences section (literal lengths, offsets, match lengths).
#[derive(Clone)]
struct SeqTables {
    ll: SeqTable<{ 1 << LL_MAX_LOG }>,
    of: SeqTable<{ 1 << OF_MAX_LOG }>,
    ml: SeqTable<{ 1 << ML_MAX_LOG }>,
}

/// One sequence FSE decoding table and its accuracy log.
#[derive(Clone)]
struct SeqTable<const N: usize> {
    entries: [SeqFseEntry; N],
    log: u8,
    /// Whether `entries` holds a table usable by `Repeat_Mode` in this frame.
    ready: bool,
}

impl<const N: usize> SeqTable<N> {
    const fn new() -> Self {
        Self {
            entries: [SeqFseEntry {
                base_value: 0,
                next_state: 0,
                nb_add_bits: 0,
                nb_bits: 0,
            }; N],
            log: 0,
            ready: false,
        }
    }

    /// Apply one `Literals_Lengths_Mode` / `Offsets_Mode` / `Match_Lengths_Mode` from the
    /// sequences header, reading any table description from the start of `src`. Returns the
    /// number of bytes consumed.
    fn update(&mut self, mode: u8, src: &[u8], kind: SeqKind) -> Result<usize, Error> {
        let consumed = match mode {
            // Predefined_Mode
            0 => {
                let (table, log) = kind.predefined();
                self.entries[..table.len()].copy_from_slice(table);
                self.log = log;
                0
            }
            // RLE_Mode: a single symbol, zero state bits.
            1 => {
                let Some(&sym) = src.first() else {
                    return Err(Error::Malformed);
                };
                if usize::from(sym) > kind.max_symbol() {
                    return Err(Error::Malformed);
                }
                let (base_value, nb_add_bits) = seq_symbol_info(kind, usize::from(sym));
                self.entries[0] = SeqFseEntry {
                    base_value,
                    next_state: 0,
                    nb_add_bits,
                    nb_bits: 0,
                };
                self.log = 0;
                1
            }
            // FSE_Compressed_Mode
            2 => {
                let (log, consumed) = read_seq_fse_table(src, kind, &mut self.entries)?;
                self.log = log;
                consumed
            }
            // Repeat_Mode
            _ => {
                if !self.ready {
                    return Err(Error::Malformed);
                }
                0
            }
        };
        self.ready = true;
        Ok(consumed)
    }
}

impl core::fmt::Debug for ZstdScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ZstdScratch")
            .field("allocated_bytes", &self.allocated_bytes())
            .finish_non_exhaustive()
    }
}

impl Default for ZstdScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl ZstdScratch {
    /// Create a workspace. Does not allocate; the literals buffer is allocated on first use.
    #[must_use]
    pub fn new() -> Self {
        Self {
            seq: SeqTables {
                ll: SeqTable::new(),
                of: SeqTable::new(),
                ml: SeqTable::new(),
            },
            huf_table: [0u16; HUF_TABLE_SIZE],
            huf_table2: [0u32; HUF_TABLE_SIZE],
            huf_fse_table: [HufFseEntry::default(); 1 << HUF_FSE_MAX_LOG],
            literals_buf: Vec::new(),
            huf_min_bits: HUF_MAX_LOG as u8,
            huf_ready: false,
            huf_table2_ready: false,
            huf_x2_good: false,
        }
    }

    /// Heap bytes currently retained by this workspace (the literals buffer capacity; the
    /// inline tables are not counted).
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        self.literals_buf.capacity()
    }

    /// Release the retained heap memory. The next decode re-allocates it on demand.
    pub fn clear(&mut self) {
        self.literals_buf = Vec::new();
        self.reset_frame();
    }

    /// Trim the literals buffer to at most `max_bytes` of capacity, e.g. after a frame with
    /// unusually large blocks. A no-op if it is already that small, so steady-state reuse
    /// never reallocates; `0` releases it entirely (like [`Self::clear`]).
    ///
    /// ```
    /// let mut scratch = blosc_decode::zstd::ZstdScratch::new();
    /// scratch.shrink_to(16 << 10);
    /// assert!(scratch.allocated_bytes() <= 16 << 10);
    /// ```
    pub fn shrink_to(&mut self, max_bytes: usize) {
        if self.literals_buf.capacity() > max_bytes {
            if max_bytes == 0 {
                self.literals_buf = Vec::new();
            } else {
                self.literals_buf.truncate(max_bytes);
                self.literals_buf.shrink_to(max_bytes);
            }
        }
    }

    #[inline]
    fn reset_frame(&mut self) {
        self.seq.ll.ready = false;
        self.seq.of.ready = false;
        self.seq.ml.ready = false;
        self.huf_ready = false;
        self.huf_table2_ready = false;
        self.huf_x2_good = false;
    }

    /// Ensure `literals_buf` holds at least `len + LITERALS_SLACK` bytes. It only ever
    /// grows (exactly, to the largest literals section seen), so a warm scratch never
    /// reallocates.
    #[inline]
    fn prepare_literals_buf(&mut self, len: usize) -> Result<(), Error> {
        let needed = len
            .checked_add(LITERALS_SLACK)
            .ok_or(Error::AllocationFailed)?;
        if self.literals_buf.len() < needed {
            self.literals_buf
                .try_reserve_exact(needed - self.literals_buf.len())
                .map_err(|_| Error::AllocationFailed)?;
            self.literals_buf.resize(needed, 0);
        }
        Ok(())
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

impl SeqKind {
    const fn max_symbol(self) -> usize {
        match self {
            Self::Ll => LL_MAX_SYMBOL,
            Self::Of => OF_MAX_SYMBOL,
            Self::Ml => ML_MAX_SYMBOL,
        }
    }

    const fn max_log(self) -> u8 {
        match self {
            Self::Ll => LL_MAX_LOG,
            Self::Of => OF_MAX_LOG,
            Self::Ml => ML_MAX_LOG,
        }
    }

    /// RFC 8878 predefined distribution table and its accuracy log.
    fn predefined(self) -> (&'static [SeqFseEntry], u8) {
        match self {
            Self::Ll => (&PREDEFINED_LL_TABLE, 6),
            Self::Of => (&PREDEFINED_OF_TABLE, 5),
            Self::Ml => (&PREDEFINED_ML_TABLE, 6),
        }
    }
}

const LL_INFO_64: [(u32, u8); 64] = {
    let mut t = [(0u32, 0u8); 64];
    let mut i = 0;
    while i < LL_BASELINE.len() {
        t[i] = (LL_BASELINE[i], LL_EXTRA_BITS[i]);
        i += 1;
    }
    t
};

const ML_INFO_64: [(u32, u8); 64] = {
    let mut t = [(0u32, 0u8); 64];
    let mut i = 0;
    while i < ML_BASELINE.len() {
        t[i] = (ML_BASELINE[i], ML_EXTRA_BITS[i]);
        i += 1;
    }
    t
};

const fn seq_symbol_info(kind: SeqKind, sym: usize) -> (u32, u8) {
    let idx = sym & 63;
    match kind {
        SeqKind::Ll => LL_INFO_64[idx],
        SeqKind::Of => (1u32 << (idx & 31), idx as u8),
        SeqKind::Ml => ML_INFO_64[idx],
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

/// Parse and validate the Zstandard frame header at the start of `src`.
///
/// Use this to learn a frame's [`content_size`](FrameHeader::content_size) (e.g. to size the
/// output buffer) or window before decoding. Only the header bytes are read.
///
/// # Errors
///
/// * [`Error::Malformed`] if `src` ends inside the header or a reserved bit is set.
/// * [`Error::BadMagic`] / [`Error::SkippableFrame`] if `src` does not start with a
///   Zstandard frame.
/// * [`Error::UnsupportedDictionary`] for a non-zero `Dictionary_ID`.
/// * [`Error::WindowTooLarge`] if the window exceeds `max_window` bytes.
///
/// ```
/// // Single-segment frame, 4-byte RLE block of 7s.
/// let frame = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 4, 0x23, 0x00, 0x00, 7];
/// let hdr = blosc_decode::zstd::validate_frame_header(&frame, 1 << 20)?;
/// assert_eq!(hdr.content_size(), Some(4));
/// assert_eq!(hdr.header_len(), 6);
/// # Ok::<(), blosc_decode::zstd::Error>(())
/// ```
pub fn validate_frame_header(src: &[u8], max_window: usize) -> Result<FrameHeader, Error> {
    parse_header(src, max_window as u64, None)
}

fn parse_header(
    src: &[u8],
    max_window: u64,
    dict: Option<&ZstdDictionary>,
) -> Result<FrameHeader, Error> {
    let Some((&magic_bytes, mut rest)) = src.split_first_chunk::<4>() else {
        return Err(Error::Malformed);
    };
    let magic = u32::from_le_bytes(magic_bytes);
    if magic != ZSTD_MAGIC {
        return Err(if is_skippable_magic(magic) {
            Error::SkippableFrame
        } else {
            Error::BadMagic
        });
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
        let id = u64::from_le_bytes(le);
        if id != 0 && id != u64::from(dict.ok_or(Error::UnsupportedDictionary)?.id) {
            return Err(Error::DictionaryMismatch);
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
        content_size = Some(fcs);
        if single_segment {
            window_size = fcs;
        }
    }

    if window_size > max_window {
        return Err(Error::WindowTooLarge);
    }

    Ok(FrameHeader {
        header_len: src.len() - rest.len(),
        window_size,
        block_max_size: window_size.min(MAX_BLOCK_SIZE as u64) as usize,
        content_size,
        has_checksum,
    })
}

/// Whether `magic` is one of the 16 skippable-frame magic numbers `0x184D2A50..=0x184D2A5F`.
#[inline]
const fn is_skippable_magic(magic: u32) -> bool {
    magic & 0xFFFF_FFF0 == 0x184D_2A50
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Owned, reusable RFC 8878 §5 dictionary. Frame decoding never changes its tables.
#[derive(Clone)]
pub struct ZstdDictionary {
    id: u32,
    seq: SeqTables,
    huf_table: [u16; HUF_TABLE_SIZE],
    huf_min_bits: u8,
    rep: [usize; 3],
    content: Vec<u8>,
}

impl core::fmt::Debug for ZstdDictionary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ZstdDictionary")
            .field("id", &self.id)
            .field("content_len", &self.content.len())
            .finish_non_exhaustive()
    }
}

impl ZstdDictionary {
    /// Parse a formatted dictionary (magic 0xEC30A437). Raw content is unsupported.
    ///
    /// # Errors
    /// Returns [`Error::InvalidDictionary`] for invalid headers, tables or repeat offsets,
    /// or [`Error::AllocationFailed`] if the history cannot be retained.
    pub fn parse(src: &[u8]) -> Result<Self, Error> {
        let (&header, mut rest) = src
            .split_first_chunk::<8>()
            .ok_or(Error::InvalidDictionary)?;
        let [_, _, _, _, a, b, c, d] = header;
        let id = u32::from_le_bytes([a, b, c, d]);
        if header[..4] != 0xEC30_A437u32.to_le_bytes() || id == 0 {
            return Err(Error::InvalidDictionary);
        }
        let mut s = ZstdScratch::new();
        let n = decode_huffman_tree(rest, &mut s).map_err(|_| Error::InvalidDictionary)?;
        rest = &rest[n..];
        // Dictionary order differs from the sequence header. All tables use compressed mode.
        for kind in [SeqKind::Of, SeqKind::Ml, SeqKind::Ll] {
            let n = match kind {
                SeqKind::Of => s.seq.of.update(2, rest, kind),
                SeqKind::Ml => s.seq.ml.update(2, rest, kind),
                SeqKind::Ll => s.seq.ll.update(2, rest, kind),
            }
            .map_err(|_| Error::InvalidDictionary)?;
            rest = rest.get(n..).ok_or(Error::InvalidDictionary)?;
        }
        let (offsets, history) = rest.split_at_checked(12).ok_or(Error::InvalidDictionary)?;
        let mut rep = [0; 3];
        for (value, bytes) in rep.iter_mut().zip(offsets.as_chunks::<4>().0) {
            *value = u32::from_le_bytes(*bytes) as usize;
            if !(1..=history.len()).contains(value) {
                return Err(Error::InvalidDictionary);
            }
        }
        let mut content = Vec::new();
        content
            .try_reserve_exact(history.len())
            .map_err(|_| Error::AllocationFailed)?;
        content.extend_from_slice(history);
        Ok(Self {
            id,
            seq: s.seq,
            huf_table: s.huf_table,
            huf_min_bits: s.huf_min_bits,
            rep,
            content,
        })
    }

    /// The nonzero Dictionary_ID stored in the dictionary.
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.id
    }
}

/// Decode one frame into at most `max_output` bytes, with a 128 MiB window limit.
/// Output grows by block, independently of the declared content size.
///
/// # Errors
/// As [`decompress_into`], including [`Error::OutputTooSmall`] for exceeding the cap. A
/// declared `Frame_Content_Size` above `max_output` fails with [`Error::OutputTooSmall`]
/// before the window limit is checked.
pub fn decompress_capped(src: &[u8], max_output: usize) -> Result<Vec<u8>, Error> {
    decode_owned(src, None, max_output)
}

/// Decode concatenated frames, skipping skippable frames, into at most `max_output` bytes in
/// total: [`decompress_frames_into`] with the output policy of [`decompress_capped`]. Output
/// grows by block, independently of declared content sizes, and each frame's window is
/// limited to 128 MiB. An empty `src` decodes to an empty vector.
///
/// # Errors
/// As [`decompress_frames_into`], with [`Error::OutputTooSmall`] once the output would exceed
/// `max_output` (including a frame whose declared `Frame_Content_Size` exceeds the room left,
/// which is reported before its window is checked).
///
/// ```
/// use blosc_decode::zstd::{self, decompress_frames_capped};
/// let rle = |b: u8| [0x28, 0xB5, 0x2F, 0xFD, 0x20, 2, 0x13, 0x00, 0x00, b];
/// let skippable = [0x50, 0x2A, 0x4D, 0x18, 3, 0, 0, 0, 1, 2, 3];
/// let src = [&rle(b'a')[..], &skippable, &rle(b'b')].concat();
/// assert_eq!(decompress_frames_capped(&src, 4)?, b"aabb");
/// assert_eq!(decompress_frames_capped(&src, 3), Err(zstd::Error::OutputTooSmall));
/// # Ok::<(), zstd::Error>(())
/// ```
pub fn decompress_frames_capped(src: &[u8], max_output: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    // Frames after the first non-empty one are decoded here, then appended to `out`.
    let mut frame_out = Vec::new();
    let mut scratch = ZstdScratch::new();
    let mut in_pos = 0usize;
    while in_pos < src.len() {
        let rest = &src[in_pos..];
        let Some((&magic_bytes, after_magic)) = rest.split_first_chunk::<4>() else {
            return Err(Error::Malformed);
        };
        if is_skippable_magic(u32::from_le_bytes(magic_bytes)) {
            let Some((&size_bytes, payload)) = after_magic.split_first_chunk::<4>() else {
                return Err(Error::Malformed);
            };
            let size = u32::from_le_bytes(size_bytes) as usize;
            if size > payload.len() {
                return Err(Error::Malformed);
            }
            in_pos += 8 + size;
            continue;
        }
        let room = max_output - out.len();
        let hdr = capped_header(rest, None, room)?;
        let buf = if out.is_empty() {
            &mut out
        } else {
            frame_out.clear();
            &mut frame_out
        };
        let (consumed, written) =
            decode_frame::<false>(rest, Output::Growing(buf, room), &hdr, &mut scratch, None)?;
        buf.truncate(written);
        if !frame_out.is_empty() {
            let end = out.len() + written;
            if end > out.capacity() {
                // Grow geometrically, as `Output::prepare` does, up to the cap.
                let target = end.max(out.capacity().saturating_mul(2).min(max_output));
                out.try_reserve_exact(target - out.len())
                    .map_err(|_| Error::AllocationFailed)?;
            }
            out.extend_from_slice(&frame_out);
            frame_out.clear();
        }
        in_pos += consumed;
    }
    Ok(finish_owned(out))
}

/// Like [`decompress_capped`] with a trained dictionary, even for frames omitting the ID.
///
/// # Errors
/// As [`decompress_capped`]. A mismatched nonzero ID returns [`Error::DictionaryMismatch`].
pub fn decompress_with_dict_capped(
    src: &[u8],
    dict: &ZstdDictionary,
    max_output: usize,
) -> Result<Vec<u8>, Error> {
    decode_owned(src, Some(dict), max_output)
}

/// Decode one frame with a trained dictionary and a 128 MiB window limit.
/// For untrusted data use [`decompress_with_dict_capped`] to also bound total output.
///
/// # Errors
/// As [`decompress_with_dict_capped`].
pub fn decompress_with_dict(src: &[u8], dict: &ZstdDictionary) -> Result<Vec<u8>, Error> {
    decompress_with_dict_capped(src, dict, usize::MAX)
}

/// Like [`decompress_into`] with reusable dictionary and scratch, including for ID-less frames.
///
/// # Errors
/// As [`decompress_into`]. A mismatched nonzero ID returns [`Error::DictionaryMismatch`].
pub fn decompress_with_dict_into(
    src: &[u8],
    dict: &ZstdDictionary,
    dst: &mut [u8],
    max_window: usize,
    scratch: &mut ZstdScratch,
) -> Result<usize, Error> {
    let hdr = parse_header(src, max_window as u64, Some(dict))?;
    let (used, n) = decode_frame::<false>(src, Output::Fixed(dst), &hdr, scratch, Some(dict))?;
    if used != src.len() {
        return Err(Error::TrailingData);
    }
    Ok(n)
}

/// Window limit of the `*_capped` decoders.
const CAPPED_MAX_WINDOW: u64 = 128 << 20;

/// Parse a frame header for a `*_capped` decoder with `room` bytes of output left. A declared
/// content size larger than `room` is reported before the window limit.
fn capped_header(
    src: &[u8],
    dict: Option<&ZstdDictionary>,
    room: usize,
) -> Result<FrameHeader, Error> {
    let hdr = parse_header(src, u64::MAX, dict)?;
    if hdr.content_size.is_some_and(|fcs| fcs > room as u64) {
        return Err(Error::OutputTooSmall);
    }
    if hdr.window_size > CAPPED_MAX_WINDOW {
        return Err(Error::WindowTooLarge);
    }
    Ok(hdr)
}

fn decode_owned(src: &[u8], dict: Option<&ZstdDictionary>, cap: usize) -> Result<Vec<u8>, Error> {
    let hdr = capped_header(src, dict, cap)?;
    let mut buf = Vec::new();
    let (used, n) = decode_frame::<false>(
        src,
        Output::Growing(&mut buf, cap),
        &hdr,
        &mut ZstdScratch::new(),
        dict,
    )?;
    if used != src.len() {
        return Err(Error::TrailingData);
    }
    buf.truncate(n);
    Ok(finish_owned(buf))
}

/// Release excess capacity of a decoded output buffer.
fn finish_owned(mut buf: Vec<u8>) -> Vec<u8> {
    if buf.capacity() > buf.len().saturating_mul(2) {
        buf.shrink_to_fit();
    }
    buf
}

enum Output<'a> {
    Fixed(&'a mut [u8]),
    Growing(&'a mut Vec<u8>, usize),
}

impl Output<'_> {
    fn limit(&self) -> usize {
        match self {
            Self::Fixed(dst) => dst.len(),
            Self::Growing(_, cap) => *cap,
        }
    }

    fn prepare(&mut self, end: usize) -> Result<&mut [u8], Error> {
        match self {
            Self::Fixed(dst) => Ok(dst),
            Self::Growing(buf, cap) => {
                let end = end.min(*cap);
                if end > buf.capacity() {
                    let target = end.max(buf.capacity().saturating_mul(2).min(*cap));
                    buf.try_reserve_exact(target - buf.len())
                        .map_err(|_| Error::AllocationFailed)?;
                }
                if end > buf.len() {
                    buf.resize(end, 0);
                }
                Ok(buf)
            }
        }
    }
}

/// Decode exactly one Zstandard frame (`src` must contain the whole frame and nothing
/// else) into `dst`, returning the number of bytes written.
///
/// `max_window` caps the frame's declared window size (the most history matches may
/// reference); it is checked before decoding begins. Output is written directly into `dst`,
/// so the window never costs extra memory, and a warm `scratch` makes the call
/// allocation-free.
///
/// # Errors
///
/// Every [`validate_frame_header`] error, plus [`Error::OutputTooSmall`] if `dst` cannot
/// hold the output, [`Error::BadChecksum`], [`Error::ContentSizeMismatch`],
/// [`Error::TrailingData`] if bytes follow the frame, and [`Error::Malformed`] for any
/// corrupt or truncated block. The contents of `dst` are unspecified after an error.
///
/// ```
/// use blosc_decode::zstd::{ZstdScratch, decompress_into};
/// // Single-segment frame: one raw block "hi" then one RLE block of three '!'.
/// let frame = [
///     0x28, 0xB5, 0x2F, 0xFD, 0x20, 5, // magic, descriptor, Frame_Content_Size = 5
///     0x10, 0x00, 0x00, b'h', b'i', // Raw_Block, 2 bytes
///     0x1B, 0x00, 0x00, b'!', // last RLE_Block, 3 bytes
/// ];
/// let mut scratch = ZstdScratch::new();
/// let mut out = [0u8; 8];
/// let n = decompress_into(&frame, &mut out, 1 << 20, &mut scratch)?;
/// assert_eq!(&out[..n], b"hi!!!");
/// # Ok::<(), blosc_decode::zstd::Error>(())
/// ```
pub fn decompress_into(
    src: &[u8],
    dst: &mut [u8],
    max_window: usize,
    scratch: &mut ZstdScratch,
) -> Result<usize, Error> {
    let hdr = validate_frame_header(src, max_window)?;
    decompress_validated_into(src, dst, &hdr, scratch)
}

/// [`decompress_into`] for a frame whose header was already returned by
/// [`validate_frame_header`] for this `src`.
pub(crate) fn decompress_validated_into(
    src: &[u8],
    dst: &mut [u8],
    hdr: &FrameHeader,
    scratch: &mut ZstdScratch,
) -> Result<usize, Error> {
    let (consumed, written) = decode_frame::<false>(src, Output::Fixed(dst), hdr, scratch, None)?;
    if consumed != src.len() {
        return Err(Error::TrailingData);
    }
    Ok(written)
}

/// Decode a sequence of concatenated Zstandard frames and skippable frames (as written by
/// `zstd` for multi-threaded or appended output) into `dst`, returning the total number of
/// bytes written.
///
/// Each Zstandard frame is decoded independently (matches never reach into a previous
/// frame's output) and must satisfy `max_window`. Skippable frames are skipped. An empty
/// `src` decodes to 0 bytes, like `ZSTD_decompress`.
///
/// # Errors
///
/// As [`decompress_into`], except that trailing data and skippable frames are accepted;
/// bytes that are neither a complete frame nor a complete skippable frame fail with
/// [`Error::BadMagic`] or [`Error::Malformed`].
///
/// ```
/// use blosc_decode::zstd::{ZstdScratch, decompress_frames_into};
/// let rle = |b: u8| [0x28, 0xB5, 0x2F, 0xFD, 0x20, 2, 0x13, 0x00, 0x00, b];
/// let skippable = [0x50, 0x2A, 0x4D, 0x18, 3, 0, 0, 0, 1, 2, 3];
/// let src = [&rle(b'a')[..], &skippable, &rle(b'b')].concat();
/// let mut out = [0u8; 4];
/// let n = decompress_frames_into(&src, &mut out, 1 << 20, &mut ZstdScratch::new())?;
/// assert_eq!(&out[..n], b"aabb");
/// # Ok::<(), blosc_decode::zstd::Error>(())
/// ```
pub fn decompress_frames_into(
    src: &[u8],
    dst: &mut [u8],
    max_window: usize,
    scratch: &mut ZstdScratch,
) -> Result<usize, Error> {
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    while in_pos < src.len() {
        let rest = &src[in_pos..];
        let Some((&magic_bytes, after_magic)) = rest.split_first_chunk::<4>() else {
            return Err(Error::Malformed);
        };
        if is_skippable_magic(u32::from_le_bytes(magic_bytes)) {
            let Some((&size_bytes, payload)) = after_magic.split_first_chunk::<4>() else {
                return Err(Error::Malformed);
            };
            let size = u32::from_le_bytes(size_bytes) as usize;
            if size > payload.len() {
                return Err(Error::Malformed);
            }
            in_pos += 8 + size;
            continue;
        }
        let hdr = validate_frame_header(rest, max_window)?;
        let (consumed, written) = decode_frame::<false>(
            rest,
            Output::Fixed(&mut dst[out_pos..]),
            &hdr,
            scratch,
            None,
        )?;
        in_pos += consumed;
        out_pos += written;
    }
    Ok(out_pos)
}

/// Decode the first `dst.len()` bytes of the Zstandard frame at the start of `src`, reading
/// `src` only as far as those bytes need. Returns the number of bytes written: `dst.len()`,
/// or the frame's whole size if it is shorter.
///
/// This is for partial reads of large frames, such as the leading rows of a chunk fetched
/// with an HTTP range request: `src` may be any prefix of the frame that covers the blocks
/// producing the first `dst.len()` bytes. A compressed block is needed in full (its
/// sequences are read from its end); a raw or RLE block only as far as `dst` reaches.
///
/// * Once `dst` is full, decoding stops, even in the middle of a block. Nothing after the
///   bytes that filled it is read or validated, and the content checksum is not verified.
/// * If the frame ends first (its last block is decoded before or exactly when `dst` fills),
///   it is checked like [`decompress_into`]: `Frame_Content_Size` and the content checksum
///   are verified, which needs the whole frame in `src`. Bytes after the frame are ignored.
/// * A frame whose declared `Frame_Content_Size` fits in `dst` is decoded whole, as above.
/// * An empty `dst` returns 0 after validating the header, without reading any block (even
///   for an empty frame).
///
/// `max_window` is checked as by [`decompress_into`]; like there, the window costs no memory
/// beyond `dst`, and a warm `scratch` makes the call allocation-free. The bytes written are
/// those a full decode writes first; corruption past them goes undetected. Bytes of `dst`
/// past the returned length are unspecified.
///
/// # Errors
///
/// Every [`validate_frame_header`] error (only a single Zstandard frame is decoded; a leading
/// skippable frame is [`Error::SkippableFrame`]), [`Error::Malformed`] if `src` ends before
/// `dst` is full or the frame ends, or for corrupt data in the blocks that were read, and
/// [`Error::ContentSizeMismatch`], [`Error::BadChecksum`] or [`Error::OutputTooSmall`] only
/// when the whole frame was to be decoded.
///
/// ```
/// use blosc_decode::zstd::{self, ZstdScratch, decompress_prefix_into};
/// // A frame declaring 7 bytes: a raw block "hi", then an RLE block of five '!'.
/// let frame = [
///     0x28, 0xB5, 0x2F, 0xFD, 0x20, 7, // magic, descriptor, Frame_Content_Size = 7
///     0x10, 0x00, 0x00, b'h', b'i', // Raw_Block, 2 bytes
///     0x2B, 0x00, 0x00, b'!', // last RLE_Block, 5 bytes
/// ];
/// let mut scratch = ZstdScratch::new();
/// let mut out = [0u8; 4];
/// // The first 4 bytes need only the first 15 bytes of the frame.
/// assert_eq!(decompress_prefix_into(&frame[..15], &mut out, 1 << 20, &mut scratch)?, 4);
/// assert_eq!(&out, b"hi!!");
/// // A truncated `src` that does not reach the 4th byte is an error.
/// assert_eq!(
///     decompress_prefix_into(&frame[..11], &mut out, 1 << 20, &mut scratch),
///     Err(zstd::Error::Malformed)
/// );
/// // A frame shorter than `dst` is decoded and verified whole.
/// let mut big = [0u8; 16];
/// assert_eq!(decompress_prefix_into(&frame, &mut big, 1 << 20, &mut scratch)?, 7);
/// assert_eq!(&big[..7], b"hi!!!!!");
/// # Ok::<(), zstd::Error>(())
/// ```
pub fn decompress_prefix_into(
    src: &[u8],
    dst: &mut [u8],
    max_window: usize,
    scratch: &mut ZstdScratch,
) -> Result<usize, Error> {
    let hdr = validate_frame_header(src, max_window)?;
    if dst.is_empty() {
        return Ok(0);
    }
    let result = if hdr.content_size.is_some_and(|fcs| fcs <= dst.len() as u64) {
        decode_frame::<false>(src, Output::Fixed(dst), &hdr, scratch, None)
    } else {
        decode_frame::<true>(src, Output::Fixed(dst), &hdr, scratch, None)
    };
    result.map(|(_, written)| written)
}

/// Decode the frame at the start of `src` (header already validated), returning
/// `(bytes consumed from src, bytes written to dst)`.
///
/// With `PREFIX` (only with [`Output::Fixed`]), decoding stops once the output is full; see
/// [`decompress_prefix_into`]. Without it, the declared content size must fit.
fn decode_frame<const PREFIX: bool>(
    src: &[u8],
    mut output: Output,
    hdr: &FrameHeader,
    scratch: &mut ZstdScratch,
    dict: Option<&ZstdDictionary>,
) -> Result<(usize, usize), Error> {
    if !PREFIX
        && let Some(fcs) = hdr.content_size
        && fcs > output.limit() as u64
    {
        return Err(Error::OutputTooSmall);
    }
    let limit = output.limit();

    scratch.reset_frame();
    let mut pos = hdr.header_len;
    let mut out_pos = 0usize;
    let (mut rep, history) = if let Some(d) = dict {
        scratch.seq.clone_from(&d.seq);
        scratch.huf_table = d.huf_table;
        scratch.huf_min_bits = d.huf_min_bits;
        scratch.huf_ready = true;
        (d.rep, d.content.as_slice())
    } else {
        ([1, 4, 8], &[][..])
    };

    loop {
        if PREFIX && out_pos == limit {
            return Ok((pos, out_pos));
        }
        let Some(&[b0, b1, b2]) = src.get(pos..pos + 3) else {
            return Err(Error::Malformed);
        };
        let bh = u32::from(b0) | (u32::from(b1) << 8) | (u32::from(b2) << 16);
        pos += 3;

        let last_block = (bh & 1) != 0;
        let block_type = (bh >> 1) & 3;
        let block_size = (bh >> 3) as usize;
        if block_size > hdr.block_max_size {
            return Err(Error::Malformed);
        }

        let room = if block_type == 2 {
            hdr.block_max_size
        } else {
            block_size
        };
        let dst = output.prepare(out_pos + room)?;
        if PREFIX && block_type < 2 && block_size > limit - out_pos {
            // A prefix decode needs only the start of this raw or RLE block.
            let fill = &mut dst[out_pos..];
            match block_type {
                0 => fill.copy_from_slice(src.get(pos..pos + fill.len()).ok_or(Error::Malformed)?),
                _ => fill.fill(*src.get(pos).ok_or(Error::Malformed)?),
            }
            return Ok((pos, limit));
        }
        match block_type {
            0 => {
                // Raw_Block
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
                // RLE_Block: `block_size` is the regenerated size; the payload is one byte.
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
                let Some(block_src) = src.get(pos..pos + block_size) else {
                    return Err(Error::Malformed);
                };
                pos += block_size;
                let block_start = out_pos;
                out_pos = match decode_compressed_block::<PREFIX>(
                    block_src, dst, out_pos, hdr, history, &mut rep, scratch,
                ) {
                    // A prefix decode filled `dst` inside this block.
                    Err(Error::OutputTooSmall)
                        if PREFIX && limit - block_start < hdr.block_max_size =>
                    {
                        return Ok((pos, limit));
                    }
                    Err(Error::OutputTooSmall)
                        if output.limit() - block_start >= hdr.block_max_size =>
                    {
                        return Err(Error::Malformed);
                    }
                    result => result?,
                };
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

    if let Some(fcs) = hdr.content_size
        && out_pos as u64 != fcs
    {
        return Err(Error::ContentSizeMismatch);
    }

    if hdr.has_checksum {
        let Some(&ck_bytes) = src.get(pos..pos + 4).and_then(|s| s.first_chunk::<4>()) else {
            return Err(Error::Malformed);
        };
        pos += 4;
        if xxh64(&output.prepare(out_pos)?[..out_pos], 0) as u32 != u32::from_le_bytes(ck_bytes) {
            return Err(Error::BadChecksum);
        }
    }

    Ok((pos, out_pos))
}

// ---------------------------------------------------------------------------
// Compressed block decoding: Literals + Sequences
// ---------------------------------------------------------------------------

/// Where a block's decoded literals live.
enum LiteralsSource<'a> {
    /// `Raw_Literals_Block`: the first `len` bytes of the borrowed slice, which runs on to
    /// the end of the block so the sequence fastloop can over-read it.
    Raw(&'a [u8], usize),
    /// RLE or Huffman literals decoded into `ZstdScratch::literals_buf[..len]`.
    Scratch(usize),
    /// Zero-sequence block whose literals were decoded/copied directly into `dst[out_pos..]`.
    Direct(usize),
}

/// Decode one compressed block into `dst[out_pos..]`, returning the output position after it.
///
/// With `PREFIX` (prefix decoding), a block that runs past the end of `dst` is decoded up to
/// that end and then fails with [`Error::OutputTooSmall`]. Without it, that error leaves
/// `dst` unspecified. Each instance has a single caller, so the full decoder's code is not
/// affected by the prefix decoder.
fn decode_compressed_block<const PREFIX: bool>(
    block_src: &[u8],
    dst: &mut [u8],
    out_pos: usize,
    hdr: &FrameHeader,
    history: &[u8],
    rep: &mut [usize; 3],
    scratch: &mut ZstdScratch,
) -> Result<usize, Error> {
    let block_max_size = hdr.block_max_size;
    if block_src.is_empty() {
        return Err(Error::Malformed);
    }
    let (lits_src, seq_offset) =
        decode_literals::<PREFIX>(block_src, block_max_size, &mut dst[out_pos..], scratch)?;
    if let LiteralsSource::Direct(lit_len) = lits_src {
        return Ok(out_pos + lit_len);
    }
    let seq_src = &block_src[seq_offset..];
    let (num_seq, bitstream_offset) = parse_sequences_header::<PREFIX>(seq_src, &mut scratch.seq)?;

    if num_seq == 0 {
        // Literals only: copy them straight to the output.
        let lits = match lits_src {
            LiteralsSource::Raw(lits, len) => &lits[..len],
            LiteralsSource::Scratch(len) => &scratch.literals_buf[..len],
            LiteralsSource::Direct(_) => unreachable!(),
        };
        let Some(out) = dst.get_mut(out_pos..out_pos + lits.len()) else {
            if PREFIX {
                let fill = &mut dst[out_pos..];
                fill.copy_from_slice(&lits[..fill.len()]);
            }
            return Err(Error::OutputTooSmall);
        };
        out.copy_from_slice(lits);
        return Ok(out_pos + lits.len());
    }

    let max_offset = usize::try_from(hdr.window_size).unwrap_or(usize::MAX);
    // Once the frame has surpassed its window, even the first sequence cannot use history.
    let history = if out_pos > max_offset { &[] } else { history };
    let check_window = max_offset < dst.len();
    let block_limit = out_pos.saturating_add(block_max_size).min(dst.len());

    if PREFIX && block_limit < out_pos.saturating_add(block_max_size) {
        // The block may run past the end of `dst`.
        let (lits, lits_len) = match lits_src {
            LiteralsSource::Raw(lits, len) => (lits, len),
            LiteralsSource::Scratch(len) => (&scratch.literals_buf[..], len),
            LiteralsSource::Direct(_) => unreachable!(),
        };
        let limits = SeqLimits {
            lits_len,
            block_limit,
            max_offset,
            history,
        };
        let bitstream = &seq_src[bitstream_offset..];
        return execute_sequences_to_end(
            bitstream,
            num_seq,
            lits,
            dst,
            out_pos,
            limits,
            rep,
            &scratch.seq,
        );
    }
    match lits_src {
        LiteralsSource::Raw(lits, lits_len) => {
            let limits = SeqLimits {
                lits_len,
                block_limit,
                max_offset,
                history,
            };
            if check_window {
                execute_sequences::<false, true>(
                    &seq_src[bitstream_offset..],
                    num_seq,
                    lits,
                    dst,
                    out_pos,
                    limits,
                    rep,
                    &scratch.seq,
                )
            } else {
                execute_sequences::<false, false>(
                    &seq_src[bitstream_offset..],
                    num_seq,
                    lits,
                    dst,
                    out_pos,
                    limits,
                    rep,
                    &scratch.seq,
                )
            }
        }
        LiteralsSource::Scratch(lits_len) => {
            let limits = SeqLimits {
                lits_len,
                block_limit,
                max_offset,
                history,
            };
            if check_window {
                execute_sequences::<true, true>(
                    &seq_src[bitstream_offset..],
                    num_seq,
                    &scratch.literals_buf,
                    dst,
                    out_pos,
                    limits,
                    rep,
                    &scratch.seq,
                )
            } else {
                execute_sequences::<true, false>(
                    &seq_src[bitstream_offset..],
                    num_seq,
                    &scratch.literals_buf,
                    dst,
                    out_pos,
                    limits,
                    rep,
                    &scratch.seq,
                )
            }
        }
        LiteralsSource::Direct(_) => unreachable!(),
    }
}

/// With `PREFIX`, a zero-sequence block's literals bypass the literals buffer only if they
/// fit in `dst_rem`.
fn decode_literals<'a, const PREFIX: bool>(
    src: &'a [u8],
    block_max_size: usize,
    dst_rem: &mut [u8],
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
                if end > src.len() {
                    return Err(Error::Malformed);
                }
                if src.len() == end + 1 && src[end] == 0 && (!PREFIX || regen_size <= dst_rem.len())
                {
                    let Some(out_slice) = dst_rem.get_mut(..regen_size) else {
                        return Err(Error::OutputTooSmall);
                    };
                    out_slice.copy_from_slice(&src[hdr_len..end]);
                    return Ok((LiteralsSource::Direct(regen_size), end));
                }
                Ok((LiteralsSource::Raw(&src[hdr_len..], regen_size), end))
            } else {
                let Some(&byte) = src.get(hdr_len) else {
                    return Err(Error::Malformed);
                };
                scratch.prepare_literals_buf(regen_size)?;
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
            if !single_stream && regen_size >= 4096 {
                ensure_huf_table2(scratch);
            }

            let is_zero_seq =
                src.len() == end + 1 && src[end] == 0 && (!PREFIX || regen_size <= dst_rem.len());
            let out_buf: &mut [u8] = if is_zero_seq {
                let Some(out_slice) = dst_rem.get_mut(..regen_size) else {
                    return Err(Error::OutputTooSmall);
                };
                out_slice
            } else {
                scratch.prepare_literals_buf(regen_size)?;
                &mut scratch.literals_buf[..regen_size]
            };

            if single_stream {
                huf_decode_1stream(comp_data, out_buf, &scratch.huf_table)?;
            } else {
                let table2 =
                    (regen_size >= 4096 && scratch.huf_x2_good).then_some(&scratch.huf_table2);
                huf_decode_4streams(comp_data, out_buf, &scratch.huf_table, table2)?;
            }

            if is_zero_seq {
                Ok((LiteralsSource::Direct(regen_size), end))
            } else {
                Ok((LiteralsSource::Scratch(regen_size), end))
            }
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
        let n = decode_fse_weights(fse_data, &mut scratch.huf_fse_table, &mut weights)?;
        (n, 1 + comp_size)
    };

    if num_weights == 0 || num_weights > 255 {
        return Err(Error::Malformed);
    }

    // Reconstruct the implicit last weight and verify the Kraft equality. Symbols are split
    // into four quarters of 64 with separate weight histograms, which both breaks the
    // store-to-load dependency of consecutive equal weights and gives each quarter its own
    // starting positions for the fill below.
    // (`weights[num_weights..]` is still zero.)
    let mut weight_sum = 0u32;
    let mut rank_count = [[0u16; 16]; 4];
    let mut max_weight = 0u8;
    for i in 0..64 {
        for (q, counts) in rank_count.iter_mut().enumerate() {
            let w = weights[q * 64 + i];
            max_weight = max_weight.max(w);
            counts[usize::from(w) & 15] += 1;
            weight_sum += (1u32 << (w & 15)) >> 1;
        }
    }
    if usize::from(max_weight) > HUF_MAX_LOG {
        return Err(Error::Malformed);
    }
    if weight_sum == 0 {
        return Err(Error::Malformed);
    }
    let table_log = (32 - weight_sum.leading_zeros()) as usize;
    if table_log > HUF_MAX_LOG {
        return Err(Error::Malformed);
    }
    let leftover = (1u32 << table_log) - weight_sum;
    if !leftover.is_power_of_two() {
        return Err(Error::Malformed);
    }
    // `leftover <= 2^(table_log - 1)`, so `last_weight <= table_log <= HUF_MAX_LOG`.
    let last_weight = leftover.trailing_zeros() as u8 + 1;
    max_weight = max_weight.max(last_weight);
    weights[num_weights] = last_weight;
    rank_count[num_weights >> 6][usize::from(last_weight)] += 1;

    // Canonical Huffman trees always have an even number (>= 2) of deepest-level (weight 1)
    // symbols; matching libzstd `HUF_readStats_wksp_internal`.
    let rank1 = rank_count[0][1] + rank_count[1][1] + rank_count[2][1] + rank_count[3][1];
    if rank1 < 2 || (rank1 & 1) != 0 {
        return Err(Error::Malformed);
    }

    // Build the flat 11-bit lookup table (2048 entries, 4 KiB) of `(symbol << 8) | nb_bits`.
    // Codes are canonical: weight classes occupy consecutive ranges in increasing weight
    // order, and within a class symbols appear in increasing order, each repeated
    // `2^(weight - 1 + scale)` times. Every weight is at most `table_log`, because
    // `2^(weight - 1) <= weight_sum < 2^table_log`.
    let scale = HUF_MAX_LOG - table_log;
    let mut next_pos = [[0usize; HUF_MAX_LOG + 1]; 4];
    let mut pos = 0usize;
    for w in 1..=HUF_MAX_LOG {
        for q in 0..4 {
            next_pos[q][w] = pos;
            pos += usize::from(rank_count[q][w]) << (w - 1 + scale);
        }
    }
    if pos != HUF_TABLE_SIZE {
        return Err(Error::Malformed);
    }
    // Fill the four quarters in lockstep: four independent position chains.
    scratch.huf_min_bits = (table_log + 1 - usize::from(max_weight)) as u8;
    scratch.huf_table2_ready = false;
    scratch.huf_x2_good = false;
    let table = &mut scratch.huf_table;
    for i in 0..64 {
        for (q, next_pos) in next_pos.iter_mut().enumerate() {
            let sym = q * 64 + i;
            let w = usize::from(weights[sym]);
            if w == 0 {
                continue;
            }
            let entry = ((sym as u16) << 8) | (table_log + 1 - w) as u16;
            let span = 1usize << (w - 1 + scale);
            let start = next_pos[w];
            next_pos[w] = start + span;
            let dst = &mut table[start..start + span];
            match span {
                1 => dst[0] = entry,
                2 => dst.copy_from_slice(&[entry; 2]),
                4 => dst.copy_from_slice(&[entry; 4]),
                _ => {
                    for chunk in dst.chunks_exact_mut(8) {
                        chunk.copy_from_slice(&[entry; 8]);
                    }
                }
            }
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

    // Fast loop: 5 symbols per reload while `ptr >= 8` and `op + 5 <= out_len`.
    while br.ptr >= 8 && op + 5 <= out_len {
        let (syms, consumed) = huf_decode_5(br.container, br.bits_consumed, table);
        dst[op..op + 5].copy_from_slice(&syms);
        op += 5;
        br.bits_consumed = consumed;
        br.reload_fast();
    }

    huf_decode_tail(&mut br, &mut dst[op..], table)
}

/// Decode five symbols from `container`, starting `bits_consumed` (`<= 8`) bits below its
/// top, returning them and the new `bits_consumed`.
///
/// A sentinel bit is planted at bit 0 and the container is shifted left as symbols are
/// consumed, so the new position is just the sentinel's `trailing_zeros`: five symbols take
/// at most 55 bits, `8 + 55 = 63` keeps the sentinel inside the word, and the lookups (which
/// read at most down to bit `64 - 8 - 44 - 11 = 1`) never see it.
#[inline(always)]
fn huf_decode_5(
    container: u64,
    bits_consumed: u32,
    table: &[u16; HUF_TABLE_SIZE],
) -> ([u8; 5], u32) {
    debug_assert!(bits_consumed <= 8);
    let mut c = (container | 1) << (bits_consumed & 63);
    let mut syms = [0u8; 5];
    for sym in &mut syms {
        let e = table[(c >> (64 - HUF_MAX_LOG)) as usize];
        *sym = (e >> 8) as u8;
        c = c.wrapping_shl(u32::from(e & 0xFF));
    }
    (syms, c.trailing_zeros())
}

/// Finish decoding a single Huffman stream to its exact end.
#[inline]
fn huf_decode_tail(
    br: &mut BackBitReader<'_>,
    dst: &mut [u8],
    table: &[u16; HUF_TABLE_SIZE],
) -> Result<(), Error> {
    let mut op = 0usize;
    // Four symbols (at most 44 bits) per checked reload while that many bits remain.
    loop {
        if !br.reload() {
            return Err(Error::Malformed);
        }
        if op + 4 > dst.len() || br.bits_remaining() < 4 * HUF_MAX_LOG as isize {
            break;
        }
        let mut c = br.container << br.bits_consumed;
        for out in &mut dst[op..op + 4] {
            let entry = table[(c >> (64 - HUF_MAX_LOG)) as usize];
            *out = (entry >> 8) as u8;
            c <<= entry & 0xFF;
            br.bits_consumed += u32::from(entry & 0xFF);
        }
        op += 4;
    }
    for out in &mut dst[op..] {
        if !br.reload() {
            return Err(Error::Malformed);
        }
        let c = br.container << (br.bits_consumed & 63);
        let entry = table[(c >> (64 - HUF_MAX_LOG)) as usize];
        let nb = u32::from(entry & 0xFF);
        if br.bits_remaining() < nb as isize {
            return Err(Error::Malformed);
        }
        *out = (entry >> 8) as u8;
        br.bits_consumed += nb;
    }
    if !br.is_exact_end() {
        return Err(Error::Malformed);
    }
    Ok(())
}

/// Lazily evaluate and populate `scratch.huf_table2` (11-bit double-symbol Huffman table)
/// using canonical `split` binary search: entries below `split` have `nb1 > 11 - min_bits`
/// and can never fit a second symbol, so only `table[split..]` needs a second lookup.
#[cfg(any(
    all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"),
    all(
        not(kani),
        feature = "simd",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ),
    all(
        feature = "simd",
        not(kani),
        target_arch = "wasm32",
        target_feature = "simd128"
    ),
    test
))]
fn ensure_huf_table2(scratch: &mut ZstdScratch) {
    if scratch.huf_table2_ready {
        return;
    }
    scratch.huf_table2_ready = true;
    let min_bits = u32::from(scratch.huf_min_bits);
    if min_bits >= HUF_MAX_LOG as u32 {
        scratch.huf_x2_good = false;
        return;
    }
    let max_first = (HUF_MAX_LOG as u32 - min_bits) as u16;
    let table = &scratch.huf_table;
    let split = table.partition_point(|&e| (e & 0xFF) > max_first);
    if HUF_TABLE_SIZE - split < 512 {
        scratch.huf_x2_good = false;
        return;
    }
    // Fast 64-entry stride-31 pre-check (~40 ns) to avoid building the 8 KiB table when
    // double-symbol hit rate is too low (e.g. high-entropy float streams).
    let mut sample_doubles = 0u32;
    for k in 0..64usize {
        let si = (k * 31) & (HUF_TABLE_SIZE - 1);
        let nb1 = u32::from(table[si] & 0xFF);
        let i2 = (si << nb1) & (HUF_TABLE_SIZE - 1);
        let nb2 = u32::from(table[i2] & 0xFF);
        sample_doubles += u32::from(nb1 + nb2 <= HUF_MAX_LOG as u32);
    }
    if sample_doubles < 20 {
        scratch.huf_x2_good = false;
        return;
    }

    let x2 = &mut scratch.huf_table2;
    for (i, slot) in x2[..split].iter_mut().enumerate() {
        let e1 = table[i];
        let nb1 = u32::from(e1 & 0xFF);
        let sym1 = u32::from(e1 >> 8);
        *slot = nb1 | (sym1 << 8) | (1u32 << 24);
    }
    for (offset, slot) in x2[split..].iter_mut().enumerate() {
        let i = split + offset;
        let e1 = table[i];
        let nb1 = u32::from(e1 & 0xFF);
        let sym1 = u32::from(e1 >> 8);
        let i2 = (i << nb1) & (HUF_TABLE_SIZE - 1);
        let e2 = table[i2];
        let nb2 = u32::from(e2 & 0xFF);
        let sym2 = u32::from(e2 >> 8);
        let sum = nb1 + nb2;
        *slot = if sum <= HUF_MAX_LOG as u32 {
            sum | (sym1 << 8) | (sym2 << 16) | (2u32 << 24)
        } else {
            nb1 | (sym1 << 8) | (1u32 << 24)
        };
    }
    scratch.huf_x2_good = true;
}

/// Decode a 4-stream Huffman literals block into `dst`, interleaving all 4 independent
/// `u64` bit-containers in one hot loop so the CPU overlaps all 4 table-lookup chains.
#[cfg_attr(
    not(all(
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
    )),
    allow(unused_variables)
)]
fn huf_decode_4streams(
    src: &[u8],
    dst: &mut [u8],
    table: &[u16; HUF_TABLE_SIZE],
    table2: Option<&[u32; HUF_TABLE_SIZE]>,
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

    let mut b0 = BackBitReader::new(in0)?;
    let mut b1 = BackBitReader::new(in1)?;
    let mut b2 = BackBitReader::new(in2)?;
    let mut b3 = BackBitReader::new(in3)?;

    let mut op = 0usize;
    let fast_limit = total - 3 * part;

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
    if fast_limit >= 5 && simd::has_avx2_bmi2() {
        let [op0, op1, op2, op3] = if let Some(x2) = table2.filter(|_| fast_limit >= 11) {
            // SAFETY: `simd::has_avx2_bmi2()` verified AVX2, BMI1, and BMI2 support,
            // `3 * part <= dst.len()`, `fast_limit >= 11`, and `b0..b3` were
            // initialized by `BackBitReader::new`.
            unsafe {
                simd::huf_decode_4streams_x2_avx2(
                    in0,
                    in1,
                    in2,
                    in3,
                    &mut b0.ptr,
                    &mut b0.container,
                    &mut b0.bits_consumed,
                    &mut b1.ptr,
                    &mut b1.container,
                    &mut b1.bits_consumed,
                    &mut b2.ptr,
                    &mut b2.container,
                    &mut b2.bits_consumed,
                    &mut b3.ptr,
                    &mut b3.container,
                    &mut b3.bits_consumed,
                    dst,
                    part,
                    x2,
                )
            }
        } else {
            // SAFETY: `simd::has_avx2_bmi2()` verified AVX2, BMI1, and BMI2 support,
            // `3 * part <= dst.len()`, and `b0..b3` were initialized by `BackBitReader::new`.
            let n = unsafe {
                simd::huf_decode_4streams_x1_avx2(
                    in0,
                    in1,
                    in2,
                    in3,
                    &mut b0.ptr,
                    &mut b0.container,
                    &mut b0.bits_consumed,
                    &mut b1.ptr,
                    &mut b1.container,
                    &mut b1.bits_consumed,
                    &mut b2.ptr,
                    &mut b2.container,
                    &mut b2.bits_consumed,
                    &mut b3.ptr,
                    &mut b3.container,
                    &mut b3.bits_consumed,
                    dst,
                    part,
                    table,
                )
            };
            [n, n, n, n]
        };
        let (d0, rest) = dst.split_at_mut(part);
        let (d1, rest) = rest.split_at_mut(part);
        let (d2, d3) = rest.split_at_mut(part);
        huf_decode_tail(&mut b0, &mut d0[op0..], table)?;
        huf_decode_tail(&mut b1, &mut d1[op1..], table)?;
        huf_decode_tail(&mut b2, &mut d2[op2..], table)?;
        huf_decode_tail(&mut b3, &mut d3[op3..], table)?;
        return Ok(());
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ))]
    if fast_limit >= 5 {
        let [op0, op1, op2, op3] = if let Some(x2) = table2.filter(|_| fast_limit >= 11) {
            // SAFETY: `3 * part <= dst.len()`, `fast_limit >= 11`, and `b0..b3` were
            // initialized by `BackBitReader::new`.
            unsafe {
                simd_neon::huf_decode_4streams_x2_neon(
                    in0,
                    in1,
                    in2,
                    in3,
                    &mut b0.ptr,
                    &mut b0.container,
                    &mut b0.bits_consumed,
                    &mut b1.ptr,
                    &mut b1.container,
                    &mut b1.bits_consumed,
                    &mut b2.ptr,
                    &mut b2.container,
                    &mut b2.bits_consumed,
                    &mut b3.ptr,
                    &mut b3.container,
                    &mut b3.bits_consumed,
                    dst,
                    part,
                    x2,
                )
            }
        } else {
            // SAFETY: `3 * part <= dst.len()` and `b0..b3` were initialized by `BackBitReader::new`.
            let n = unsafe {
                simd_neon::huf_decode_4streams_x1_neon(
                    in0,
                    in1,
                    in2,
                    in3,
                    &mut b0.ptr,
                    &mut b0.container,
                    &mut b0.bits_consumed,
                    &mut b1.ptr,
                    &mut b1.container,
                    &mut b1.bits_consumed,
                    &mut b2.ptr,
                    &mut b2.container,
                    &mut b2.bits_consumed,
                    &mut b3.ptr,
                    &mut b3.container,
                    &mut b3.bits_consumed,
                    dst,
                    part,
                    table,
                )
            };
            [n, n, n, n]
        };
        let (d0, rest) = dst.split_at_mut(part);
        let (d1, rest) = rest.split_at_mut(part);
        let (d2, d3) = rest.split_at_mut(part);
        huf_decode_tail(&mut b0, &mut d0[op0..], table)?;
        huf_decode_tail(&mut b1, &mut d1[op1..], table)?;
        huf_decode_tail(&mut b2, &mut d2[op2..], table)?;
        huf_decode_tail(&mut b3, &mut d3[op3..], table)?;
        return Ok(());
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    if fast_limit >= 5 {
        let [op0, op1, op2, op3] = if let Some(x2) = table2.filter(|_| fast_limit >= 11) {
            // SAFETY: `3 * part <= dst.len()`, `fast_limit >= 11`, and `b0..b3` were
            // initialized by `BackBitReader::new`.
            unsafe {
                simd_wasm128::huf_decode_4streams_x2_wasm128(
                    in0,
                    in1,
                    in2,
                    in3,
                    &mut b0.ptr,
                    &mut b0.container,
                    &mut b0.bits_consumed,
                    &mut b1.ptr,
                    &mut b1.container,
                    &mut b1.bits_consumed,
                    &mut b2.ptr,
                    &mut b2.container,
                    &mut b2.bits_consumed,
                    &mut b3.ptr,
                    &mut b3.container,
                    &mut b3.bits_consumed,
                    dst,
                    part,
                    x2,
                )
            }
        } else {
            // SAFETY: `3 * part <= dst.len()` and `b0..b3` were initialized by `BackBitReader::new`.
            let n = unsafe {
                simd_wasm128::huf_decode_4streams_x1_wasm128(
                    in0,
                    in1,
                    in2,
                    in3,
                    &mut b0.ptr,
                    &mut b0.container,
                    &mut b0.bits_consumed,
                    &mut b1.ptr,
                    &mut b1.container,
                    &mut b1.bits_consumed,
                    &mut b2.ptr,
                    &mut b2.container,
                    &mut b2.bits_consumed,
                    &mut b3.ptr,
                    &mut b3.container,
                    &mut b3.bits_consumed,
                    dst,
                    part,
                    table,
                )
            };
            [n, n, n, n]
        };
        let (d0, rest) = dst.split_at_mut(part);
        let (d1, rest) = rest.split_at_mut(part);
        let (d2, d3) = rest.split_at_mut(part);
        huf_decode_tail(&mut b0, &mut d0[op0..], table)?;
        huf_decode_tail(&mut b1, &mut d1[op1..], table)?;
        huf_decode_tail(&mut b2, &mut d2[op2..], table)?;
        huf_decode_tail(&mut b3, &mut d3[op3..], table)?;
        return Ok(());
    }

    let (d0, rest) = dst.split_at_mut(part);
    let (d1, rest) = rest.split_at_mut(part);
    let (d2, d3) = rest.split_at_mut(part);

    // Normalize initial `bits_consumed` (`1..=8`) to `0..=7` so sentinel-bit containers
    // can safely decode 5 symbols/stream (`7 + 5*11 = 62 < 64`, 20 bytes per reload).
    if b0.ptr >= 8 {
        b0.reload_fast();
    }
    if b1.ptr >= 8 {
        b1.reload_fast();
    }
    if b2.ptr >= 8 {
        b2.reload_fast();
    }
    if b3.ptr >= 8 {
        b3.reload_fast();
    }

    if b0.bits_consumed <= 7
        && b1.bits_consumed <= 7
        && b2.bits_consumed <= 7
        && b3.bits_consumed <= 7
    {
        let mut c0 = (b0.container | 1).wrapping_shl(b0.bits_consumed);
        let mut c1 = (b1.container | 1).wrapping_shl(b1.bits_consumed);
        let mut c2 = (b2.container | 1).wrapping_shl(b2.bits_consumed);
        let mut c3 = (b3.container | 1).wrapping_shl(b3.bits_consumed);

        macro_rules! safe_step_x1 {
            ($c:ident) => {{
                let e = table[($c >> 53) as usize];
                $c = $c.wrapping_shl(u32::from(e));
                (e >> 8) as u8
            }};
        }

        // Batched 4-stream interleaved x 5-unrolled loop using `chunks_exact_mut(5)`
        // (eliminates per-iteration output bounds checks and `b_k.ptr >= 8` checks).
        while op + 5 <= fast_limit && b0.ptr >= 8 && b1.ptr >= 8 && b2.ptr >= 8 && b3.ptr >= 8 {
            let n_o = (fast_limit - op) / 5;
            let rem_p = (b0.ptr - 8).min(b1.ptr - 8).min(b2.ptr - 8).min(b3.ptr - 8);
            let iters = n_o.min((rem_p >> 3) + 1);
            let span = iters * 5;
            for (((o0, o1), o2), o3) in d0[op..op + span]
                .chunks_exact_mut(5)
                .zip(d1[op..op + span].chunks_exact_mut(5))
                .zip(d2[op..op + span].chunks_exact_mut(5))
                .zip(d3[op..op + span].chunks_exact_mut(5))
            {
                let s00 = safe_step_x1!(c0);
                let s10 = safe_step_x1!(c1);
                let s20 = safe_step_x1!(c2);
                let s30 = safe_step_x1!(c3);

                let s01 = safe_step_x1!(c0);
                let s11 = safe_step_x1!(c1);
                let s21 = safe_step_x1!(c2);
                let s31 = safe_step_x1!(c3);

                let s02 = safe_step_x1!(c0);
                let s12 = safe_step_x1!(c1);
                let s22 = safe_step_x1!(c2);
                let s32 = safe_step_x1!(c3);

                let s03 = safe_step_x1!(c0);
                let s13 = safe_step_x1!(c1);
                let s23 = safe_step_x1!(c2);
                let s33 = safe_step_x1!(c3);

                let s04 = safe_step_x1!(c0);
                let s14 = safe_step_x1!(c1);
                let s24 = safe_step_x1!(c2);
                let s34 = safe_step_x1!(c3);

                o0.copy_from_slice(&[s00, s01, s02, s03, s04]);
                o1.copy_from_slice(&[s10, s11, s12, s13, s14]);
                o2.copy_from_slice(&[s20, s21, s22, s23, s24]);
                o3.copy_from_slice(&[s30, s31, s32, s33, s34]);

                let tz0 = c0.trailing_zeros();
                b0.ptr -= (tz0 >> 3) as usize;
                let k0: [u8; 8] = b0.src[b0.ptr..b0.ptr + 8].try_into().unwrap();
                b0.container = u64::from_le_bytes(k0);
                c0 = (b0.container | 1).wrapping_shl(tz0 & 7);

                let tz1 = c1.trailing_zeros();
                b1.ptr -= (tz1 >> 3) as usize;
                let k1: [u8; 8] = b1.src[b1.ptr..b1.ptr + 8].try_into().unwrap();
                b1.container = u64::from_le_bytes(k1);
                c1 = (b1.container | 1).wrapping_shl(tz1 & 7);

                let tz2 = c2.trailing_zeros();
                b2.ptr -= (tz2 >> 3) as usize;
                let k2: [u8; 8] = b2.src[b2.ptr..b2.ptr + 8].try_into().unwrap();
                b2.container = u64::from_le_bytes(k2);
                c2 = (b2.container | 1).wrapping_shl(tz2 & 7);

                let tz3 = c3.trailing_zeros();
                b3.ptr -= (tz3 >> 3) as usize;
                let k3: [u8; 8] = b3.src[b3.ptr..b3.ptr + 8].try_into().unwrap();
                b3.container = u64::from_le_bytes(k3);
                c3 = (b3.container | 1).wrapping_shl(tz3 & 7);
            }
            op += span;
        }

        b0.bits_consumed = c0.trailing_zeros();
        b1.bits_consumed = c1.trailing_zeros();
        b2.bits_consumed = c2.trailing_zeros();
        b3.bits_consumed = c3.trailing_zeros();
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

    // Keep at least 33 bits buffered (more than any single read needs) with one 4-byte
    // load while 4 bytes remain, falling back to bytes at the end of the input.
    macro_rules! refill {
        () => {
            if bit_count_in_buf <= 32 {
                if let Some(chunk) = src.get(byte_pos..).and_then(<[u8]>::first_chunk::<4>) {
                    bit_buf |= u64::from(u32::from_le_bytes(*chunk)) << bit_count_in_buf;
                    byte_pos += 4;
                    bit_count_in_buf += 32;
                } else {
                    while bit_count_in_buf <= 56 && byte_pos < src.len() {
                        bit_buf |= u64::from(src[byte_pos]) << bit_count_in_buf;
                        byte_pos += 1;
                        bit_count_in_buf += 8;
                    }
                }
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

/// Decode FSE-compressed Huffman weights (RFC 8878 Section 4.2.1.2) from `src` into
/// `weights`, returning how many were decoded.
fn decode_fse_weights(
    src: &[u8],
    table: &mut [HufFseEntry; 1 << HUF_FSE_MAX_LOG],
    weights: &mut [u8; 256],
) -> Result<usize, Error> {
    let mut counts = [0i16; HUF_WEIGHT_MAX_SYMBOL + 1];
    let (table_log, num_syms, header_len) =
        read_fse_norm_counts(src, HUF_WEIGHT_MAX_SYMBOL, HUF_FSE_MAX_LOG, &mut counts)?;
    build_fse_table(
        &counts[..num_syms],
        table_log,
        |i, symbol, next_state, nb_bits| {
            table[i] = HufFseEntry {
                next_state,
                symbol,
                nb_bits,
            };
        },
    )?;

    let mut br = BackBitReader::new(&src[header_len..])?;
    if br.bits_remaining() < 2 * (table_log as isize) {
        return Err(Error::Malformed);
    }
    // Two interleaved states. States are below `1 << table_log <= 64` by construction; the
    // mask keeps indexing panic-free regardless.
    let mut state1 = br.read_bits_unchecked(table_log) as usize;
    let mut state2 = br.read_bits_unchecked(table_log) as usize;
    if !br.reload() {
        return Err(Error::Malformed);
    }
    let mut n = 0usize;

    // While at least 8 more bytes precede the container, the stream cannot end within the
    // next four symbols (at most 6 bits each), so decode them without end-of-stream checks.
    while br.ptr >= 8 && n + 4 <= 255 {
        br.reload_fast();
        for _ in 0..2 {
            let e1 = table[state1 & 63];
            weights[n] = e1.symbol;
            state1 = usize::from(e1.next_state) + br.read_bits_unchecked(e1.nb_bits) as usize;
            let e2 = table[state2 & 63];
            weights[n + 1] = e2.symbol;
            state2 = usize::from(e2.next_state) + br.read_bits_unchecked(e2.nb_bits) as usize;
            n += 2;
        }
    }

    // Tail: stop once the next state update would need more bits than remain, emitting
    // the other state's final symbol.
    loop {
        if n >= 255 {
            return Err(Error::Malformed);
        }
        let e1 = table[state1 & 63];
        weights[n] = e1.symbol;
        n += 1;
        if br.bits_remaining() < e1.nb_bits as isize {
            if n >= 255 {
                return Err(Error::Malformed);
            }
            weights[n] = table[state2 & 63].symbol;
            return Ok(n + 1);
        }
        state1 = usize::from(e1.next_state) + br.read_bits_unchecked(e1.nb_bits) as usize;
        if !br.reload() {
            return Err(Error::Malformed);
        }

        if n >= 255 {
            return Err(Error::Malformed);
        }
        let e2 = table[state2 & 63];
        weights[n] = e2.symbol;
        n += 1;
        if br.bits_remaining() < e2.nb_bits as isize {
            if n >= 255 {
                return Err(Error::Malformed);
            }
            weights[n] = table[state1 & 63].symbol;
            return Ok(n + 1);
        }
        state2 = usize::from(e2.next_state) + br.read_bits_unchecked(e2.nb_bits) as usize;
        if !br.reload() {
            return Err(Error::Malformed);
        }
    }
}

/// Build an FSE decoding table from normalized `counts` (RFC 8878 Section 4.1.1), calling
/// `emit(state, symbol, next_state_base, nb_bits)` for each of the `1 << table_log` states.
#[inline(always)]
fn build_fse_table(
    counts: &[i16],
    table_log: u8,
    mut emit: impl FnMut(usize, u8, u16, u8),
) -> Result<(), Error> {
    const MAX_TABLE: usize = 1 << LL_MAX_LOG;
    let table_size = 1usize << table_log;
    let table_mask = table_size - 1;
    let step = (table_size >> 1) + (table_size >> 3) + 3;
    // `symbols[state]`; 8 spare bytes absorb the over-writes of the fast spread.
    let mut symbols = [0u8; MAX_TABLE + 8];
    let mut sym_next = [0u16; 64];

    // "Less than 1" probability symbols take one state each at the top of the table.
    let mut high_threshold = table_size - 1;
    for (s, &c) in counts.iter().enumerate() {
        if c == -1 {
            symbols[high_threshold] = s as u8;
            high_threshold = high_threshold.wrapping_sub(1);
            sym_next[s] = 1;
        } else {
            sym_next[s] = c as u16;
        }
    }

    if high_threshold == table_size - 1 {
        // No low-probability symbols: lay the symbols down in order 8 bytes at a time, then
        // scatter them 4 at a time with the fixed step (libzstd `FSE_buildDTable_internal`).
        let mut spread = [0u8; MAX_TABLE + 8];
        let mut pos = 0usize;
        for (s, &c) in counts.iter().enumerate() {
            if c > 0 {
                let run = [s as u8; 8];
                let n = c as usize;
                let mut i = 0;
                loop {
                    spread[pos + i..pos + i + 8].copy_from_slice(&run);
                    i += 8;
                    if i >= n {
                        break;
                    }
                }
                pos += n;
            }
        }
        let mut p0 = 0usize;
        for chunk in spread[..table_size].chunks_exact(4) {
            let p1 = (p0 + step) & table_mask;
            let p2 = (p1 + step) & table_mask;
            let p3 = (p2 + step) & table_mask;
            symbols[p0] = chunk[0];
            symbols[p1] = chunk[1];
            symbols[p2] = chunk[2];
            symbols[p3] = chunk[3];
            p0 = (p3 + step) & table_mask;
        }
    } else {
        let mut position = 0usize;
        for (s, &c) in counts.iter().enumerate() {
            if c > 0 {
                for _ in 0..c {
                    symbols[position] = s as u8;
                    position = (position + step) & table_mask;
                    while position > high_threshold {
                        position = (position + step) & table_mask;
                    }
                }
            }
        }
        if position != 0 {
            return Err(Error::Malformed);
        }
    }

    let shift = 9 - table_log;
    for (state, &sym) in symbols[..table_size].iter().enumerate() {
        let next = &mut sym_next[usize::from(sym) & 63];
        let next_state = usize::from(*next);
        *next += 1;
        let lut = FSE_NEXT_LUT[next_state & 1023];
        let nb_bits = table_log - (lut >> 12) as u8;
        let base = (lut & 0x01FF) >> shift;
        emit(state, sym, base, nb_bits);
    }
    Ok(())
}

/// Populate `table[..1 << table_log]` for a single known `SeqKind` so the symbol-info
/// lookup is monomorphized (no per-state `match kind`) and slice indexing is bounds-check-free.
fn fill_seq_fse_table<const KIND: u8>(
    counts: &[i16],
    table_log: u8,
    table: &mut [SeqFseEntry],
) -> Result<(), Error> {
    let kind = match KIND {
        0 => SeqKind::Ll,
        1 => SeqKind::Of,
        _ => SeqKind::Ml,
    };
    let table_size = 1usize << table_log;
    let out = &mut table[..table_size];
    build_fse_table(counts, table_log, |i, sym, next_state, nb_bits| {
        let (base_value, nb_add_bits) = seq_symbol_info(kind, usize::from(sym));
        out[i] = SeqFseEntry {
            base_value,
            next_state,
            nb_add_bits,
            nb_bits,
        };
    })
}

/// Read an FSE table description for a sequence field into `table`.
/// Returns `(accuracy_log, bytes_consumed)`.
fn read_seq_fse_table(
    src: &[u8],
    kind: SeqKind,
    table: &mut [SeqFseEntry],
) -> Result<(u8, usize), Error> {
    let mut counts = [0i16; 64];
    let (table_log, num_syms, bytes_consumed) =
        read_fse_norm_counts(src, kind.max_symbol(), kind.max_log(), &mut counts)?;
    match kind {
        SeqKind::Ll => fill_seq_fse_table::<0>(&counts[..num_syms], table_log, table)?,
        SeqKind::Of => fill_seq_fse_table::<1>(&counts[..num_syms], table_log, table)?,
        SeqKind::Ml => fill_seq_fse_table::<2>(&counts[..num_syms], table_log, table)?,
    }
    Ok((table_log, bytes_consumed))
}

// ---------------------------------------------------------------------------
// Sequences header parsing & fused FSE decode + execution fastloop
// ---------------------------------------------------------------------------

/// Parse the sequences section header and apply its table modes to `tables`.
/// Returns `(Number_of_Sequences, offset of the sequence bitstream)`.
///
/// `PREFIX` only gives each [`decode_compressed_block`] instance its own copy to inline.
fn parse_sequences_header<const PREFIX: bool>(
    src: &[u8],
    tables: &mut SeqTables,
) -> Result<(usize, usize), Error> {
    let Some(&b0) = src.first() else {
        return Err(Error::Malformed);
    };
    let (num_seq, mut pos) = match b0 {
        0 => (0, 1),
        1..=127 => (usize::from(b0), 1),
        128..=254 => {
            let Some(&b1) = src.get(1) else {
                return Err(Error::Malformed);
            };
            ((usize::from(b0 - 128) << 8) + usize::from(b1), 2)
        }
        255 => {
            let Some(&[b1, b2]) = src.get(1..3) else {
                return Err(Error::Malformed);
            };
            (usize::from(u16::from_le_bytes([b1, b2])) + 0x7F00, 3)
        }
    };
    if num_seq == 0 {
        // No sequences (1-byte `0x00` or 2-byte `0x80 0x00`): the block must end here.
        if src.len() != pos {
            return Err(Error::Malformed);
        }
        return Ok((0, pos));
    }

    let Some(&modes) = src.get(pos) else {
        return Err(Error::Malformed);
    };
    pos += 1;
    // Reserved bits [1..0] must be 0.
    if (modes & 3) != 0 {
        return Err(Error::Malformed);
    }
    pos += tables.ll.update(modes >> 6, &src[pos..], SeqKind::Ll)?;
    pos += tables
        .of
        .update((modes >> 4) & 3, &src[pos..], SeqKind::Of)?;
    pos += tables
        .ml
        .update((modes >> 2) & 3, &src[pos..], SeqKind::Ml)?;
    Ok((num_seq, pos))
}

/// Bounds for executing one block's sequences.
#[derive(Clone, Copy)]
struct SeqLimits<'a> {
    history: &'a [u8],
    /// Number of valid literal bytes at the start of the literals slice.
    lits_len: usize,
    /// End of this block's output: `min(block start + Block_Maximum_Size, dst.len())`.
    block_limit: usize,
    /// Largest match offset the frame window allows.
    max_offset: usize,
}

/// A decoded sequence whose offset has been resolved against the repeat-offset history.
#[derive(Clone, Copy)]
struct Sequence {
    lit_len: usize,
    match_len: usize,
    offset: usize,
}

/// Output bytes of headroom the fastloop requires past the end of a sequence. Its wild
/// copies (including 64-byte unrolled AVX2 match loops) write at most 64 bytes past
/// `seq_end`.
const FASTLOOP_OUT_SLACK: usize = 64;

/// The `n` (`0..=63`) most significant bits of `x`.
#[inline(always)]
fn top_bits(x: u64, n: u32) -> usize {
    ((x >> 1) >> (63 - n)) as usize
}

/// Resolve an `Offset_Value` to a match offset and update the repeat-offset history
/// (RFC 8878 Section 3.1.2.5).
///
/// `of_code` is the offset symbol (its `nb_add_bits`): `Offset_Value > 3` exactly when
/// `of_code > 1`, and branching on the code resolves as soon as the table entry is loaded,
/// without waiting for the extra bits. An invalid repeat (`rep[0] - 1 == 0`) yields offset
/// 0, which the executors reject.
#[inline(always)]
pub(crate) fn resolve_offset(
    of_code: u8,
    offset_value: u32,
    lit_len: usize,
    rep: &mut [usize; 3],
) -> usize {
    debug_assert_eq!(of_code > 1, offset_value > 3);
    let [r0, r1, r2] = *rep;
    let idx = (offset_value as usize).wrapping_sub(usize::from(lit_len != 0));
    let r01 = core::hint::select_unpredictable(idx == 0, r0, r1);
    let r23 = core::hint::select_unpredictable(idx == 2, r2, r0.wrapping_sub(1));
    let rep_off = core::hint::select_unpredictable(idx < 2, r01, r23);
    let offset = core::hint::select_unpredictable(
        of_code > 1,
        offset_value.wrapping_sub(3) as usize,
        rep_off,
    );
    let new_r2 = core::hint::select_unpredictable(idx >= 2, r1, r2);
    let new_r1 = core::hint::select_unpredictable(idx != 0, r0, r1);
    *rep = [offset, new_r1, new_r2];
    offset
}

/// Decode the extra bits and next states of a sequence whose extra bits total more than
/// 31 (only possible with very long lengths or offsets); needs a mid-sequence reload.
#[cold]
#[inline(never)]
fn decode_long_sequence_bits<'a>(
    mut br: BackBitReader<'a>,
    ll_e: SeqFseEntry,
    of_e: SeqFseEntry,
    ml_e: SeqFseEntry,
) -> Result<(BackBitReader<'a>, u32, usize, usize, [usize; 3]), Error> {
    let of_extra = br.read_bits_unchecked(of_e.nb_add_bits);
    if !br.reload() {
        return Err(Error::Malformed);
    }
    let ml_extra = br.read_bits_unchecked(ml_e.nb_add_bits);
    let ll_extra = br.read_bits_unchecked(ll_e.nb_add_bits);
    if !br.reload() {
        return Err(Error::Malformed);
    }
    let ll_state = ll_e.next_state as usize + br.read_bits_unchecked(ll_e.nb_bits) as usize;
    let ml_state = ml_e.next_state as usize + br.read_bits_unchecked(ml_e.nb_bits) as usize;
    let of_state = of_e.next_state as usize + br.read_bits_unchecked(of_e.nb_bits) as usize;
    Ok((
        br,
        of_e.base_value + of_extra,
        (ml_e.base_value + ml_extra) as usize,
        (ll_e.base_value + ll_extra) as usize,
        [ll_state, ml_state, of_state],
    ))
}

/// Copy a match whose `offset` is below 16 (so it overlaps its own output) to
/// `dst[op..op + len]`. May write up to 16 bytes past `op + len`.
#[inline(never)]
fn copy_match_short_offset(dst: &mut [u8], op: usize, offset: usize, len: usize) {
    let end = op + len;
    if offset == 1 {
        let pattern = [dst[op - 1]; 16];
        for chunk in dst[op..op + len.next_multiple_of(16)].chunks_exact_mut(16) {
            chunk.copy_from_slice(&pattern);
        }
        return;
    }
    // Write the first 8 bytes so that the remaining copy distance is a multiple of the
    // offset that is at least 8 (libzstd `ZSTD_overlapCopy8`), then copy 8-byte chunks.
    let mut src = op - offset;
    if offset < 8 {
        const ADVANCE: [usize; 8] = [0, 1, 2, 1, 4, 4, 4, 4];
        const RETREAT: [usize; 8] = [8, 8, 8, 7, 8, 9, 10, 11];
        for i in 0..4 {
            dst[op + i] = dst[src + i];
        }
        src += ADVANCE[offset];
        dst.copy_within(src..src + 4, op + 4);
        src = src + 8 - RETREAT[offset];
    } else {
        dst.copy_within(src..src + 8, op);
        src += 8;
    }
    let mut op = op + 8;
    while op < end {
        dst.copy_within(src..src + 8, op);
        op += 8;
        src += 8;
    }
}

/// Validate and execute one sequence with exact copies (no writes past the sequence).
/// Used near the end of a block and to classify errors. Returns the new output and literal
/// positions.
#[cold]
#[inline(never)]
fn execute_sequence_exact(
    dst: &mut [u8],
    out_pos: usize,
    lits: &[u8],
    lit_pos: usize,
    seq: Sequence,
    limits: SeqLimits<'_>,
) -> Result<(usize, usize), Error> {
    let lit_end = lit_pos + seq.lit_len;
    if lit_end > limits.lits_len {
        return Err(Error::Malformed);
    }
    let match_start = out_pos + seq.lit_len;
    let seq_end = match_start + seq.match_len;
    if seq_end > limits.block_limit {
        return Err(if seq_end > dst.len() {
            Error::OutputTooSmall
        } else {
            Error::Malformed
        });
    }
    dst[out_pos..match_start].copy_from_slice(&lits[lit_pos..lit_end]);
    let mut pos = match_start;
    if seq.offset > match_start {
        // The dictionary is a virtual prefix. Once the source crosses zero,
        // normal LZ copying handles the output portion, including overlap.
        if match_start > limits.max_offset {
            return Err(Error::Malformed);
        }
        let back = seq.offset - match_start;
        let start = limits
            .history
            .len()
            .checked_sub(back)
            .ok_or(Error::Malformed)?;
        let n = back.min(seq.match_len);
        dst[pos..pos + n].copy_from_slice(&limits.history[start..start + n]);
        pos += n;
    } else if seq.offset == 0 || seq.offset > limits.max_offset {
        return Err(Error::Malformed);
    }
    if pos < seq_end {
        crate::lz4::copy_match_general(dst, pos, seq.offset, seq_end - pos);
    }
    Ok((seq_end, lit_end))
}

/// Prefix decoding: write the part of a sequence (whose literal count is valid) that runs
/// past the end of `dst` up to that end, so `dst` holds every output byte before it. Returns
/// [`Error::OutputTooSmall`], or [`Error::Malformed`] for a match offset that
/// [`execute_sequence_exact`] rejects.
#[cold]
#[inline(never)]
fn execute_sequence_to_end(
    dst: &mut [u8],
    out_pos: usize,
    lits: &[u8],
    lit_pos: usize,
    seq: Sequence,
    limits: SeqLimits<'_>,
) -> Error {
    let end = dst.len();
    let match_start = out_pos + seq.lit_len;
    if match_start >= end {
        dst[out_pos..].copy_from_slice(&lits[lit_pos..lit_pos + (end - out_pos)]);
        return Error::OutputTooSmall;
    }
    let head = Sequence {
        match_len: end - match_start,
        ..seq
    };
    let limits = SeqLimits {
        block_limit: end,
        ..limits
    };
    match execute_sequence_exact(dst, out_pos, lits, lit_pos, head, limits) {
        Ok(_) => Error::OutputTooSmall,
        Err(e) => e,
    }
}

/// Prefix decoding: [`execute_sequences`] for a block that may run past the end of `dst`.
/// It writes the block up to that end and then fails with [`Error::OutputTooSmall`], without
/// decoding anything after it except the current sequence's bits. Every sequence takes the
/// exactly checked path, as the last ones of a block do in [`execute_sequences`], whose
/// checked loop this mirrors.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_sequences_to_end(
    bitstream: &[u8],
    num_seq: usize,
    lits: &[u8],
    dst: &mut [u8],
    mut out_pos: usize,
    limits: SeqLimits<'_>,
    rep: &mut [usize; 3],
    t: &SeqTables,
) -> Result<usize, Error> {
    assert!(limits.lits_len <= lits.len());
    let mut br = BackBitReader::new(bitstream)?;
    if br.bits_remaining() < isize::from(t.ll.log) + isize::from(t.of.log) + isize::from(t.ml.log) {
        return Err(Error::Malformed);
    }
    let mut ll_state = br.read_bits_unchecked(t.ll.log) as usize;
    let mut of_state = br.read_bits_unchecked(t.of.log) as usize;
    let mut ml_state = br.read_bits_unchecked(t.ml.log) as usize;
    let mut reps = *rep;
    let mut lit_pos = 0usize;
    let mut seqs_left = num_seq;
    while seqs_left > 0 {
        if out_pos == dst.len() {
            return Err(Error::OutputTooSmall);
        }
        let ll_e = t.ll.entries[ll_state & ((1 << LL_MAX_LOG) - 1)];
        let of_e = t.of.entries[of_state & ((1 << OF_MAX_LOG) - 1)];
        let ml_e = t.ml.entries[ml_state & ((1 << ML_MAX_LOG) - 1)];
        if !br.reload() {
            return Err(Error::Malformed);
        }
        let of_extra = br.read_bits_unchecked(of_e.nb_add_bits);
        if of_e.nb_add_bits + ml_e.nb_add_bits + ll_e.nb_add_bits > 56 && !br.reload() {
            return Err(Error::Malformed);
        }
        let ml_extra = br.read_bits_unchecked(ml_e.nb_add_bits);
        let ll_extra = br.read_bits_unchecked(ll_e.nb_add_bits);
        // Decoding may stop inside this sequence, before the end-of-bitstream check, so
        // its bits must all exist.
        if br.bits_remaining() < 0 {
            return Err(Error::Malformed);
        }
        seqs_left -= 1;
        if seqs_left > 0 {
            if !br.reload() {
                return Err(Error::Malformed);
            }
            ll_state = ll_e.next_state as usize + br.read_bits_unchecked(ll_e.nb_bits) as usize;
            ml_state = ml_e.next_state as usize + br.read_bits_unchecked(ml_e.nb_bits) as usize;
            of_state = of_e.next_state as usize + br.read_bits_unchecked(of_e.nb_bits) as usize;
        }
        let lit_len = (ll_e.base_value + ll_extra) as usize;
        let seq = Sequence {
            lit_len,
            match_len: (ml_e.base_value + ml_extra) as usize,
            offset: resolve_offset(
                of_e.nb_add_bits,
                of_e.base_value + of_extra,
                lit_len,
                &mut reps,
            ),
        };
        if out_pos + seq.lit_len + seq.match_len > dst.len() {
            if lit_pos + seq.lit_len > limits.lits_len {
                return Err(Error::Malformed);
            }
            return Err(execute_sequence_to_end(
                dst, out_pos, lits, lit_pos, seq, limits,
            ));
        }
        (out_pos, lit_pos) = execute_sequence_exact(dst, out_pos, lits, lit_pos, seq, limits)?;
    }
    // Trailing literals after the last sequence: stop inside them before the block's end
    // checks.
    let rest = &lits[lit_pos..limits.lits_len];
    let end = out_pos + rest.len();
    if end > dst.len() {
        let fill = &mut dst[out_pos..];
        fill.copy_from_slice(&rest[..fill.len()]);
        return Err(Error::OutputTooSmall);
    }
    if !br.is_exact_end() {
        return Err(Error::Malformed);
    }
    dst[out_pos..end].copy_from_slice(rest);
    *rep = reps;
    Ok(end)
}

/// Decode and execute a block's sequences, writing literals and matches straight into
/// `dst[out_pos..]`. `lits` starts with the block's `limits.lits_len` literals; any bytes
/// after them are only over-read by wild copies (see [`SeqLimits::lits_fast_end`]).
/// Returns the output position after the block.
///
/// The fastloop decodes each sequence from a single 8-byte bitstream reload and executes
/// it with 16-byte wild copies while the sequence ends at least [`FASTLOOP_OUT_SLACK`]
/// bytes before the block limit. Decoding is bound by the latency of the FSE state chain
/// (state -> table entry -> bit position -> next state), so the common sequence whose only
/// extra bits are the offset's gets a dedicated path with a shorter chain. Everything else
/// (the last sequences, the bitstream's first bytes, sequences near the output end, and
/// invalid sequences) goes through the exactly-checked [`execute_sequence_exact`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_sequences<const HAS_LIT_SLACK: bool, const CHECK_WINDOW: bool>(
    bitstream: &[u8],
    num_seq: usize,
    lits: &[u8],
    dst: &mut [u8],
    mut out_pos: usize,
    limits: SeqLimits<'_>,
    rep: &mut [usize; 3],
    t: &SeqTables,
) -> Result<usize, Error> {
    assert!(limits.lits_len <= lits.len());
    assert!(!HAS_LIT_SLACK || lits.len() >= limits.lits_len + LITERALS_SLACK);
    let mut br = BackBitReader::new(bitstream)?;
    if br.bits_remaining() < isize::from(t.ll.log) + isize::from(t.of.log) + isize::from(t.ml.log) {
        return Err(Error::Malformed);
    }
    let mut ll_state = br.read_bits_unchecked(t.ll.log) as usize;
    let mut of_state = br.read_bits_unchecked(t.of.log) as usize;
    let mut ml_state = br.read_bits_unchecked(t.ml.log) as usize;

    let mut reps = *rep;
    let mut lit_pos = 0usize;
    let mut seqs_left = num_seq;
    let fast_limit = limits.block_limit.saturating_sub(FASTLOOP_OUT_SLACK);

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
    if limits.history.is_empty()
        && seqs_left > 1
        && br.ptr >= 8
        && out_pos <= fast_limit
        && simd::has_avx2_bmi2()
    {
        let mut st = simd::SeqFastState {
            seq_idx: 0,
            br_ptr: br.ptr,
            br_container: br.container,
            br_bits: br.bits_consumed,
            lit_pos,
            out_pos,
            rep0: reps[0],
            rep1: reps[1],
            rep2: reps[2],
            ll_state,
            of_state,
            ml_state,
        };
        // SAFETY: `simd::has_avx2_bmi2()` verified AVX2, BMI1, and BMI2 support, `br.ptr`
        // was initialized by `BackBitReader::new`, `fast_limit <= dst.len().saturating_sub(64)`,
        // and when `HAS_LIT_SLACK` is true `lits.len() >= limits.lits_len + 64`.
        unsafe {
            simd::execute_sequences_avx2::<HAS_LIT_SLACK, CHECK_WINDOW>(
                bitstream,
                num_seq - 1,
                lits,
                limits.lits_len,
                dst,
                limits.block_limit,
                fast_limit,
                limits.max_offset,
                &t.ll.entries,
                &t.of.entries,
                &t.ml.entries,
                &mut st,
            )?;
        }
        seqs_left = num_seq - st.seq_idx;
        br.ptr = st.br_ptr;
        br.container = st.br_container;
        br.bits_consumed = st.br_bits;
        lit_pos = st.lit_pos;
        out_pos = st.out_pos;
        reps = [st.rep0, st.rep1, st.rep2];
        ll_state = st.ll_state;
        of_state = st.of_state;
        ml_state = st.ml_state;
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_feature = "neon"
    ))]
    if limits.history.is_empty() && seqs_left > 1 && br.ptr >= 8 && out_pos <= fast_limit {
        let mut st = simd_neon::SeqFastState {
            seq_idx: 0,
            br_ptr: br.ptr,
            br_container: br.container,
            br_bits: br.bits_consumed,
            lit_pos,
            out_pos,
            rep0: reps[0],
            rep1: reps[1],
            rep2: reps[2],
            ll_state,
            of_state,
            ml_state,
        };
        // SAFETY: `target_feature = "neon"` is enabled at compile time on `aarch64`, `br.ptr` was
        // initialized by `BackBitReader::new`, `fast_limit <= dst.len().saturating_sub(64)`, and
        // when `HAS_LIT_SLACK` is true `lits.len() >= limits.lits_len + 64`.
        unsafe {
            simd_neon::execute_sequences_neon::<HAS_LIT_SLACK, CHECK_WINDOW>(
                bitstream,
                num_seq - 1,
                lits,
                limits.lits_len,
                dst,
                limits.block_limit,
                fast_limit,
                limits.max_offset,
                &t.ll.entries,
                &t.of.entries,
                &t.ml.entries,
                &mut st,
            )?;
        }
        seqs_left = num_seq - st.seq_idx;
        br.ptr = st.br_ptr;
        br.container = st.br_container;
        br.bits_consumed = st.br_bits;
        lit_pos = st.lit_pos;
        out_pos = st.out_pos;
        reps = [st.rep0, st.rep1, st.rep2];
        ll_state = st.ll_state;
        of_state = st.of_state;
        ml_state = st.ml_state;
    }
    #[cfg(all(
        not(kani),
        feature = "simd",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    if limits.history.is_empty() && seqs_left > 1 && br.ptr >= 8 && out_pos <= fast_limit {
        let mut st = simd_wasm128::SeqFastState {
            seq_idx: 0,
            br_ptr: br.ptr,
            br_container: br.container,
            br_bits: br.bits_consumed,
            lit_pos,
            out_pos,
            rep0: reps[0],
            rep1: reps[1],
            rep2: reps[2],
            ll_state,
            of_state,
            ml_state,
        };
        // SAFETY: `simd128` is enabled at compile time on `wasm32`, `br.ptr` was initialized by `BackBitReader::new`,
        // `fast_limit <= dst.len().saturating_sub(64)`, and when `HAS_LIT_SLACK` is true
        // `lits.len() >= limits.lits_len + 64`.
        unsafe {
            simd_wasm128::execute_sequences_wasm128::<HAS_LIT_SLACK, CHECK_WINDOW>(
                bitstream,
                num_seq - 1,
                lits,
                limits.lits_len,
                dst,
                limits.block_limit,
                fast_limit,
                limits.max_offset,
                &t.ll.entries,
                &t.of.entries,
                &t.ml.entries,
                &mut st,
            )?;
        }
        seqs_left = num_seq - st.seq_idx;
        br.ptr = st.br_ptr;
        br.container = st.br_container;
        br.bits_consumed = st.br_bits;
        lit_pos = st.lit_pos;
        out_pos = st.out_pos;
        reps = [st.rep0, st.rep1, st.rep2];
        ll_state = st.ll_state;
        of_state = st.of_state;
        ml_state = st.ml_state;
    }

    // Every iteration but a block's last sequence reloads 8 bytes, so it needs `ptr >= 8`;
    // `bits_consumed <= 7` after the reload leaves 57 bits for at most 31 extra bits plus
    // 9 + 9 + 8 state bits.
    assert!(fast_limit == 0 || fast_limit + FASTLOOP_OUT_SLACK <= dst.len());
    if HAS_LIT_SLACK {
        assert!(limits.lits_len + LITERALS_SLACK <= lits.len());
    }
    while seqs_left > 1 && br.ptr >= 8 && out_pos <= fast_limit {
        let ll_e = t.ll.entries[ll_state & ((1 << LL_MAX_LOG) - 1)];
        let of_e = t.of.entries[of_state & ((1 << OF_MAX_LOG) - 1)];
        let ml_e = t.ml.entries[ml_state & ((1 << ML_MAX_LOG) - 1)];
        br.reload_fast();

        let ofa = u32::from(of_e.nb_add_bits);
        let mla = u32::from(ml_e.nb_add_bits);
        let lla = u32::from(ll_e.nb_add_bits);
        let extra_bits = ofa + mla + lla;
        let (offset_value, match_len, lit_len) = if (mla | lla) == 0 {
            // Common case: only the offset has extra bits, so the state bits follow it
            // directly (a shorter dependency chain).
            let c = br.container << br.bits_consumed;
            let of_extra = top_bits(c, ofa);
            let s = c << ofa;
            let lln = u32::from(ll_e.nb_bits);
            let mln = u32::from(ml_e.nb_bits);
            let ofn = u32::from(of_e.nb_bits);
            ll_state = usize::from(ll_e.next_state) + top_bits(s, lln);
            ml_state = usize::from(ml_e.next_state) + top_bits(s << lln, mln);
            of_state = usize::from(of_e.next_state) + top_bits(s << (lln + mln), ofn);
            br.bits_consumed += ofa + lln + mln + ofn;
            (
                of_e.base_value + of_extra as u32,
                ml_e.base_value as usize,
                ll_e.base_value as usize,
            )
        } else if extra_bits <= 31 {
            // Extract all six fields from one MSB-aligned word: extra bits in
            // offset/match/literal order, then the literal/match/offset state bits.
            let c = br.container << br.bits_consumed;
            let of_extra = top_bits(c, ofa);
            let ml_extra = top_bits(c << ofa, mla);
            let ll_extra = top_bits(c << (ofa + mla), lla);
            let s = c << extra_bits;
            let lln = u32::from(ll_e.nb_bits);
            let mln = u32::from(ml_e.nb_bits);
            let ofn = u32::from(of_e.nb_bits);
            ll_state = usize::from(ll_e.next_state) + top_bits(s, lln);
            ml_state = usize::from(ml_e.next_state) + top_bits(s << lln, mln);
            of_state = usize::from(of_e.next_state) + top_bits(s << (lln + mln), ofn);
            br.bits_consumed += extra_bits + lln + mln + ofn;
            (
                of_e.base_value + of_extra as u32,
                ml_e.base_value as usize + ml_extra,
                ll_e.base_value as usize + ll_extra,
            )
        } else {
            let (next_br, ov, ml, ll, [lls, mls, ofs]) =
                decode_long_sequence_bits(br, ll_e, of_e, ml_e)?;
            br = next_br;
            (ll_state, ml_state, of_state) = (lls, mls, ofs);
            (ov, ml, ll)
        };
        seqs_left -= 1;
        let offset = resolve_offset(of_e.nb_add_bits, offset_value, lit_len, &mut reps);

        let lit_end = lit_pos + lit_len;
        let match_start = out_pos + lit_len;
        let seq_end = match_start + match_len;
        let max_lookback = if CHECK_WINDOW {
            match_start.min(limits.max_offset)
        } else {
            match_start
        };
        if lit_end > limits.lits_len
            || seq_end > fast_limit
            || offset.wrapping_sub(1) >= max_lookback
        {
            let seq = Sequence {
                lit_len,
                match_len,
                offset,
            };
            (out_pos, lit_pos) = execute_sequence_exact(dst, out_pos, lits, lit_pos, seq, limits)?;
            continue;
        }

        // Literals: unconditional 16-byte wild copy when `HAS_LIT_SLACK`, else guarded 16B/exact copy.
        if HAS_LIT_SLACK {
            dst[out_pos..out_pos + 16].copy_from_slice(&lits[lit_pos..lit_pos + 16]);
            if lit_len > 16 {
                let mut s = lit_pos + 16;
                let mut d = out_pos + 16;
                while d < match_start {
                    dst[d..d + 32].copy_from_slice(&lits[s..s + 32]);
                    s += 32;
                    d += 32;
                }
            }
        } else if lit_len <= 16 && lit_pos + 16 <= lits.len() {
            dst[out_pos..out_pos + 16].copy_from_slice(&lits[lit_pos..lit_pos + 16]);
        } else if lit_len > 0 {
            dst[out_pos..match_start].copy_from_slice(&lits[lit_pos..lit_end]);
        }
        lit_pos = lit_end;

        // Match: 32-byte/16-byte wild copies for non-overlapping offsets, specialized RLE/small
        // patterns for power-of-two offsets, and general short-offset overlap copy otherwise.
        if offset >= 32 {
            let mut m = match_start - offset;
            dst.copy_within(m..m + 32, match_start);
            if match_len > 32 {
                let mut d = match_start + 32;
                m += 32;
                while d < seq_end {
                    dst.copy_within(m..m + 32, d);
                    m += 32;
                    d += 32;
                }
            }
        } else if offset >= 16 {
            let mut m = match_start - offset;
            dst.copy_within(m..m + 16, match_start);
            if match_len > 16 {
                let mut d = match_start + 16;
                m += 16;
                while d < seq_end {
                    dst.copy_within(m..m + 16, d);
                    m += 16;
                    d += 16;
                }
            }
        } else if offset == 1 {
            let fill = if lit_len > 0 {
                lits[lit_end - 1]
            } else {
                dst[match_start - 1]
            };
            let p32 = [fill; 32];
            dst[match_start..match_start + 32].copy_from_slice(&p32);
            if match_len > 32 {
                let mut d = match_start + 32;
                while d < seq_end {
                    dst[d..d + 32].copy_from_slice(&p32);
                    d += 32;
                }
            }
        } else if offset == 2 || offset == 4 || offset == 8 {
            let m = match_start - offset;
            let mut p16 = [0u8; 16];
            if offset == 2 {
                let (a, b) = (dst[m], dst[m + 1]);
                p16 = [a, b, a, b, a, b, a, b, a, b, a, b, a, b, a, b];
            } else if offset == 4 {
                let src4 = [dst[m], dst[m + 1], dst[m + 2], dst[m + 3]];
                p16[0..4].copy_from_slice(&src4);
                p16[4..8].copy_from_slice(&src4);
                p16[8..12].copy_from_slice(&src4);
                p16[12..16].copy_from_slice(&src4);
            } else {
                let src8: [u8; 8] = dst[m..m + 8].try_into().unwrap();
                p16[0..8].copy_from_slice(&src8);
                p16[8..16].copy_from_slice(&src8);
            }
            dst[match_start..match_start + 16].copy_from_slice(&p16);
            if match_len > 16 {
                let mut d = match_start + 16;
                while d < seq_end {
                    dst[d..d + 16].copy_from_slice(&p16);
                    d += 16;
                }
            }
        } else {
            copy_match_short_offset(dst, match_start, offset, match_len);
        }
        out_pos = seq_end;
    }

    // Remaining sequences (at least the last one) with fully checked bitstream reads.
    while seqs_left > 0 {
        let ll_e = t.ll.entries[ll_state & ((1 << LL_MAX_LOG) - 1)];
        let of_e = t.of.entries[of_state & ((1 << OF_MAX_LOG) - 1)];
        let ml_e = t.ml.entries[ml_state & ((1 << ML_MAX_LOG) - 1)];
        if !br.reload() {
            return Err(Error::Malformed);
        }
        let of_extra = br.read_bits_unchecked(of_e.nb_add_bits);
        if of_e.nb_add_bits + ml_e.nb_add_bits + ll_e.nb_add_bits > 56 && !br.reload() {
            return Err(Error::Malformed);
        }
        let ml_extra = br.read_bits_unchecked(ml_e.nb_add_bits);
        let ll_extra = br.read_bits_unchecked(ll_e.nb_add_bits);
        seqs_left -= 1;
        if seqs_left > 0 {
            if !br.reload() {
                return Err(Error::Malformed);
            }
            ll_state = ll_e.next_state as usize + br.read_bits_unchecked(ll_e.nb_bits) as usize;
            ml_state = ml_e.next_state as usize + br.read_bits_unchecked(ml_e.nb_bits) as usize;
            of_state = of_e.next_state as usize + br.read_bits_unchecked(of_e.nb_bits) as usize;
        }
        let lit_len = (ll_e.base_value + ll_extra) as usize;
        let seq = Sequence {
            lit_len,
            match_len: (ml_e.base_value + ml_extra) as usize,
            offset: resolve_offset(
                of_e.nb_add_bits,
                of_e.base_value + of_extra,
                lit_len,
                &mut reps,
            ),
        };
        (out_pos, lit_pos) = execute_sequence_exact(dst, out_pos, lits, lit_pos, seq, limits)?;
    }
    if !br.is_exact_end() {
        return Err(Error::Malformed);
    }

    // Trailing literals after the last sequence.
    let rest = &lits[lit_pos..limits.lits_len];
    let end = out_pos + rest.len();
    if end > limits.block_limit {
        return Err(if end > dst.len() {
            Error::OutputTooSmall
        } else {
            Error::Malformed
        });
    }
    dst[out_pos..end].copy_from_slice(rest);
    *rep = reps;
    Ok(end)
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
