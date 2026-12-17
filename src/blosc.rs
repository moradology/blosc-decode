//! Pure-Rust Blosc 1.x container decoder.
//!
//! Parses the 16-byte Blosc header and block offset table, decodes each block/stream with
//! `blosclz` (in-crate), `lz4` (vendored safe decoder), `zlib` (in-crate decoder, feature
//! `zlib`) or `zstd` (in-crate decoder, feature `zstd`), and applies the header's `shuffle` or
//! `bitshuffle` inverse filter.

mod stream;
pub use stream::{CodecProvider, StreamingBloscDecoder};

use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;

use crate::error::{Error, HeaderError, Unsupported};
use crate::shuffle::{
    unbitshuffle_in_place_src, unbitshuffle_scratch_len, unbitshuffle_slice,
    unbitshuffle_tiled_planes, unshuffle_planes_2, unshuffle_planes_4, unshuffle_planes_8,
    unshuffle_planes_16, unshuffle_slice,
};

/// Blosc 1.x container format version accepted by c-blosc (`BLOSC_VERSION_FORMAT`).
const BLOSC_VERSION_FORMAT: u8 = 2;
/// Sub-codec format version c-blosc writes and requires for every supported sub-codec
/// (`BLOSC_{BLOSCLZ,LZ4,LZ4HC,ZLIB,ZSTD}_VERSION_FORMAT`).
const BLOSC_CODEC_VERSION_FORMAT: u8 = 1;

/// Upper bound on the zlib inflate state (32 KiB window plus tables).
const ZLIB_WORKSPACE_BYTES: usize = 64 * 1024;
/// Upper bound on the in-crate zstd decoder state (~14.5 KiB FSE/Huffman tables + up to
/// 128 KiB retained literals buffer; output is written directly into `dst` with no ring buffer).
const ZSTD_WORKSPACE_BYTES: usize = 256 * 1024;
/// Smallest window a zstd frame can declare (`1 << ZSTD_WINDOWLOG_ABSOLUTEMIN`).
#[cfg(feature = "zstd")]
const ZSTD_MIN_WINDOW: usize = 1 << 10;

/// Largest zstd window accepted for a stream that decodes to `stream_len` bytes.
///
/// zstd clamps the window of a frame with a known source size to the next power of two of that
/// size (and c-blosc frames are single-segment, so window == content size).
#[cfg(feature = "zstd")]
fn zstd_window_cap(stream_len: usize) -> usize {
    stream_len
        .max(ZSTD_MIN_WINDOW)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
}

/// Upper bound on the transient sub-codec workspace needed to decode one stream of at most
/// `stream_len` bytes.
const fn codec_workspace_bytes(compressor: Compressor, _stream_len: usize) -> usize {
    match compressor {
        Compressor::Zlib => ZLIB_WORKSPACE_BYTES,
        Compressor::Zstd => ZSTD_WORKSPACE_BYTES,
        Compressor::BloscLz | Compressor::Lz4 => 0,
    }
}

/// Memory limits applied while decoding a Blosc buffer.
///
/// * `max_decoded_bytes` caps the header-declared decoded size (`nbytes`).
/// * `max_working_bytes` caps the estimated *total* working memory of a whole-buffer decode:
///   the decoded output, one block of filter scratch, and the largest sub-codec workspace
///   (e.g. the zstd window). Both are checked before anything is allocated.
///
/// ```
/// use blosc_decode::DecodeLimits;
/// let limits = DecodeLimits::new(1 << 20).with_max_working_bytes(3 << 20);
/// assert_eq!(limits.max_decoded_bytes(), 1 << 20);
/// assert_eq!(limits.max_working_bytes(), 3 << 20);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DecodeLimits {
    max_decoded_bytes: usize,
    max_working_bytes: usize,
}

impl DecodeLimits {
    /// Default cap on the decoded size of a single Blosc buffer: 128 MiB.
    ///
    /// Header-declared sizes above the limit are rejected *before* any allocation happens.
    pub const DEFAULT_MAX_DECODED_BYTES: usize = 128 * 1024 * 1024;

    /// Historical cap on the total working memory of a decode: 256 MiB.
    ///
    /// No longer used by [`DecodeLimits::default`], which derives its working cap from
    /// [`Self::DEFAULT_MAX_DECODED_BYTES`] via [`Self::new`] (256 MiB rejected valid 128 MiB
    /// shuffled zstd chunks). Kept for source compatibility.
    pub const DEFAULT_MAX_WORKING_BYTES: usize = 256 * 1024 * 1024;

    /// Limits with the given decoded-size cap and a working-memory cap derived from it.
    ///
    /// The derived working cap is the largest working set any frame whose decoded size fits
    /// `max_decoded_bytes` can need (output + one full block of scratch + a zstd window for
    /// a single-stream block + fixed codec state), so it never rejects a frame that the decoded
    /// cap admits. Use [`Self::with_max_working_bytes`] for a tighter budget.
    #[inline]
    #[must_use]
    pub const fn new(max_decoded_bytes: usize) -> Self {
        let a = max_decoded_bytes
            .saturating_mul(2)
            .saturating_add(codec_workspace_bytes(Compressor::Zstd, max_decoded_bytes));
        let b = max_decoded_bytes.saturating_add(ZLIB_WORKSPACE_BYTES);
        let max_working_bytes = if a > b { a } else { b };
        Self {
            max_decoded_bytes,
            max_working_bytes,
        }
    }

    /// Replace the working-memory cap.
    #[inline]
    #[must_use]
    pub const fn with_max_working_bytes(mut self, max_working_bytes: usize) -> Self {
        self.max_working_bytes = max_working_bytes;
        self
    }

    /// Cap on the header-declared decoded size.
    #[inline]
    pub const fn max_decoded_bytes(&self) -> usize {
        self.max_decoded_bytes
    }

    /// Cap on the estimated total working memory.
    #[inline]
    pub const fn max_working_bytes(&self) -> usize {
        self.max_working_bytes
    }
}

impl Default for DecodeLimits {
    /// Equivalent to [`DecodeLimits::new`]`(`[`Self::DEFAULT_MAX_DECODED_BYTES`]`)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_MAX_DECODED_BYTES)
    }
}

// Header flag bits (Blosc 1.x)
const BLOSC_DOSHUFFLE: u8 = 0x01;
const BLOSC_MEMCPYED: u8 = 0x02;
const BLOSC_DOBITSHUFFLE: u8 = 0x04;
const BLOSC_DODELTA: u8 = 0x08;
// Bit 4 (0x10) is set by c-blosc when blocks are NOT split. With c-blosc's default split mode
// that is zstd, and any chunk whose typesize is above 16 or whose block holds fewer than 128
// elements. When the bit is clear (blosclz, lz4, lz4hc, zlib), each full block is split into
// `typesize` streams, whichever shuffle mode was used: none, byte-shuffle or bitshuffle.
const BLOSC_NON_SPLIT: u8 = 0x10;
// c-blosc `blosc_d` also refuses to split above this typesize or below this element count, so
// that chunks written before the no-split bit existed (bit clear, block not split) still read.
const BLOSC_MAX_SPLITS: usize = 16;
const BLOSC_MIN_BUFFERSIZE: usize = 128;

// Compressor codes stored in bits 5..7 of `flags`
const COMP_BLOSCLZ: u8 = 0;
const COMP_LZ4: u8 = 1; // covers both lz4 and lz4hc
const COMP_SNAPPY: u8 = 2;
const COMP_ZLIB: u8 = 3;
const COMP_ZSTD: u8 = 4;

/// Sub-codec that compressed the streams of a Blosc buffer.
///
/// Every variant is decodable, provided its Cargo feature is enabled (`zlib` and `zstd` are
/// optional); a buffer that needs a disabled one fails with
/// [`Unsupported::CodecDisabled`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Compressor {
    /// `blosclz` (always available).
    BloscLz,
    /// `lz4` or `lz4hc` (same block format; always available).
    Lz4,
    /// `zlib` (feature `zlib`).
    Zlib,
    /// `zstd` (feature `zstd`).
    Zstd,
}

impl Compressor {
    /// Map the header's compressor code, rejecting codes (or feature-gated codecs) this build
    /// cannot decode.
    fn from_code(code: u8, external: bool) -> Result<Self, Unsupported> {
        let compressor = match code {
            COMP_BLOSCLZ => Self::BloscLz,
            COMP_LZ4 => Self::Lz4,
            COMP_ZLIB => Self::Zlib,
            COMP_ZSTD => Self::Zstd,
            COMP_SNAPPY => return Err(Unsupported::Snappy),
            other => return Err(Unsupported::UnknownCompressor(other)),
        };
        if external || compressor.is_enabled() {
            Ok(compressor)
        } else {
            Err(Unsupported::CodecDisabled(compressor))
        }
    }

    /// Whether this build includes the decoder for this sub-codec.
    fn is_enabled(self) -> bool {
        match self {
            Self::BloscLz | Self::Lz4 => true,
            Self::Zlib => cfg!(feature = "zlib"),
            Self::Zstd => cfg!(feature = "zstd"),
        }
    }

    /// The codec name as c-blosc and numcodecs spell it (`"blosclz"`, `"lz4"`, ...).
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::BloscLz => "blosclz",
            Self::Lz4 => "lz4",
            Self::Zlib => "zlib",
            Self::Zstd => "zstd",
        }
    }
}

impl fmt::Display for Compressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The shuffle filter a compressed buffer applies (c-blosc never applies both).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Filter {
    /// No filter.
    None,
    /// Byte shuffle (only for `typesize > 1`; with `typesize == 1` it is a no-op and reported
    /// as [`Filter::None`]).
    Shuffle,
    /// Bit shuffle.
    BitShuffle,
}

impl Filter {
    /// c-blosc applies byte-shuffle when its flag is set and typesize > 1, otherwise
    /// bitshuffle when that flag is set.
    fn from_flags(flags: u8, typesize: usize) -> Self {
        if (flags & BLOSC_DOSHUFFLE) != 0 && typesize > 1 {
            Self::Shuffle
        } else if (flags & BLOSC_DOBITSHUFFLE) != 0 {
            Self::BitShuffle
        } else {
            Self::None
        }
    }
}

impl fmt::Display for Filter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::None => "none",
            Self::Shuffle => "shuffle",
            Self::BitShuffle => "bitshuffle",
        })
    }
}

/// How the payload of a Blosc buffer is stored.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Encoding {
    /// Zero decoded bytes; there is nothing to read.
    Empty,
    /// The decoded bytes follow the header verbatim ("memcpy'd").
    Stored,
    /// Blocks of compressed streams behind a block-offset table.
    Compressed {
        /// Sub-codec of every stream.
        compressor: Compressor,
        /// Shuffle filter applied to every block after decompression.
        filter: Filter,
    },
}

/// A parsed, validated 16-byte Blosc 1.x header.
///
/// [`Header::parse`] accepts only headers this build can decode, so every `Header` satisfies
/// `typesize() >= 1`, `cbytes() >= Header::LEN`, `blocksize() >= 1` unless the buffer is empty,
/// and (for compressed buffers) a block-offset table that fits in `cbytes()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Header {
    typesize: u8,
    nbytes: usize,
    blocksize: usize,
    cbytes: usize,
    encoding: Encoding,
    /// The no-split bit (0x10) is clear: full blocks may be split into `typesize` streams.
    split: bool,
}

impl Header {
    /// Size of a Blosc 1.x header in bytes.
    pub const LEN: usize = 16;

    /// Parse and validate the header at the start of `src`. Only the first [`Self::LEN`]
    /// bytes are read, so this can inspect the start of a chunk without the rest of it.
    ///
    /// Applies c-blosc's version policy: a non-empty buffer must carry container format
    /// version 2, and a compressed one sub-codec format version 1.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidHeader`] for a truncated or self-inconsistent header and
    /// [`Error::Unsupported`] for anything this build cannot decode (other versions, `snappy`,
    /// the delta flag, a sub-codec whose feature is disabled).
    ///
    /// ```
    /// use blosc_decode::{Encoding, Header};
    /// let mut buf = vec![2u8, 1, 0x02, 4]; // version, versionlz, MEMCPYED flag, typesize
    /// for v in [8u32, 8, 24] {
    ///     buf.extend_from_slice(&v.to_le_bytes()); // nbytes, blocksize, cbytes
    /// }
    /// let header = Header::parse(&buf)?; // the payload need not be present
    /// assert_eq!(header.encoding(), Encoding::Stored);
    /// assert_eq!((header.typesize(), header.nbytes(), header.cbytes()), (4, 8, 24));
    /// # Ok::<(), blosc_decode::Error>(())
    /// ```
    pub fn parse(src: &[u8]) -> Result<Self, Error> {
        Self::parse_impl(src, false)
    }

    /// Like [`Self::parse`], allowing known compressors even when their Cargo
    /// feature is disabled. Use [`Self::decode_block_slice_into_with_codec`]
    /// to supply the missing decoder. Other format checks are unchanged.
    pub fn parse_for_external_codec(src: &[u8]) -> Result<Self, Error> {
        Self::parse_impl(src, true)
    }

    fn parse_impl(src: &[u8], external: bool) -> Result<Self, Error> {
        let Some(hdr) = src.first_chunk::<{ Self::LEN }>() else {
            return Err(HeaderError::Truncated { len: src.len() }.into());
        };
        let [version, versionlz, flags, typesize] = [hdr[0], hdr[1], hdr[2], hdr[3]];
        let word = |at: usize| u32::from_le_bytes([hdr[at], hdr[at + 1], hdr[at + 2], hdr[at + 3]]);
        let nbytes = word(4) as usize;
        let blocksize = word(8) as usize;
        let cbytes = word(12) as usize;

        if typesize == 0 {
            return Err(HeaderError::ZeroTypesize.into());
        }
        if cbytes < Self::LEN {
            return Err(HeaderError::CbytesTooSmall { cbytes }.into());
        }
        let encoding = if nbytes == 0 {
            // c-blosc returns before looking at versions or flags for an empty buffer.
            Encoding::Empty
        } else {
            if version != BLOSC_VERSION_FORMAT {
                return Err(Unsupported::FormatVersion(version).into());
            }
            if (flags & BLOSC_DODELTA) != 0 {
                // Blosc 1.x reserves this bit and c-blosc rejects it.
                return Err(Unsupported::DeltaFilter.into());
            }
            if (flags & BLOSC_MEMCPYED) != 0 {
                if Self::LEN.checked_add(nbytes) != Some(cbytes) {
                    return Err(HeaderError::StoredSizeMismatch { nbytes, cbytes }.into());
                }
                Encoding::Stored
            } else {
                let compressor = Compressor::from_code(flags >> 5, external)?;
                if versionlz != BLOSC_CODEC_VERSION_FORMAT {
                    return Err(Unsupported::CodecVersion(versionlz).into());
                }
                Encoding::Compressed {
                    compressor,
                    filter: Filter::from_flags(flags, usize::from(typesize)),
                }
            }
        };
        if nbytes > 0 && blocksize == 0 {
            return Err(HeaderError::ZeroBlocksize.into());
        }
        let header = Self {
            typesize,
            nbytes,
            blocksize,
            cbytes,
            encoding,
            split: matches!(encoding, Encoding::Compressed { .. })
                && (flags & BLOSC_NON_SPLIT) == 0,
        };
        if matches!(encoding, Encoding::Compressed { .. })
            && header.table_end().is_none_or(|end| end > cbytes)
        {
            return Err(HeaderError::BlockTable.into());
        }
        Ok(header)
    }

    /// Element size in bytes (always `>= 1`).
    #[inline]
    pub const fn typesize(&self) -> usize {
        self.typesize as usize
    }

    /// Total decoded size in bytes.
    #[inline]
    pub const fn nbytes(&self) -> usize {
        self.nbytes
    }

    /// Nominal decoded size of each block (the last block may be shorter, and a crafted header
    /// may declare more than [`Self::nbytes`]; size buffers with [`Chunk::max_block_len`]).
    #[inline]
    pub const fn blocksize(&self) -> usize {
        self.blocksize
    }

    /// Total compressed size of the chunk in bytes, including the header. Always the value
    /// stored in the header, even for a chunk opened from a shorter prefix.
    #[inline]
    pub const fn cbytes(&self) -> usize {
        self.cbytes
    }

    /// How the payload is stored.
    #[inline]
    pub const fn encoding(&self) -> Encoding {
        self.encoding
    }

    /// Number of blocks: 0 for an empty buffer, else `ceil(nbytes / blocksize)`.
    #[inline]
    pub const fn nblocks(&self) -> usize {
        if self.nbytes == 0 {
            0
        } else {
            self.nbytes.div_ceil(self.blocksize)
        }
    }

    /// Byte range of the decoded output that block `j` produces, or `None` if
    /// `j >= nblocks()`. The last block may be shorter than [`Self::blocksize`].
    #[inline]
    pub const fn block_range(&self, j: usize) -> Option<Range<usize>> {
        if j >= self.nblocks() {
            return None;
        }
        let start = j * self.blocksize;
        let rem = self.nbytes - start;
        let len = if rem < self.blocksize {
            rem
        } else {
            self.blocksize
        };
        Some(start..start + len)
    }

    /// Maximum decoded length of any block (`min(blocksize, nbytes)`, 0 when empty).
    ///
    /// Use this, not [`Self::blocksize`], to size per-block output buffers: a crafted header may
    /// declare `blocksize >> nbytes`.
    #[inline]
    pub const fn max_block_len(&self) -> usize {
        if self.blocksize < self.nbytes {
            self.blocksize
        } else {
            self.nbytes
        }
    }

    /// Byte range within the chunk holding the block-offset table (`16..16 + 4 * nblocks`) for
    /// [`Encoding::Compressed`] chunks, or `None` for [`Encoding::Empty`] and
    /// [`Encoding::Stored`] chunks.
    #[inline]
    pub const fn block_table_range(&self) -> Option<Range<usize>> {
        match self.encoding {
            Encoding::Compressed { .. } => {
                // `Header::parse` validated that `16 + 4 * nblocks <= cbytes`.
                Some(Self::LEN..Self::LEN + 4 * self.nblocks())
            }
            Encoding::Empty | Encoding::Stored => None,
        }
    }

    /// Upper-bound estimate of the working memory needed to decode a single block via
    /// [`Self::decode_block_slice_into`] (filter scratch + sub-codec workspace, excluding the
    /// caller's output buffer).
    ///
    /// Bounded-memory streaming callers can compare `max_block_len() +
    /// block_working_bytes_estimate()` against their staging budget before fetching blocks.
    #[inline]
    pub fn block_working_bytes_estimate(&self) -> usize {
        block_extra_working_bytes(self)
    }

    /// Byte offset within the chunk where block `j`'s payload starts.
    ///
    /// For [`Encoding::Compressed`] chunks, `table` must be the block-offset table bytes from
    /// [`Self::block_table_range`] (at least `4 * (j + 1)` bytes). For [`Encoding::Stored`]
    /// chunks, `table` is ignored and `Header::LEN + j * blocksize` is returned.
    ///
    /// # Errors
    ///
    /// [`Error::BlockOutOfRange`] if `j >= nblocks()`, [`Error::OutOfPrefix`] if `table` does
    /// not contain entry `j`, or [`Error::Corrupt`] if the offset lies outside the compressed
    /// payload.
    pub fn block_compressed_offset(&self, table: &[u8], j: usize) -> Result<usize, Error> {
        let Some(range) = self.block_range(j) else {
            return Err(Error::BlockOutOfRange {
                index: j,
                nblocks: self.nblocks(),
            });
        };
        match self.encoding {
            Encoding::Empty => Err(Error::BlockOutOfRange {
                index: j,
                nblocks: 0,
            }),
            Encoding::Stored => Ok(Self::LEN + range.start),
            Encoding::Compressed { .. } => {
                let off_pos = 4 * j;
                let Some(&off_bytes) = table.get(off_pos..).and_then(|s| s.first_chunk::<4>())
                else {
                    return Err(Error::OutOfPrefix {
                        block: j,
                        available: table.len(),
                    });
                };
                let bstart = i32::from_le_bytes(off_bytes);
                let table_end = Self::LEN + 4 * self.nblocks();
                if bstart < 0 || (bstart as usize) < table_end || (bstart as usize) > self.cbytes {
                    return Err(Error::Corrupt {
                        block: Some(j),
                        reason: "block offset outside the compressed payload",
                    });
                }
                Ok(bstart as usize)
            }
        }
    }

    /// Byte range within the chunk covering block `j`'s compressed (or stored) payload, suitable
    /// for issuing an exact range read for block `j` without fetching earlier blocks.
    ///
    /// For [`Encoding::Compressed`] chunks, `table` must cover the full block-offset table
    /// ([`Self::block_table_range`]); the end of block `j` is bounded by the smallest block
    /// offset strictly greater than block `j`'s offset, or [`Self::cbytes`] if block `j` is the
    /// last block in the payload. For [`Encoding::Stored`] chunks, `table` is ignored.
    ///
    /// # Performance
    ///
    /// For compressed chunks, each call scans all n offsets. Calling it for every block
    /// takes O(n²). To get the ranges of many or all blocks, use
    /// [`Self::block_compressed_ranges_into`], which takes O(n) for ordered offsets and O(n log n)
    /// otherwise. With the whole chunk in memory, decode directly via [`Chunk::blocks`].
    ///
    /// # Errors
    ///
    /// [`Error::BlockOutOfRange`] if `j >= nblocks()`, [`Error::OutOfPrefix`] if `table` is
    /// shorter than `4 * nblocks()`, or [`Error::Corrupt`] if any block offset lies outside the
    /// compressed payload.
    pub fn block_compressed_range(&self, table: &[u8], j: usize) -> Result<Range<usize>, Error> {
        let Some(range) = self.block_range(j) else {
            return Err(Error::BlockOutOfRange {
                index: j,
                nblocks: self.nblocks(),
            });
        };
        match self.encoding {
            Encoding::Empty => Err(Error::BlockOutOfRange {
                index: j,
                nblocks: 0,
            }),
            Encoding::Stored => Ok(Self::LEN + range.start..Self::LEN + range.end),
            Encoding::Compressed { .. } => {
                let nblocks = self.nblocks();
                let needed = 4 * nblocks;
                if table.len() < needed {
                    return Err(Error::OutOfPrefix {
                        block: j,
                        available: table.len(),
                    });
                }
                let start = self.block_compressed_offset(table, j)?;
                let table_end = Self::LEN + needed;
                let mut end = self.cbytes;
                for k in 0..nblocks {
                    if k == j {
                        continue;
                    }
                    let pos = 4 * k;
                    let raw = i32::from_le_bytes([
                        table[pos],
                        table[pos + 1],
                        table[pos + 2],
                        table[pos + 3],
                    ]);
                    if raw < 0 || (raw as usize) < table_end || (raw as usize) > self.cbytes {
                        return Err(Error::Corrupt {
                            block: Some(k),
                            reason: "block offset outside the compressed payload",
                        });
                    }
                    let off = raw as usize;
                    if off > start && off < end {
                        end = off;
                    }
                }
                Ok(start..end)
            }
        }
    }

    /// Fill one compressed byte range per logical block, in block index order.
    ///
    /// Supply exactly [`Self::nblocks`] entries in `out` and the bytes from
    /// [`Self::block_table_range`] in `table` (ignored for stored and empty chunks).
    /// For individual reads use [`Self::block_compressed_range`].
    ///
    /// Ordered offsets take O(n) time without allocation. Out-of-order offsets
    /// take O(n log n) time and one temporary `usize` per block. As with the
    /// single-block method, equal offsets share the same range.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for the wrong output length,
    /// [`Error::OutOfPrefix`] for an incomplete table, or [`Error::Corrupt`]
    /// for an offset outside the payload. Discard partial output on error.
    pub fn block_compressed_ranges_into(
        &self,
        table: &[u8],
        out: &mut [Range<usize>],
    ) -> Result<(), Error> {
        if out.len() != self.nblocks() {
            return Err(Error::InvalidArgument("expected one range per block"));
        }
        if !matches!(self.encoding, Encoding::Compressed { .. }) {
            for (j, range) in out.iter_mut().enumerate() {
                *range = self.block_compressed_range(table, j)?;
            }
            return Ok(());
        }

        for (j, range) in out.iter_mut().enumerate() {
            range.start = self.block_compressed_offset(table, j)?;
        }
        if out.is_sorted_by_key(|range| range.start) {
            let mut next = self.cbytes;
            let mut end = self.cbytes;
            for range in out.iter_mut().rev() {
                if range.start < next {
                    end = next;
                    next = range.start;
                }
                range.end = end;
            }
        } else {
            // Physical block order can differ from logical order for parallel writers.
            let mut starts = Vec::new();
            reserve_work(&mut starts, out.len())?;
            starts.extend(out.iter().map(|r| r.start));
            starts.sort_unstable();
            for range in out {
                let next = starts.partition_point(|&start| start <= range.start);
                range.end = starts.get(next).copied().unwrap_or(self.cbytes);
            }
        }
        Ok(())
    }

    /// Decode block `j` from a disjoint slice `block_bytes` starting at block `j`'s payload
    /// offset (see [`Self::block_compressed_offset`] / [`Self::block_compressed_range`]), writing
    /// the decoded block into `out[..decoded_len]` and returning
    /// `(decoded_len, consumed_compressed_bytes)`.
    ///
    /// Unlike [`Chunk::decode_block_into`], callers do not need to retain bytes `0..bstart[j]` in
    /// memory — enabling bounded-memory push streaming (discarding earlier blocks as they finish)
    /// and partial-chunk range reads.
    ///
    /// If `block_bytes` is a partial prefix of block `j` that does not yet contain all of its
    /// streams, this returns [`Error::OutOfPrefix`] so push-streaming callers can buffer more
    /// input and retry.
    ///
    /// The contents of `out` are unspecified after an error.
    ///
    /// # Errors
    ///
    /// [`Error::BlockOutOfRange`] if `j >= nblocks()`, [`Error::OutputTooSmall`] if `out` is
    /// shorter than the block's decoded length, [`Error::OutOfPrefix`] if `block_bytes` does not
    /// contain the full block, [`Error::Corrupt`] for a bad stream envelope, and [`Error::Codec`]
    /// for a stream that fails to decode.
    pub fn decode_block_slice_into(
        &self,
        j: usize,
        block_bytes: &[u8],
        out: &mut [u8],
        scratch: &mut Scratch,
    ) -> Result<(usize, usize), Error> {
        self.decode_block_slice_into_with_codec(j, block_bytes, out, scratch, None)
    }

    /// Like [`Self::decode_block_slice_into`] with an optional [`CodecProvider`].
    /// Only the supplied block and output slices need to be resident. No offset
    /// table is allocated. On [`Error::OutOfPrefix`], retrying can invoke the
    /// provider again for streams that were already complete.
    pub fn decode_block_slice_into_with_codec(
        &self,
        j: usize,
        block_bytes: &[u8],
        out: &mut [u8],
        scratch: &mut Scratch,
        provider: Option<&mut dyn CodecProvider>,
    ) -> Result<(usize, usize), Error> {
        let Some(range) = self.block_range(j) else {
            return Err(Error::BlockOutOfRange {
                index: j,
                nblocks: self.nblocks(),
            });
        };
        let bsize = range.len();
        let Some(out) = out.get_mut(..bsize) else {
            return Err(Error::OutputTooSmall {
                needed: bsize,
                got: out.len(),
            });
        };
        match self.encoding {
            Encoding::Empty => Err(Error::BlockOutOfRange {
                index: j,
                nblocks: 0,
            }),
            Encoding::Stored => {
                let stored = block_bytes.get(..bsize).ok_or(Error::OutOfPrefix {
                    block: j,
                    available: block_bytes.len(),
                })?;
                out.copy_from_slice(stored);
                Ok((bsize, bsize))
            }
            Encoding::Compressed { compressor, filter } => {
                let table_end = Self::LEN + 4 * self.nblocks();
                let max_cbytes = self.cbytes.saturating_sub(table_end);
                let is_split = is_split_block(self, bsize);
                let typesize = self.typesize();
                if is_split && !bsize.is_multiple_of(typesize) {
                    return Err(Error::Corrupt {
                        block: Some(j),
                        reason: "split block is not a multiple of typesize",
                    });
                }
                let nstreams = if is_split { typesize } else { 1 };
                let streams = BlockStreams {
                    src: block_bytes,
                    cbytes: max_cbytes,
                    block: j,
                    pos: 0,
                    remaining: nstreams,
                    nstreams,
                    stream_uncomp: bsize / nstreams,
                };
                let consumed = decode_compressed_block_streams(
                    self, streams, out, scratch, compressor, filter, provider,
                )?;
                Ok((bsize, consumed))
            }
        }
    }

    /// End of the block-offset table (`16 + 4 * nblocks`), or `None` on overflow.
    fn table_end(&self) -> Option<usize> {
        self.nblocks()
            .checked_mul(4)
            .and_then(|n| Self::LEN.checked_add(n))
    }
}

/// Reusable scratch buffers and sub-codec decoder states for [`Scratch::decompress`],
/// [`Scratch::decompress_with`], [`Scratch::decompress_into`], [`Scratch::decompress_into_with`],
/// [`Chunk::decode_into`], and [`Chunk::decode_block_into`].
///
/// Buffers and sub-codec workspaces (`zlib`, `zstd`) are allocated lazily on first use and reused
/// across blocks and chunks with zero steady-state heap allocations. Use [`Self::shrink_to`] to
/// cap retained block-staging capacity after an unusually large chunk without discarding cached
/// sub-codec tables, or [`Self::clear`] to release all retained memory.
///
/// ```
/// use blosc_decode::Scratch;
/// # let mut buf = vec![2u8, 1, 0x02, 1];
/// # for v in [3u32, 3, 19] { buf.extend_from_slice(&v.to_le_bytes()); }
/// # buf.extend_from_slice(b"abc");
/// let mut scratch = Scratch::new();
/// let mut out = [0u8; 8];
/// for chunk in [&buf, &buf] {
///     let n = scratch.decompress_into(chunk, &mut out)?;
///     assert_eq!(&out[..n], b"abc");
/// }
/// scratch.shrink_to(1 << 20);
/// # Ok::<(), blosc_decode::Error>(())
/// ```
#[derive(Default)]
pub struct Scratch {
    block_scratch: Vec<u8>,
    codecs: CodecScratch,
}

#[derive(Default)]
struct CodecScratch {
    #[cfg(feature = "zlib")]
    zlib: Option<alloc::boxed::Box<crate::zlib::ZlibScratch>>,
    #[cfg(feature = "zstd")]
    zstd: Option<alloc::boxed::Box<crate::zstd::ZstdScratch>>,
}

impl CodecScratch {
    fn estimated_bytes(&self) -> usize {
        #[allow(unused_mut)]
        let mut total = 0usize;
        #[cfg(feature = "zlib")]
        if self.zlib.is_some() {
            total = total.saturating_add(ZLIB_WORKSPACE_BYTES);
        }
        #[cfg(feature = "zstd")]
        if self.zstd.is_some() {
            total = total.saturating_add(ZSTD_WORKSPACE_BYTES);
        }
        total
    }

    #[cfg(feature = "zlib")]
    fn zlib_scratch(&mut self) -> &mut crate::zlib::ZlibScratch {
        self.zlib
            .get_or_insert_with(|| alloc::boxed::Box::new(crate::zlib::ZlibScratch::new()))
    }

    #[cfg(feature = "zstd")]
    fn zstd_scratch(&mut self) -> &mut crate::zstd::ZstdScratch {
        self.zstd
            .get_or_insert_with(|| alloc::boxed::Box::new(crate::zstd::ZstdScratch::new()))
    }
}

impl fmt::Debug for Scratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("Scratch");
        s.field("block_scratch_cap", &self.block_scratch.capacity());
        #[cfg(feature = "zlib")]
        s.field("zlib_cached", &self.codecs.zlib.is_some());
        #[cfg(feature = "zstd")]
        s.field("zstd_cached", &self.codecs.zstd.is_some());
        s.finish()
    }
}

impl Scratch {
    /// An empty scratch; nothing is allocated until a block or sub-codec stream needs it.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Estimated bytes currently retained by this scratch: the exact capacity of the block
    /// staging buffer plus an upper bound on any cached sub-codec decoder state (`zlib`, `zstd`).
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.block_scratch
            .capacity()
            .saturating_add(self.codecs.estimated_bytes())
    }

    /// Release all retained buffers and cached sub-codec states, resetting this scratch to an
    /// empty state (`allocated_bytes() == 0`).
    ///
    /// To trim only the block staging buffer while preserving cached `zlib`/`zstd` decoder
    /// tables, use [`Self::shrink_to`].
    #[inline]
    pub fn clear(&mut self) {
        self.block_scratch = Vec::new();
        self.codecs = CodecScratch::default();
    }

    /// Trim excess block-staging buffer capacity down to at most `max_bytes` while preserving
    /// cached sub-codec decoder states (`zlib`, `zstd`).
    ///
    /// If the block staging buffer's capacity is already `<= max_bytes`, this is a no-op so
    /// steady-state reuse incurs no reallocation or re-zeroing. Passing `0` releases the block
    /// staging buffer completely while keeping cached sub-codec tables warm.
    #[inline]
    pub fn shrink_to(&mut self, max_bytes: usize) {
        if self.block_scratch.capacity() > max_bytes {
            if max_bytes == 0 {
                self.block_scratch = Vec::new();
            } else {
                self.block_scratch.truncate(max_bytes);
                self.block_scratch.shrink_to(max_bytes);
            }
        }
    }

    /// Decompress a Blosc 1.x buffer into a new `Vec<u8>` using [`DecodeLimits::default`],
    /// reusing this scratch for filter staging and sub-codec workspaces.
    ///
    /// # Errors
    ///
    /// As for [`decompress`].
    pub fn decompress(&mut self, src: &[u8]) -> Result<Vec<u8>, Error> {
        self.decompress_with(src, DecodeLimits::default())
    }

    /// Decompress a Blosc 1.x buffer into a new `Vec<u8>` under explicit [`DecodeLimits`],
    /// reusing this scratch for filter staging and sub-codec workspaces.
    ///
    /// Both limits, the version policy and the whole block-offset/stream table are checked
    /// before allocating the output `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// As for [`decompress_with`].
    pub fn decompress_with(&mut self, src: &[u8], limits: DecodeLimits) -> Result<Vec<u8>, Error> {
        let chunk = Chunk::open(src, limits)?;
        if let Some(stored) = chunk.stored_bytes() {
            let mut out = reserve_output(stored.len())?;
            out.extend_from_slice(stored);
            return Ok(out);
        }
        let mut out = alloc_output(chunk.header.nbytes)?;
        chunk.decode_into(&mut out, self)?;
        Ok(out)
    }

    /// Decompress a Blosc 1.x buffer into `dst` reusing this scratch, and return the decoded
    /// length.
    ///
    /// `dst.len()` is the decoded-size limit (with the working-memory limit derived from it as
    /// by [`DecodeLimits::new`]). Reusing a `Scratch` across calls performs zero heap
    /// allocations in steady state across all sub-codecs (`blosclz`, `lz4`, `zlib`, `zstd`).
    /// For explicit [`DecodeLimits`], use [`Self::decompress_into_with`].
    ///
    /// The contents of `dst` are unspecified after an error.
    ///
    /// # Errors
    ///
    /// As for [`decompress_with`].
    pub fn decompress_into(&mut self, src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        let got = dst.len();
        match Chunk::open(src, DecodeLimits::new(got)) {
            // `dst.len()` is the decoded limit, so a declared size above it just means `dst`
            // is too small, matching `decompress_into_with`.
            Err(Error::DecodedLimitExceeded { declared, .. }) => Err(Error::OutputTooSmall {
                needed: declared,
                got,
            }),
            opened => opened?.decode_into(dst, self),
        }
    }

    /// Decompress a Blosc 1.x buffer into `dst` under explicit [`DecodeLimits`], reusing this
    /// scratch, and return the decoded length.
    ///
    /// Both `limits` and `dst.len()` are enforced before any payload is decompressed (returning
    /// [`Error::DecodedLimitExceeded`] / [`Error::WorkingLimitExceeded`] for limit violations
    /// and [`Error::OutputTooSmall`] if `dst` is shorter than the declared decoded size).
    ///
    /// The contents of `dst` are unspecified after an error.
    ///
    /// # Errors
    ///
    /// As for [`Chunk::open`] and [`Chunk::decode_into`].
    pub fn decompress_into_with(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        limits: DecodeLimits,
    ) -> Result<usize, Error> {
        Chunk::open(src, limits)?.decode_into(dst, self)
    }

    /// Grow the block scratch to at least `len` bytes, allocating exactly (no amortized
    /// doubling) so its capacity stays within the working-memory estimate.
    fn ensure_len(&mut self, len: usize) -> Result<(), Error> {
        grow_buffer(&mut self.block_scratch, len)
    }
}

fn reserve_work<T>(buf: &mut Vec<T>, len: usize) -> Result<(), Error> {
    buf.try_reserve_exact(len.saturating_sub(buf.len()))
        .map_err(|_| Error::WorkingLimitExceeded {
            required: len.saturating_mul(core::mem::size_of::<T>()),
            limit: isize::MAX as usize,
        })
}

fn grow_buffer(buf: &mut Vec<u8>, len: usize) -> Result<(), Error> {
    if buf.len() < len {
        reserve_work(buf, len)?;
        buf.resize(len, 0);
    }
    Ok(())
}

/// A `Copy` handle to one block of a [`Chunk`], from [`Chunk::blocks`].
#[derive(Debug, Clone, Copy)]
pub struct Block<'a> {
    chunk: Chunk<'a>,
    index: usize,
}

impl Block<'_> {
    /// The block's index within the chunk.
    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    /// Byte range of the decoded chunk output that this block produces.
    #[inline]
    pub fn range(&self) -> Range<usize> {
        self.chunk.block_range(self.index).unwrap_or(0..0)
    }

    /// Decoded byte count. The final block may be shorter than the others.
    #[inline]
    pub fn len(&self) -> usize {
        self.range().len()
    }

    /// Whether this block produces no decoded bytes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.range().is_empty()
    }

    /// Decode this block into `dst[..len]` and return `len = self.range().len()`.
    ///
    /// # Errors
    ///
    /// As [`Chunk::decode_block_into`].
    #[inline]
    pub fn decode_into(&self, dst: &mut [u8], scratch: &mut Scratch) -> Result<usize, Error> {
        self.chunk.decode_block_into(self.index, dst, scratch)
    }
}

/// Result of [`Chunk::open_prefix`].
#[derive(Debug, Clone, Copy)]
pub enum PrefixOpen<'a> {
    /// The prefix holds the header and block-offset table; blocks can be decoded from it as far
    /// as [`Chunk::block_available`] says.
    Ready(Chunk<'a>),
    /// The prefix is too short to open the chunk; retry with at least `min_len` bytes (never
    /// more than the chunk's `stored_len`).
    NeedMore {
        /// Smallest prefix length that can open the chunk.
        min_len: usize,
    },
}

/// A validated Blosc 1.x chunk that decodes whole or block by block.
///
/// Open it from the whole chunk with [`Chunk::open`], or from a prefix of it with
/// [`Chunk::open_prefix`] to decode just the blocks the prefix covers. Blocks are numbered
/// `0..nblocks()`; block `j` decodes to the bytes [`Chunk::block_range`]`(j)` of the output.
///
/// ```
/// use blosc_decode::{Chunk, DecodeLimits, Scratch};
/// let mut buf = vec![2u8, 1, 0x02, 1]; // stored ("memcpy'd") chunk, typesize 1
/// for v in [6u32, 4, 22] {
///     buf.extend_from_slice(&v.to_le_bytes()); // nbytes, blocksize, cbytes
/// }
/// buf.extend_from_slice(b"abcdef");
///
/// let chunk = Chunk::open(&buf, DecodeLimits::default())?;
/// assert_eq!(chunk.nblocks(), 2);
/// assert_eq!(chunk.block_range(1), Some(4..6));
/// let mut out = [0u8; 4];
/// let n = chunk.decode_block_into(1, &mut out, &mut Scratch::new())?;
/// assert_eq!(&out[..n], b"ef");
/// # Ok::<(), blosc_decode::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Chunk<'a> {
    /// The readable bytes of the chunk: `src[..cbytes]` for a full open, possibly fewer for a
    /// prefix open. Always holds the header, and the block-offset table if compressed.
    src: &'a [u8],
    header: Header,
    nblocks: usize,
    lazy_bounds: bool,
}

impl<'a> Chunk<'a> {
    /// Open the whole chunk at the start of `src`, validating the header, `limits`, and the
    /// complete block-offset table and stream envelopes (cheap: no payload is decompressed).
    /// Bytes after the header's `cbytes` are ignored.
    ///
    /// # Errors
    ///
    /// In order: any error of [`Header::parse`]; [`Error::DecodedLimitExceeded`] /
    /// [`Error::WorkingLimitExceeded`] if the chunk is over `limits`;
    /// [`HeaderError::CbytesOutOfBounds`] if `src` is shorter than `cbytes`; [`Error::Corrupt`]
    /// for a bad block-offset table or stream envelope.
    pub fn open(src: &'a [u8], limits: DecodeLimits) -> Result<Self, Error> {
        let header = Header::parse(src)?;
        Self::check_limits(&header, limits)?;
        let Some(src) = src.get(..header.cbytes) else {
            return Err(HeaderError::CbytesOutOfBounds {
                cbytes: header.cbytes,
                available: src.len(),
            }
            .into());
        };
        Self::new(src, header, limits, false)
    }

    /// Open a chunk whose on-disk length is `stored_len` from `prefix`, its first bytes.
    ///
    /// Returns [`PrefixOpen::NeedMore`] when `prefix` does not cover the header, or for a
    /// compressed chunk the block-offset table. Otherwise the chunk is
    /// [`PrefixOpen::Ready`]; check [`Chunk::block_available`] before decoding a block, since
    /// blocks past the prefix fail with [`Error::OutOfPrefix`]. Unlike [`Chunk::open`], stream
    /// envelopes are validated per block for ordered tables. Reordered tables are
    /// checked for overlapping envelopes at open. Bytes of `prefix` beyond
    /// `stored_len` are ignored.
    ///
    /// # Errors
    ///
    /// The errors of [`Chunk::open`] that the header alone reveals (with `stored_len` taking
    /// the place of `src.len()`), reported as soon as the header is available.
    /// Reordered tables can also return [`Error::Corrupt`] or [`Error::WorkingLimitExceeded`]
    /// while validating physical order with four temporary bytes per block.
    pub fn open_prefix(
        prefix: &'a [u8],
        stored_len: usize,
        limits: DecodeLimits,
    ) -> Result<PrefixOpen<'a>, Error> {
        let prefix = &prefix[..prefix.len().min(stored_len)];
        if prefix.len() < Header::LEN {
            if stored_len < Header::LEN {
                return Err(HeaderError::Truncated { len: stored_len }.into());
            }
            return Ok(PrefixOpen::NeedMore {
                min_len: Header::LEN,
            });
        }
        let header = Header::parse(prefix)?;
        // Report limit violations before asking for more data.
        Self::check_limits(&header, limits)?;
        if header.cbytes > stored_len {
            return Err(HeaderError::CbytesOutOfBounds {
                cbytes: header.cbytes,
                available: stored_len,
            }
            .into());
        }
        let src = &prefix[..prefix.len().min(header.cbytes)];
        if let Encoding::Compressed { .. } = header.encoding {
            // `Header::parse` checked that the table fits in `cbytes`.
            let table_end = header.table_end().unwrap_or(usize::MAX);
            if src.len() < table_end {
                return Ok(PrefixOpen::NeedMore { min_len: table_end });
            }
        }
        Ok(PrefixOpen::Ready(Self::new(src, header, limits, true)?))
    }

    /// A chunk over its readable bytes `src` (which must hold the header, and the block-offset
    /// table if compressed).
    fn new(
        src: &'a [u8],
        header: Header,
        limits: DecodeLimits,
        prefix: bool,
    ) -> Result<Self, Error> {
        let mut chunk = Self {
            src,
            header,
            nblocks: header.nblocks(),
            lazy_bounds: false,
        };
        if let Some(table) = header.block_table_range() {
            let offsets = src[table.clone()].as_chunks::<4>().0;
            let offset = |j: u32| u32::from_le_bytes(offsets[j as usize]);
            let indices = 0..chunk.nblocks as u32;
            if indices.clone().is_sorted_by_key(offset) {
                if prefix {
                    chunk.lazy_bounds = true;
                } else {
                    chunk.validate_physical_order(indices.rev(), false)?;
                }
            } else {
                // Parallel writers can permute blocks. Validate once in physical order
                // instead of scanning the table on every random-access decode.
                if table.len() > limits.max_working_bytes {
                    return Err(Error::WorkingLimitExceeded {
                        required: table.len(),
                        limit: limits.max_working_bytes,
                    });
                }
                let mut order = Vec::new();
                reserve_work(&mut order, chunk.nblocks)?;
                order.extend(indices);
                order.sort_unstable_by_key(|&j| offset(j));
                chunk.validate_physical_order(order.into_iter().rev(), prefix)?;
            }
        }
        Ok(chunk)
    }

    // Walk backwards once so every alias uses the next distinct physical start.
    // Once checked, immutable stream envelopes need no further table searches.
    fn validate_physical_order(
        &self,
        descending: impl Iterator<Item = u32>,
        prefix: bool,
    ) -> Result<(), Error> {
        let mut start = self.header.cbytes;
        let mut end = start;
        for j in descending {
            let mut streams = self.parse_block_streams(j as usize)?;
            if streams.pos < start {
                end = start;
                start = streams.pos;
            }
            streams.cbytes = end;
            match streams.validate() {
                Err(Error::OutOfPrefix { .. }) if prefix => {}
                result => result?,
            }
        }
        Ok(())
    }

    fn check_limits(header: &Header, limits: DecodeLimits) -> Result<(), Error> {
        if header.nbytes > limits.max_decoded_bytes {
            return Err(Error::DecodedLimitExceeded {
                declared: header.nbytes,
                limit: limits.max_decoded_bytes,
            });
        }
        let required = working_bytes_estimate(header);
        if required > limits.max_working_bytes {
            return Err(Error::WorkingLimitExceeded {
                required,
                limit: limits.max_working_bytes,
            });
        }
        Ok(())
    }

    /// The parsed header. [`Header::cbytes`] is the chunk's true compressed size even when
    /// the chunk was opened from a shorter prefix.
    #[inline]
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Number of blocks (0 only for an empty buffer).
    #[inline]
    pub fn nblocks(&self) -> usize {
        self.nblocks
    }

    /// Byte range of the decoded output that block `j` produces, or `None` if
    /// `j >= nblocks()`. The last block may be shorter than [`Header::blocksize`].
    #[inline]
    pub fn block_range(&self, j: usize) -> Option<Range<usize>> {
        self.header.block_range(j)
    }

    /// Maximum decoded length of any block (`min(blocksize, nbytes)`, 0 when empty).
    ///
    /// Use this, not [`Header::blocksize`], to size block buffers: a crafted header may
    /// declare `blocksize >> nbytes`.
    #[inline]
    pub fn max_block_len(&self) -> usize {
        self.header.max_block_len()
    }

    /// Whether every byte [`Self::decode_block_into`] needs for block `j` is readable.
    ///
    /// Always true for `j < nblocks()` after [`Chunk::open`]. After [`Chunk::open_prefix`] it
    /// is false for blocks that extend past the prefix, and for blocks whose envelope is
    /// corrupt. False for `j >= nblocks()`.
    pub fn block_available(&self, j: usize) -> bool {
        let Some(range) = self.block_range(j) else {
            return false;
        };
        match self.header.encoding {
            Encoding::Empty => false,
            Encoding::Stored => Header::LEN + range.end <= self.src.len(),
            Encoding::Compressed { .. } => self.check_block_envelope(j).is_ok(),
        }
    }

    /// The decoded bytes, borrowed from the input, for an [`Encoding::Empty`] or
    /// [`Encoding::Stored`] chunk whose payload is fully readable; `None` otherwise.
    ///
    /// A zero-copy fast path: every chunk can also be decoded with [`Self::decode_into`].
    #[inline]
    pub fn stored_bytes(&self) -> Option<&'a [u8]> {
        match self.header.encoding {
            Encoding::Empty => Some(&[]),
            Encoding::Stored => self.src.get(Header::LEN..Header::LEN + self.header.nbytes),
            Encoding::Compressed { .. } => None,
        }
    }

    /// Upper-bound estimate of the peak memory a whole-buffer decode of this chunk allocates:
    /// the decoded output ([`Header::nbytes`]), one block of filter scratch (when a shuffle
    /// filter is active) and the transient workspace of the sub-codec for
    /// the largest stream.
    ///
    /// Decoding block by block with [`Self::decode_block_into`] needs the same amount minus
    /// whatever output the caller does not allocate.
    #[inline]
    pub fn working_bytes_estimate(&self) -> usize {
        working_bytes_estimate(&self.header)
    }

    /// Decode block `j` into `out[..len]`, where `len` is the length of
    /// [`Self::block_range`]`(j)`, and return `len`.
    ///
    /// The contents of `out` are unspecified after an error.
    ///
    /// # Errors
    ///
    /// [`Error::BlockOutOfRange`] if `j >= nblocks()`, [`Error::OutputTooSmall`] if
    /// `out.len() < len`, [`Error::OutOfPrefix`] if the block is not in the prefix the chunk
    /// was opened from, [`Error::Corrupt`] for a bad stream envelope and [`Error::Codec`] for a
    /// stream that fails to decode.
    pub fn decode_block_into(
        &self,
        j: usize,
        out: &mut [u8],
        scratch: &mut Scratch,
    ) -> Result<usize, Error> {
        let Some(range) = self.block_range(j) else {
            return Err(Error::BlockOutOfRange {
                index: j,
                nblocks: self.nblocks,
            });
        };
        let bsize = range.len();
        let Some(out) = out.get_mut(..bsize) else {
            return Err(Error::OutputTooSmall {
                needed: bsize,
                got: out.len(),
            });
        };
        match self.header.encoding {
            // `nblocks == 0`, so `block_range` returned `None` above.
            Encoding::Empty => Err(Error::BlockOutOfRange {
                index: j,
                nblocks: 0,
            }),
            Encoding::Stored => {
                let stored = self
                    .src
                    .get(Header::LEN + range.start..Header::LEN + range.end)
                    .ok_or(Error::OutOfPrefix {
                        block: j,
                        available: self.src.len(),
                    })?;
                out.copy_from_slice(stored);
                Ok(bsize)
            }
            Encoding::Compressed { compressor, filter } => {
                self.decode_compressed_block(j, out, scratch, compressor, filter)?;
                Ok(bsize)
            }
        }
    }

    /// Iterate over [`Block`] handles, one per block in index order.
    ///
    /// Each [`Block`] is `Copy` and knows its index and decoded byte range, so it can be sent
    /// to a worker and decoded there independently. Give each worker its own [`Scratch`]
    /// and a disjoint output slice.
    ///
    /// ```
    /// use blosc_decode::{Chunk, DecodeLimits, Scratch};
    /// let mut buf = vec![2u8, 1, 0x02, 1]; // stored chunk, typesize 1, blocksize 4
    /// for v in [6u32, 4, 22] {
    ///     buf.extend_from_slice(&v.to_le_bytes());
    /// }
    /// buf.extend_from_slice(b"abcdef");
    /// let chunk = Chunk::open(&buf, DecodeLimits::default())?;
    /// let mut scratch = Scratch::new();
    /// let mut out = vec![0u8; 6];
    /// for block in chunk.blocks() {
    ///     let r = block.range();
    ///     block.decode_into(&mut out[r], &mut scratch)?;
    /// }
    /// assert_eq!(&out, b"abcdef");
    /// # Ok::<(), blosc_decode::Error>(())
    /// ```
    pub fn blocks(
        &self,
    ) -> impl ExactSizeIterator<Item = Block<'a>> + DoubleEndedIterator + Clone + '_ {
        let chunk = *self;
        (0..self.nblocks).map(move |index| Block { chunk, index })
    }

    /// Decode items `items.start..items.end` (in units of [`Header::typesize`]) into
    /// `dst[..len]` and return `len = (items.end - items.start) * typesize`.
    ///
    /// Only the blocks overlapping the range are decoded. An empty range returns `Ok(0)`.
    ///
    /// ```
    /// use blosc_decode::{Chunk, DecodeLimits, Scratch};
    /// let mut buf = vec![2u8, 1, 0x02, 2]; // stored chunk, typesize 2, blocksize 4
    /// for v in [8u32, 4, 24] {
    ///     buf.extend_from_slice(&v.to_le_bytes());
    /// }
    /// buf.extend_from_slice(b"aabbccdd");
    /// let chunk = Chunk::open(&buf, DecodeLimits::default())?;
    /// let mut out = [0u8; 4];
    /// let n = chunk.decode_items_into(1..3, &mut out, &mut Scratch::new())?;
    /// assert_eq!(&out[..n], b"bbcc");
    /// # Ok::<(), blosc_decode::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if `items.start > items.end` or `items.end` exceeds the
    /// chunk's item count (`nbytes / typesize`), [`Error::OutputTooSmall`] if `dst` is shorter
    /// than the requested bytes, else the errors of [`Self::decode_block_into`].
    pub fn decode_items_into(
        &self,
        items: Range<usize>,
        dst: &mut [u8],
        scratch: &mut Scratch,
    ) -> Result<usize, Error> {
        let ts = self.header.typesize();
        let total_items = self.header.nbytes / ts.max(1);
        if items.start > items.end || items.end > total_items {
            return Err(Error::InvalidArgument("item range out of bounds"));
        }
        // In bounds: end * ts <= nbytes.
        let start = items.start * ts;
        let end = items.end * ts;
        let len = end - start;
        let Some(dst) = dst.get_mut(..len) else {
            return Err(Error::OutputTooSmall {
                needed: len,
                got: dst.len(),
            });
        };
        if len == 0 {
            return Ok(0);
        }
        let bs = self.header.blocksize.max(1);
        let mut tmp: Vec<u8> = Vec::new();
        for j in start / bs..=(end - 1) / bs {
            let Some(br) = self.block_range(j) else {
                return Err(Error::BlockOutOfRange {
                    index: j,
                    nblocks: self.nblocks,
                });
            };
            let lo = start.max(br.start);
            let hi = end.min(br.end);
            let out = &mut dst[lo - start..hi - start];
            if lo == br.start && hi == br.end {
                self.decode_block_into(j, out, scratch)?;
            } else {
                grow_buffer(&mut tmp, br.len())?;
                self.decode_block_into(j, &mut tmp, scratch)?;
                out.copy_from_slice(&tmp[lo - br.start..hi - br.start]);
            }
        }
        Ok(len)
    }

    /// Decode the whole chunk into `out[..nbytes]` and return `nbytes`.
    ///
    /// The contents of `out` are unspecified after an error.
    ///
    /// # Errors
    ///
    /// [`Error::OutputTooSmall`] if `out.len() < nbytes`, else the errors of
    /// [`Self::decode_block_into`].
    pub fn decode_into(&self, out: &mut [u8], scratch: &mut Scratch) -> Result<usize, Error> {
        let nbytes = self.header.nbytes;
        let Some(out) = out.get_mut(..nbytes) else {
            return Err(Error::OutputTooSmall {
                needed: nbytes,
                got: out.len(),
            });
        };
        if let Some(stored) = self.stored_bytes() {
            out.copy_from_slice(stored);
            return Ok(nbytes);
        }
        for j in 0..self.nblocks {
            let range = self.block_range(j).unwrap_or(0..0);
            self.decode_block_into(j, &mut out[range], scratch)?;
        }
        Ok(nbytes)
    }

    /// Locate compressed block `j` and return a cursor over its streams, after checking that
    /// the block offset lies within the payload. Stream headers and payloads are validated as
    /// the cursor advances.
    ///
    /// This is the single parser of the block/stream envelope: [`Self::open`],
    /// [`Self::block_available`] and [`Self::decode_block_into`] all go through it.
    fn parse_block_streams(&self, j: usize) -> Result<BlockStreams<'a>, Error> {
        let corrupt = |reason| Error::Corrupt {
            block: Some(j),
            reason,
        };
        let range = self.block_range(j).ok_or(Error::BlockOutOfRange {
            index: j,
            nblocks: self.nblocks,
        })?;
        let bsize = range.len();
        let table = &self.src[Header::LEN..];
        let bstart = self.header.block_compressed_offset(table, j)?;
        let mut bound = self.header.cbytes;
        if self.lazy_bounds && j + 1 < self.nblocks {
            // Ordered prefix opens defer validation. Skip aliases by binary search
            // so random reads never rescan a long run linearly.
            let offsets = &table.as_chunks::<4>().0[j + 1..self.nblocks];
            let mut next_index = j + 1;
            if u32::from_le_bytes(offsets[0]) as usize == bstart {
                next_index +=
                    offsets.partition_point(|&v| u32::from_le_bytes(v) as usize == bstart);
            }
            // An invalid later offset must not hide a readable prefix block.
            if let Ok(next) = self.header.block_compressed_offset(table, next_index) {
                bound = next;
            }
        }
        let is_split = self.is_split_block(bsize);
        let typesize = self.header.typesize();
        if is_split && !bsize.is_multiple_of(typesize) {
            // c-blosc rejects this too: the streams would not cover the block.
            return Err(corrupt("split block is not a multiple of typesize"));
        }
        let nstreams = if is_split { typesize } else { 1 };
        Ok(BlockStreams {
            src: self.src,
            cbytes: bound,
            block: j,
            pos: bstart,
            remaining: nstreams,
            nstreams,
            stream_uncomp: bsize / nstreams,
        })
    }

    /// Check block `j`'s offset and every stream envelope (cheap; touches no payload).
    fn check_block_envelope(&self, j: usize) -> Result<(), Error> {
        self.parse_block_streams(j)?.validate()
    }

    /// Whether a block of `bsize` bytes was split into `typesize` streams.
    fn is_split_block(&self, bsize: usize) -> bool {
        is_split_block(&self.header, bsize)
    }

    /// Decode compressed block `j` into `out` (exactly the block's length).
    fn decode_compressed_block(
        &self,
        j: usize,
        out: &mut [u8],
        scratch: &mut Scratch,
        compressor: Compressor,
        filter: Filter,
    ) -> Result<(), Error> {
        let streams = self.parse_block_streams(j)?;
        decode_compressed_block_streams(
            &self.header,
            streams,
            out,
            scratch,
            compressor,
            filter,
            None,
        )?;
        Ok(())
    }
}

/// Decode one compressed block from `streams` into `out` (exact block length), returning
/// `streams.pos` after reading the block's streams.
fn decode_compressed_block_streams(
    header: &Header,
    mut streams: BlockStreams<'_>,
    out: &mut [u8],
    scratch: &mut Scratch,
    compressor: Compressor,
    filter: Filter,
    mut provider: Option<&mut dyn CodecProvider>,
) -> Result<usize, Error> {
    let j = streams.block;
    let bsize = out.len();
    let typesize = header.typesize();
    let BlockStreams {
        nstreams,
        stream_uncomp,
        ..
    } = streams;

    // A bitshuffle block whose element count is not a multiple of 8 was stored as-is.
    let filter = match filter {
        Filter::BitShuffle if !blosc_block_is_bitshuffled(bsize, typesize) => Filter::None,
        f => f,
    };

    // Fast path: unsplit verbatim/zero filtered block — unshuffle/unbitshuffle directly from
    // the borrowed input slice into `out`, skipping `block_scratch` entirely.
    if filter != Filter::None && nstreams == 1 {
        let mut probe = streams.clone();
        match probe.next_stream()? {
            StreamSlice::Verbatim(comp_slice) => {
                if filter == Filter::Shuffle {
                    unshuffle_slice(comp_slice, out, typesize);
                } else {
                    // `block_scratch` is otherwise unused on this path, so it doubles as the
                    // bit-transpose buffer for non-standard element widths. Size it up front
                    // so `unbitshuffle_slice` stays within the working-memory budget.
                    let needed = unbitshuffle_scratch_len(comp_slice.len(), typesize);
                    if needed > 0 {
                        scratch.ensure_len(needed)?;
                    }
                    unbitshuffle_slice(
                        comp_slice,
                        out,
                        typesize,
                        &mut scratch.block_scratch[..needed],
                    );
                }
                return Ok(probe.pos);
            }
            StreamSlice::ZeroRun => {
                // Filtering all zeros produces all zeros.
                out.fill(0);
                return Ok(probe.pos);
            }
            StreamSlice::Compressed(_) => {}
        }
    }

    // Fast path: split filtered block with standard element width (2, 4, 8, 16).
    // Verbatim planes are read directly from `src` without copying into `block_scratch`,
    // and an all-zero block fills `out` directly without touching `block_scratch`.
    if nstreams > 1 && filter != Filter::None && matches!(typesize, 2 | 4 | 8 | 16) {
        #[derive(Clone, Copy)]
        enum PlaneSrc<'a> {
            Zero,
            Verbatim(&'a [u8]),
            Scratch,
        }
        let mut plane_srcs = [PlaneSrc::Zero; BLOSC_MAX_SPLITS];
        let mut any_non_zero = false;
        let mut any_zero = false;
        let mut scratch_ready = false;

        for (k, slot) in plane_srcs[..nstreams].iter_mut().enumerate() {
            match streams.next_stream()? {
                StreamSlice::ZeroRun => {
                    *slot = PlaneSrc::Zero;
                    any_zero = true;
                }
                StreamSlice::Verbatim(comp_slice) => {
                    *slot = PlaneSrc::Verbatim(comp_slice);
                    any_non_zero = true;
                }
                StreamSlice::Compressed(comp_slice) => {
                    any_non_zero = true;
                    if !scratch_ready {
                        scratch.ensure_len(bsize)?;
                        scratch_ready = true;
                    }
                    let start = k * stream_uncomp;
                    let stream_dst = &mut scratch.block_scratch[start..start + stream_uncomp];
                    if let Err(reason) = decompress_blosc_stream(
                        compressor,
                        comp_slice,
                        stream_dst,
                        &mut scratch.codecs,
                        &mut provider,
                    ) {
                        return Err(Error::Codec {
                            compressor,
                            block: j,
                            reason,
                        });
                    }
                    *slot = PlaneSrc::Scratch;
                }
            }
        }

        if !any_non_zero {
            out.fill(0);
            return Ok(streams.pos);
        }

        if any_zero {
            if !scratch_ready {
                scratch.ensure_len(bsize)?;
            }
            for (k, &src_kind) in plane_srcs[..nstreams].iter().enumerate() {
                if matches!(src_kind, PlaneSrc::Zero) {
                    let start = k * stream_uncomp;
                    scratch.block_scratch[start..start + stream_uncomp].fill(0);
                }
            }
        }

        let scratch_buf = &scratch.block_scratch;
        let plane = |k: usize| -> &[u8] {
            match plane_srcs[k] {
                PlaneSrc::Verbatim(s) => s,
                PlaneSrc::Scratch | PlaneSrc::Zero => {
                    let start = k * stream_uncomp;
                    &scratch_buf[start..start + stream_uncomp]
                }
            }
        };

        match filter {
            Filter::Shuffle => match typesize {
                2 => unshuffle_planes_2(plane(0), plane(1), out),
                4 => unshuffle_planes_4(plane(0), plane(1), plane(2), plane(3), out),
                8 => unshuffle_planes_8(core::array::from_fn(plane), out),
                16 => unshuffle_planes_16(core::array::from_fn(plane), out),
                _ => unreachable!(),
            },
            Filter::BitShuffle => {
                let n_groups = stream_uncomp / 8;
                match typesize {
                    2 => unbitshuffle_tiled_planes::<2>(core::array::from_fn(plane), out, n_groups),
                    4 => unbitshuffle_tiled_planes::<4>(core::array::from_fn(plane), out, n_groups),
                    8 => unbitshuffle_tiled_planes::<8>(core::array::from_fn(plane), out, n_groups),
                    16 => {
                        unbitshuffle_tiled_planes::<16>(core::array::from_fn(plane), out, n_groups)
                    }
                    _ => unreachable!(),
                }
            }
            Filter::None => unreachable!(),
        }
        return Ok(streams.pos);
    }

    // A split stream must produce at least 128 bytes. Check BloscLZ's initial
    // literal runs before writing any planes: a lone run can produce at most 32.
    // Other codec failures may still leave partial output, as documented.
    if filter == Filter::None && nstreams > 1 && compressor == Compressor::BloscLz {
        let mut probe = streams.clone();
        while probe.remaining > 0 {
            if let StreamSlice::Compressed(src) = probe.next_stream()? {
                let end = 1 + blosclz_first_literal_len(src[0]);
                if end >= src.len() {
                    return Err(Error::Codec {
                        compressor,
                        block: j,
                        reason: if end == src.len() {
                            "decoded length mismatch"
                        } else {
                            "truncated blosclz literal run"
                        },
                    });
                }
            }
        }
    }

    let block_dst = if filter != Filter::None {
        scratch.ensure_len(bsize)?;
        &mut scratch.block_scratch[..bsize]
    } else {
        &mut *out
    };

    for stream_dst in block_dst.chunks_exact_mut(stream_uncomp) {
        match streams.next_stream()? {
            // Zero-run optimization: stream is all zero bytes.
            StreamSlice::ZeroRun => stream_dst.fill(0),
            // Stored verbatim because compression did not shrink it.
            StreamSlice::Verbatim(comp_slice) => stream_dst.copy_from_slice(comp_slice),
            StreamSlice::Compressed(comp_slice) => {
                if let Err(reason) = decompress_blosc_stream(
                    compressor,
                    comp_slice,
                    stream_dst,
                    &mut scratch.codecs,
                    &mut provider,
                ) {
                    return Err(Error::Codec {
                        compressor,
                        block: j,
                        reason,
                    });
                }
            }
        }
    }

    match filter {
        Filter::None => {}
        Filter::Shuffle => unshuffle_slice(&scratch.block_scratch[..bsize], out, typesize),
        // Reuses `block_scratch` as the transpose buffer: no second block-sized buffer.
        Filter::BitShuffle => {
            unbitshuffle_in_place_src(&mut scratch.block_scratch[..bsize], out, typesize);
        }
    }
    Ok(streams.pos)
}

/// Whether a block of `bsize` bytes of a chunk with `header` was split into `typesize` streams.
fn is_split_block(header: &Header, bsize: usize) -> bool {
    // Blosc 1.x splits a full block into `typesize` independent streams when the no-split
    // bit is clear; the trailing partial block (`bsize < blocksize`) is never split.
    let typesize = header.typesize();
    header.split
        && typesize <= BLOSC_MAX_SPLITS
        && bsize / typesize >= BLOSC_MIN_BUFFERSIZE
        && bsize == header.blocksize
}

/// Filter scratch + sub-codec workspace for a single block (excludes decoded output).
fn block_extra_working_bytes(header: &Header) -> usize {
    let block = header.max_block_len();
    match header.encoding {
        Encoding::Empty | Encoding::Stored => 0,
        Encoding::Compressed { compressor, filter } => {
            let scratch = if filter != Filter::None { block } else { 0 };
            scratch.saturating_add(codec_workspace_bytes(compressor, block))
        }
    }
}

/// See [`Chunk::working_bytes_estimate`].
fn working_bytes_estimate(header: &Header) -> usize {
    header
        .nbytes
        .saturating_add(block_extra_working_bytes(header))
}

/// One compressed stream of a block, classified by its envelope header.
#[derive(Debug, Clone, Copy)]
enum StreamSlice<'a> {
    /// `ctbytes == 0`: the stream decodes to all zero bytes.
    ZeroRun,
    /// `ctbytes == uncompressed length`: stored as-is.
    Verbatim(&'a [u8]),
    /// Sub-codec payload.
    Compressed(&'a [u8]),
}

/// Cursor over the streams of one block (see [`Chunk::parse_block_streams`]).
#[derive(Debug, Clone)]
struct BlockStreams<'a> {
    /// The readable part of the chunk.
    src: &'a [u8],
    /// Physical block end: reads past it are corrupt, reads past `src` but within it are
    /// out of the prefix.
    cbytes: usize,
    block: usize,
    pos: usize,
    remaining: usize,
    nstreams: usize,
    stream_uncomp: usize,
}

impl<'a> BlockStreams<'a> {
    fn validate(mut self) -> Result<(), Error> {
        while self.remaining > 0 {
            self.next_stream()?;
        }
        Ok(())
    }

    /// Check that `src[..end]` is readable and within the declared `cbytes` bound.
    fn need(&self, end: Option<usize>, reason: &'static str) -> Result<usize, Error> {
        match end {
            Some(end) if end > self.cbytes => Err(Error::Corrupt {
                block: Some(self.block),
                reason,
            }),
            Some(end) if end <= self.src.len() => Ok(end),
            Some(_) => Err(Error::OutOfPrefix {
                block: self.block,
                available: self.src.len(),
            }),
            None => Err(Error::Corrupt {
                block: Some(self.block),
                reason,
            }),
        }
    }

    fn next_stream(&mut self) -> Result<StreamSlice<'a>, Error> {
        debug_assert!(self.remaining > 0);
        self.remaining = self.remaining.saturating_sub(1);
        let start = self.need(self.pos.checked_add(4), "truncated stream header")?;
        let ct_bytes = [
            self.src[self.pos],
            self.src[self.pos + 1],
            self.src[self.pos + 2],
            self.src[self.pos + 3],
        ];
        let ct = usize::try_from(i32::from_le_bytes(ct_bytes)).map_err(|_| Error::Corrupt {
            block: Some(self.block),
            reason: "negative stream size",
        })?;
        let end = self.need(start.checked_add(ct), "truncated stream payload")?;
        self.pos = end;
        Ok(if ct == 0 {
            StreamSlice::ZeroRun
        } else if ct == self.stream_uncomp {
            StreamSlice::Verbatim(&self.src[start..end])
        } else {
            StreamSlice::Compressed(&self.src[start..end])
        })
    }
}

/// Decompress a Blosc 1.x buffer using [`DecodeLimits::default`]: at most 128 MiB of output and
/// 256 MiB of total working memory.
///
/// # Errors
///
/// Returns an [`Error`] if the buffer is malformed, unsupported, or exceeds either limit.
///
/// ```
/// // A "memcpy'd" Blosc buffer: 16-byte header followed by the raw payload.
/// let payload = [1u8, 2, 3, 4];
/// let mut buf = vec![2, 1, 0x02, 1]; // version, versionlz, MEMCPYED flag, typesize
/// buf.extend_from_slice(&4u32.to_le_bytes()); // nbytes
/// buf.extend_from_slice(&4u32.to_le_bytes()); // blocksize
/// buf.extend_from_slice(&20u32.to_le_bytes()); // cbytes
/// buf.extend_from_slice(&payload);
/// assert_eq!(blosc_decode::decompress(&buf)?, payload);
/// # Ok::<(), blosc_decode::Error>(())
/// ```
pub fn decompress(src: &[u8]) -> Result<Vec<u8>, Error> {
    Scratch::new().decompress(src)
}

/// Decompress a Blosc 1.x buffer under explicit decoded-size and working-memory limits.
///
/// Both limits, the version policy and the whole block-offset/stream-envelope table are
/// checked before the output buffer is allocated. To reuse scratch buffers and sub-codec state
/// across calls, use [`Scratch::decompress_with`].
///
/// # Errors
///
/// Returns an [`Error`] if the buffer is malformed, unsupported, or exceeds either limit
/// ([`Error::DecodedLimitExceeded`] / [`Error::WorkingLimitExceeded`]).
///
/// ```
/// use blosc_decode::{DecodeLimits, Error, decompress_with};
/// let mut buf = vec![2u8, 1, 0x02, 1];
/// for v in [3u32, 3, 19] {
///     buf.extend_from_slice(&v.to_le_bytes());
/// }
/// buf.extend_from_slice(b"abc");
/// assert_eq!(decompress_with(&buf, DecodeLimits::new(3))?, b"abc");
/// let tight = DecodeLimits::new(3).with_max_working_bytes(2);
/// assert_eq!(
///     decompress_with(&buf, tight),
///     Err(Error::WorkingLimitExceeded { required: 3, limit: 2 })
/// );
/// # Ok::<(), Error>(())
/// ```
pub fn decompress_with(src: &[u8], limits: DecodeLimits) -> Result<Vec<u8>, Error> {
    Scratch::new().decompress_with(src, limits)
}

/// Reserve an empty `Vec<u8>` with exact capacity `len`, failing instead of panicking when `len`
/// exceeds `Vec`'s capacity limit (`isize::MAX`, reachable on 32-bit targets) or the allocator
/// refuses.
fn reserve_output(len: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        return Err(Error::DecodedLimitExceeded {
            declared: len,
            limit: isize::MAX as usize,
        });
    }
    Ok(out)
}

/// Allocate a zeroed output buffer of `len` bytes, failing instead of panicking on allocation
/// failure.
fn alloc_output(len: usize) -> Result<Vec<u8>, Error> {
    let mut out = reserve_output(len)?;
    out.resize(len, 0);
    Ok(out)
}

/// Decompress a Blosc 1.x buffer into `dst` and return the decoded length.
///
/// `dst.len()` is the decoded-size limit (the working-memory limit is derived from it as by
/// [`DecodeLimits::new`]), so a buffer that does not fit fails with
/// [`Error::OutputTooSmall`] before anything is decoded. To reuse scratch buffers and
/// sub-codec state across calls, use [`Scratch::decompress_into`] (or
/// [`Scratch::decompress_into_with`] for explicit [`DecodeLimits`]).
///
/// The contents of `dst` are unspecified after an error.
///
/// # Errors
///
/// As for [`decompress_with`].
///
/// ```
/// let mut buf = vec![2u8, 1, 0x02, 1];
/// for v in [3u32, 3, 19] {
///     buf.extend_from_slice(&v.to_le_bytes());
/// }
/// buf.extend_from_slice(b"abc");
/// let mut out = [0u8; 8];
/// let n = blosc_decode::decompress_into(&buf, &mut out)?;
/// assert_eq!(&out[..n], b"abc");
/// # Ok::<(), blosc_decode::Error>(())
/// ```
pub fn decompress_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    Scratch::new().decompress_into(src, dst)
}

/// Whether c-blosc 1.x bit-shuffled a block of `bsize` bytes that carries the bitshuffle flag.
///
/// `blosc_internal_bitshuffle` (c-blosc `blosc/shuffle.c`) transposes a block only when its
/// whole-element count is a multiple of 8, then copies the bytes after the last whole element.
/// Any other block is stored as-is with the flag still set, and `blosc_c`/`blosc_d` skip the
/// filter for a block shorter than one element. The count is per block, so the partial last
/// block of a chunk is judged on its own length.
fn blosc_block_is_bitshuffled(bsize: usize, typesize: usize) -> bool {
    bsize >= typesize && (bsize / typesize).is_multiple_of(8)
}

/// Decompress one sub-codec stream into exactly `dst`; returns a diagnostic reason if the
/// stream is malformed, violates a sub-codec check, or does not decode to `dst.len()` bytes.
fn decompress_blosc_stream(
    compressor: Compressor,
    src: &[u8],
    dst: &mut [u8],
    #[allow(unused_variables)] codecs: &mut CodecScratch,
    provider: &mut Option<&mut dyn CodecProvider>,
) -> Result<(), &'static str> {
    let written = match provider
        .as_deref_mut()
        .and_then(|p| p.decode(compressor, src, dst))
    {
        Some(result) => result?,
        None => match compressor {
            Compressor::BloscLz => decompress_blosclz(src, dst)?,
            Compressor::Lz4 => crate::lz4::decompress_into(src, dst).map_err(|e| match e {
                crate::lz4::Error::OutputTooSmall => {
                    "lz4 output exceeds expected block/stream size"
                }
                crate::lz4::Error::Malformed => "malformed lz4 block",
            })?,
            #[cfg(feature = "zlib")]
            Compressor::Zlib => inflate_zlib_into(src, dst, codecs)?,
            #[cfg(feature = "zstd")]
            Compressor::Zstd => zstd_into(src, dst, codecs)?,
            // A streaming provider may decline a disabled codec.
            #[cfg(not(feature = "zlib"))]
            Compressor::Zlib => return Err("zlib feature disabled"),
            #[cfg(not(feature = "zstd"))]
            Compressor::Zstd => return Err("zstd feature disabled"),
        },
    };
    if written != dst.len() {
        return Err("decoded length mismatch");
    }
    Ok(())
}

#[cfg(feature = "zlib")]
/// Decode a zlib stream into exactly `dst`, requiring the stream to end at `dst.len()` bytes.
fn inflate_zlib_into(
    src: &[u8],
    dst: &mut [u8],
    codecs: &mut CodecScratch,
) -> Result<usize, &'static str> {
    crate::zlib::decompress_into(src, dst, codecs.zlib_scratch()).map_err(|e| match e {
        crate::zlib::Error::OutputTooSmall => "zlib output exceeds expected block/stream size",
        crate::zlib::Error::Malformed => "malformed zlib stream",
        crate::zlib::Error::BadChecksum => "zlib Adler-32 checksum mismatch",
        crate::zlib::Error::UnsupportedDictionary => "zlib stream requires a preset dictionary",
    })
}

#[cfg(feature = "zstd")]
/// Decode a single zstd frame into exactly `dst`; extra output beyond `dst.len()` is an error.
fn zstd_into(src: &[u8], dst: &mut [u8], codecs: &mut CodecScratch) -> Result<usize, &'static str> {
    use crate::zstd::Error as E;
    let map_zstd_err = |e: E| match e {
        E::OutputTooSmall => "zstd output exceeds expected block/stream size",
        E::BadChecksum => "zstd content checksum mismatch",
        E::UnsupportedDictionary => "zstd frame requires an unsupported dictionary",
        E::InvalidDictionary | E::DictionaryMismatch => "invalid zstd dictionary",
        E::AllocationFailed => "zstd literals allocation failed",
        E::WindowTooLarge => "zstd frame window exceeds stream cap",
        E::ContentSizeMismatch => "zstd frame content size does not match the stream size",
        E::Malformed | E::BadMagic | E::SkippableFrame | E::TrailingData => "malformed zstd frame",
    };
    let hdr = crate::zstd::validate_frame_header(src, zstd_window_cap(dst.len()))
        .map_err(map_zstd_err)?;
    if hdr.content_size().is_some_and(|n| n != dst.len() as u64) {
        return Err(map_zstd_err(E::ContentSizeMismatch));
    }
    crate::zstd::decompress_validated_into(src, dst, &hdr, codecs.zstd_scratch())
        .map_err(map_zstd_err)
}

/// The top three bits encode the format level, leaving a run of 1..=32 literals.
fn blosclz_first_literal_len(ctrl: u8) -> usize {
    usize::from(ctrl & 31) + 1
}

/// Pure-Rust bounds-checked BloscLZ decoder (Blosc1 format).
/// Returns the number of bytes written, or a static reason string if the stream is malformed.
fn decompress_blosclz(src: &[u8], dst: &mut [u8]) -> Result<usize, &'static str> {
    const FAST_SRC_SLACK: usize = 36;
    const FAST_DST_SLACK: usize = 64;

    if src.is_empty() {
        return Ok(0);
    }

    let first_lit = blosclz_first_literal_len(src[0]);
    if 1 + first_lit > src.len() {
        return Err("truncated blosclz literal run");
    }
    if first_lit > dst.len() {
        return Err("blosclz output exceeds expected block/stream size");
    }
    dst[..first_lit].copy_from_slice(&src[1..1 + first_lit]);
    let mut ip = 1 + first_lit;
    let mut op = first_lit;

    // Fastloop: guaranteed >= 36 input bytes and >= 64 output slack bytes at loop entry.
    if src.len() >= FAST_SRC_SLACK && dst.len() >= FAST_DST_SLACK {
        let fast_iend = src.len() - FAST_SRC_SLACK;
        let fast_oend = dst.len() - FAST_DST_SLACK;

        while ip <= fast_iend && op < fast_oend {
            let ctrl = src[ip] as usize;
            ip += 1;

            if ctrl < 32 {
                // Literal run: 1..=32 bytes. Wild 16B or 32B copy avoids dynamic memcpy.
                let lit_len = ctrl + 1;
                if lit_len <= 16 {
                    dst[op..op + 16].copy_from_slice(&src[ip..ip + 16]);
                } else {
                    dst[op..op + 32].copy_from_slice(&src[ip..ip + 32]);
                }
                ip += lit_len;
                op += lit_len;
                continue;
            }

            let mut match_len = ctrl >> 5;
            let mut ofs = (ctrl & 31) << 8;

            if match_len != 7 {
                // Short match: 3..=8 bytes. `ip <= fast_iend + 1` leaves >= 35 input bytes.
                match_len += 2;
                ofs += src[ip] as usize;
                ip += 1;
                if ofs == 0x1FFF {
                    ofs += ((src[ip] as usize) << 8) | (src[ip + 1] as usize);
                    ip += 2;
                }
                let dist = ofs + 1;
                if dist > op {
                    return Err("invalid blosclz match offset");
                }
                if dist >= 8 {
                    let m = op - dist;
                    let (left, right) = dst.split_at_mut(op);
                    right[..8].copy_from_slice(&left[m..m + 8]);
                } else {
                    crate::lz4::copy_small_offset::<true>(dst, op, dist, match_len);
                }
                op += match_len;
            } else {
                // Long match: >= 9 bytes.
                loop {
                    if ip >= src.len() {
                        return Err("truncated blosclz match length");
                    }
                    let code = src[ip] as usize;
                    ip += 1;
                    match_len = match_len.saturating_add(code);
                    if code != 255 {
                        break;
                    }
                    // Fast skip runs of 255 bytes in 8-byte chunks.
                    while ip + 8 <= src.len() {
                        let word = u64::from_ne_bytes([
                            src[ip],
                            src[ip + 1],
                            src[ip + 2],
                            src[ip + 3],
                            src[ip + 4],
                            src[ip + 5],
                            src[ip + 6],
                            src[ip + 7],
                        ]);
                        if word == u64::MAX {
                            ip += 8;
                            match_len = match_len.saturating_add(8 * 255);
                        } else {
                            break;
                        }
                    }
                }
                let match_len = match_len.saturating_add(2);
                if ip >= src.len() {
                    return Err("truncated blosclz match offset");
                }
                ofs += src[ip] as usize;
                ip += 1;
                if ofs == 0x1FFF {
                    if ip + 2 > src.len() {
                        return Err("truncated blosclz extended match offset");
                    }
                    ofs += ((src[ip] as usize) << 8) | (src[ip + 1] as usize);
                    ip += 2;
                }
                let dist = ofs + 1;
                if dist > op {
                    return Err("invalid blosclz match offset");
                }
                if match_len > dst.len() - op {
                    return Err("blosclz output exceeds expected block/stream size");
                }
                if op + match_len <= fast_oend {
                    crate::lz4::copy_match_fastloop(dst, op, dist, match_len);
                } else {
                    crate::lz4::copy_match_general(dst, op, dist, match_len);
                }
                op += match_len;
            }
        }
    }

    // Safe tail loop: exact bounds checking for the remaining bytes.
    while ip < src.len() {
        let ctrl = src[ip] as usize;
        ip += 1;
        if ctrl < 32 {
            let lit_len = ctrl + 1;
            if ip + lit_len > src.len() {
                return Err("truncated blosclz literal run");
            }
            if lit_len > dst.len() - op {
                return Err("blosclz output exceeds expected block/stream size");
            }
            dst[op..op + lit_len].copy_from_slice(&src[ip..ip + lit_len]);
            ip += lit_len;
            op += lit_len;
        } else {
            let mut match_len = ctrl >> 5;
            let mut ofs = (ctrl & 31) << 8;
            if match_len == 7 {
                loop {
                    if ip >= src.len() {
                        return Err("truncated blosclz match length");
                    }
                    let code = src[ip] as usize;
                    ip += 1;
                    match_len = match_len.saturating_add(code);
                    if code != 255 {
                        break;
                    }
                }
            }
            let match_len = match_len.saturating_add(2);
            if ip >= src.len() {
                return Err("truncated blosclz match offset");
            }
            ofs += src[ip] as usize;
            ip += 1;
            if ofs == 0x1FFF {
                if ip + 2 > src.len() {
                    return Err("truncated blosclz extended match offset");
                }
                ofs += ((src[ip] as usize) << 8) | (src[ip + 1] as usize);
                ip += 2;
            }
            let dist = ofs + 1;
            if dist > op {
                return Err("invalid blosclz match offset");
            }
            if match_len > dst.len() - op {
                return Err("blosclz output exceeds expected block/stream size");
            }
            crate::lz4::copy_match_general(dst, op, dist, match_len);
            op += match_len;
        }
    }
    Ok(op)
}

#[cfg(test)]
mod tests;
