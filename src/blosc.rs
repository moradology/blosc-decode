//! Pure-Rust Blosc 1.x container decoder.
//!
//! Parses the 16-byte Blosc header and block offset table, decodes each block/stream with
//! `blosclz` (in-crate), `lz4` (vendored safe decoder), `zlib` (`flate2`/`zlib-rs`, feature
//! `zlib`) or `zstd` (`ruzstd`, feature `zstd`), and applies the header's `shuffle` or
//! `bitshuffle` inverse filter.

use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;

use crate::error::{Error, HeaderError, Unsupported};
use crate::shuffle::{
    unbitshuffle_in_place_src, unbitshuffle_into, unbitshuffle_tiled_planes, unshuffle_into,
    unshuffle_planes_2, unshuffle_planes_4, unshuffle_planes_8, unshuffle_planes_16,
};

/// Blosc 1.x container format version accepted by c-blosc (`BLOSC_VERSION_FORMAT`).
const BLOSC_VERSION_FORMAT: u8 = 2;
/// Sub-codec format version c-blosc writes and requires for every supported sub-codec
/// (`BLOSC_{BLOSCLZ,LZ4,LZ4HC,ZLIB,ZSTD}_VERSION_FORMAT`).
const BLOSC_CODEC_VERSION_FORMAT: u8 = 1;

/// Upper bound on the zlib inflate state (32 KiB window plus tables).
const ZLIB_WORKSPACE_BYTES: usize = 64 * 1024;
/// Upper bound on the size-independent part of the zstd decoder state: one 128 KiB block in
/// flight, ring-buffer growth slack and entropy tables.
const ZSTD_FIXED_WORKSPACE_BYTES: usize = 1024 * 1024;
/// Number of window-sized buffers `ruzstd` can hold at once. Its ring buffer reserves
/// `(window + block - slack).next_power_of_two() + slack + 1` bytes (up to about twice the
/// window) and allocates that replacement *before* freeing the previous buffer (itself up to
/// one window plus slack), so peak usage is about three windows.
const ZSTD_WINDOW_COPIES: usize = 3;
/// Smallest window a zstd frame can declare (`1 << ZSTD_WINDOWLOG_ABSOLUTEMIN`).
const ZSTD_MIN_WINDOW: usize = 1 << 10;

/// Largest zstd window accepted for a stream that decodes to `stream_len` bytes.
///
/// zstd clamps the window of a frame with a known source size to the next power of two of that
/// size (and c-blosc frames are single-segment, so window == content size). The decoder
/// reserves the declared window up front, so anything larger is a memory-amplification vector.
fn zstd_window_cap(stream_len: usize) -> usize {
    stream_len
        .max(ZSTD_MIN_WINDOW)
        .checked_next_power_of_two()
        .unwrap_or(usize::MAX)
}

/// Upper bound on the transient sub-codec workspace needed to decode one stream of at most
/// `stream_len` bytes.
fn codec_workspace_bytes(compressor: Compressor, stream_len: usize) -> usize {
    match compressor {
        Compressor::Zlib => ZLIB_WORKSPACE_BYTES,
        Compressor::Zstd => zstd_window_cap(stream_len)
            .saturating_mul(ZSTD_WINDOW_COPIES)
            .saturating_add(ZSTD_FIXED_WORKSPACE_BYTES),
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeLimits {
    max_decoded_bytes: usize,
    max_working_bytes: usize,
}

impl DecodeLimits {
    /// Default cap on the decoded size of a single Blosc buffer: 128 MiB.
    ///
    /// Header-declared sizes above the limit are rejected *before* any allocation happens.
    pub const DEFAULT_MAX_DECODED_BYTES: usize = 128 * 1024 * 1024;

    /// Default cap on the total working memory of a decode: 256 MiB.
    ///
    /// Working memory is the decoded output plus filter scratch plus sub-codec workspace.
    pub const DEFAULT_MAX_WORKING_BYTES: usize = 256 * 1024 * 1024;

    /// Limits with the given decoded-size cap and a working-memory cap derived from it.
    ///
    /// The derived working cap is the largest working set any frame whose decoded size fits
    /// `max_decoded_bytes` can need (output + one full block of scratch + a zstd window for
    /// a single-stream block + fixed codec state), so it never rejects a frame that the decoded
    /// cap admits. Use [`Self::with_max_working_bytes`] for a tighter budget.
    #[must_use]
    pub fn new(max_decoded_bytes: usize) -> Self {
        let max_working_bytes = max_decoded_bytes
            .saturating_mul(2)
            .saturating_add(codec_workspace_bytes(Compressor::Zstd, max_decoded_bytes))
            .max(max_decoded_bytes.saturating_add(ZLIB_WORKSPACE_BYTES));
        Self {
            max_decoded_bytes,
            max_working_bytes,
        }
    }

    /// Replace the working-memory cap.
    #[must_use]
    pub fn with_max_working_bytes(mut self, max_working_bytes: usize) -> Self {
        self.max_working_bytes = max_working_bytes;
        self
    }

    /// Cap on the header-declared decoded size.
    pub fn max_decoded_bytes(&self) -> usize {
        self.max_decoded_bytes
    }

    /// Cap on the estimated total working memory.
    pub fn max_working_bytes(&self) -> usize {
        self.max_working_bytes
    }
}

impl Default for DecodeLimits {
    /// [`Self::DEFAULT_MAX_DECODED_BYTES`] decoded, [`Self::DEFAULT_MAX_WORKING_BYTES`] working.
    fn default() -> Self {
        Self {
            max_decoded_bytes: Self::DEFAULT_MAX_DECODED_BYTES,
            max_working_bytes: Self::DEFAULT_MAX_WORKING_BYTES,
        }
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
    fn from_code(code: u8) -> Result<Self, Unsupported> {
        let compressor = match code {
            COMP_BLOSCLZ => Self::BloscLz,
            COMP_LZ4 => Self::Lz4,
            COMP_ZLIB => Self::Zlib,
            COMP_ZSTD => Self::Zstd,
            COMP_SNAPPY => return Err(Unsupported::Snappy),
            other => return Err(Unsupported::UnknownCompressor(other)),
        };
        if compressor.is_enabled() {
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
    pub fn name(self) -> &'static str {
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

/// How the payload of a Blosc buffer is stored.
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
                let compressor = Compressor::from_code(flags >> 5)?;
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
    pub fn typesize(&self) -> usize {
        usize::from(self.typesize)
    }

    /// Total decoded size in bytes.
    pub fn nbytes(&self) -> usize {
        self.nbytes
    }

    /// Nominal decoded size of each block (the last block may be shorter, and a crafted header
    /// may declare more than [`Self::nbytes`]; size buffers with [`Chunk::max_block_len`]).
    pub fn blocksize(&self) -> usize {
        self.blocksize
    }

    /// Total compressed size of the chunk in bytes, including the header. Always the value
    /// stored in the header, even for a chunk opened from a shorter prefix.
    pub fn cbytes(&self) -> usize {
        self.cbytes
    }

    /// How the payload is stored.
    pub fn encoding(&self) -> Encoding {
        self.encoding
    }

    /// Number of blocks: 0 for an empty buffer, else `ceil(nbytes / blocksize)`.
    fn nblocks(&self) -> usize {
        if self.nbytes == 0 {
            0
        } else {
            self.nbytes.div_ceil(self.blocksize)
        }
    }

    /// End of the block-offset table (`16 + 4 * nblocks`), or `None` on overflow.
    fn table_end(&self) -> Option<usize> {
        self.nblocks()
            .checked_mul(4)
            .and_then(|n| Self::LEN.checked_add(n))
    }
}

/// Reusable scratch buffers and sub-codec decoder states for [`Chunk::decode_into`],
/// [`Chunk::decode_block_into`], [`decompress_with_scratch`], [`decompress_into_with_scratch`],
/// and [`decompress_into_with`].
///
/// Buffers and sub-codec workspaces (`zlib`, `zstd`) are allocated lazily on first use and reused
/// across blocks and chunks with zero steady-state heap allocations.
#[derive(Default)]
pub struct Scratch {
    block_scratch: Vec<u8>,
    codecs: CodecScratch,
}

#[derive(Default)]
struct CodecScratch {
    #[cfg(feature = "zlib")]
    zlib: Option<flate2::Decompress>,
    #[cfg(feature = "zstd")]
    zstd: Option<alloc::boxed::Box<ruzstd::decoding::FrameDecoder>>,
    /// Largest zstd stream decoded with `self.zstd`, used to bound its retained workspace
    /// in [`Scratch::allocated_bytes`].
    #[cfg(feature = "zstd")]
    zstd_max_stream_len: usize,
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
            total = total.saturating_add(codec_workspace_bytes(
                Compressor::Zstd,
                self.zstd_max_stream_len,
            ));
        }
        total
    }

    #[cfg(feature = "zlib")]
    fn zlib_decoder(&mut self) -> &mut flate2::Decompress {
        match &mut self.zlib {
            Some(dec) => {
                dec.reset(true);
                dec
            }
            slot @ None => slot.insert(flate2::Decompress::new(true)),
        }
    }
}

impl Clone for Scratch {
    /// Returns a fresh empty `Scratch`; buffers and sub-codec states are lazily created on demand.
    fn clone(&self) -> Self {
        Self::new()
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
    pub fn new() -> Self {
        Self::default()
    }

    /// Estimated bytes currently retained by this scratch: the exact capacity of the block
    /// staging buffer plus an upper bound on any cached sub-codec decoder state (`zlib`, `zstd`).
    pub fn allocated_bytes(&self) -> usize {
        self.block_scratch
            .capacity()
            .saturating_add(self.codecs.estimated_bytes())
    }

    /// Grow the block scratch to at least `len` bytes, allocating exactly (no amortized
    /// doubling) so its capacity stays within the working-memory estimate.
    fn ensure_len(&mut self, len: usize) {
        if self.block_scratch.capacity() == 0 {
            self.block_scratch = alloc::vec![0u8; len];
        } else if self.block_scratch.len() < len {
            let have = self.block_scratch.len();
            self.block_scratch.reserve_exact(len - have);
            self.block_scratch.resize(len, 0);
        }
    }
}

/// Result of [`Chunk::open_prefix`].
#[derive(Debug)]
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
#[derive(Debug, Clone)]
pub struct Chunk<'a> {
    /// The readable bytes of the chunk: `src[..cbytes]` for a full open, possibly fewer for a
    /// prefix open. Always holds the header, and the block-offset table if compressed.
    src: &'a [u8],
    header: Header,
    nblocks: usize,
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
        let chunk = Self::new(src, header);
        if let Encoding::Compressed { .. } = header.encoding {
            for j in 0..chunk.nblocks {
                chunk.check_block_envelope(j)?;
            }
        }
        Ok(chunk)
    }

    /// Open a chunk whose on-disk length is `stored_len` from `prefix`, its first bytes.
    ///
    /// Returns [`PrefixOpen::NeedMore`] when `prefix` does not cover the header, or for a
    /// compressed chunk the block-offset table. Otherwise the chunk is
    /// [`PrefixOpen::Ready`]; check [`Chunk::block_available`] before decoding a block, since
    /// blocks past the prefix fail with [`Error::OutOfPrefix`]. Unlike [`Chunk::open`], stream
    /// envelopes are validated per block, as they are decoded. Bytes of `prefix` beyond
    /// `stored_len` are ignored.
    ///
    /// # Errors
    ///
    /// The errors of [`Chunk::open`] that the header alone reveals (with `stored_len` taking
    /// the place of `src.len()`), reported as soon as the header is available.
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
        Ok(PrefixOpen::Ready(Self::new(src, header)))
    }

    /// A chunk over its readable bytes `src` (which must hold the header, and the block-offset
    /// table if compressed).
    fn new(src: &'a [u8], header: Header) -> Self {
        Self {
            src,
            header,
            nblocks: header.nblocks(),
        }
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
    pub fn block_range(&self, j: usize) -> Option<Range<usize>> {
        if j >= self.nblocks {
            return None;
        }
        // `j < nblocks = ceil(nbytes / blocksize)`, so `j * blocksize < nbytes`.
        let start = j * self.header.blocksize;
        let end = start + (self.header.nbytes - start).min(self.header.blocksize);
        Some(start..end)
    }

    /// Maximum decoded length of any block (`min(blocksize, nbytes)`, 0 when empty).
    ///
    /// Use this, not [`Header::blocksize`], to size block buffers: a crafted header may
    /// declare `blocksize >> nbytes`.
    #[inline]
    pub fn max_block_len(&self) -> usize {
        self.header.blocksize.min(self.header.nbytes)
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
    pub fn stored_bytes(&self) -> Option<&'a [u8]> {
        match self.header.encoding {
            Encoding::Empty => Some(&[]),
            Encoding::Stored => self.src.get(Header::LEN..Header::LEN + self.header.nbytes),
            Encoding::Compressed { .. } => None,
        }
    }

    /// Upper-bound estimate of the peak memory a whole-buffer decode of this chunk allocates:
    /// the decoded output ([`Header::nbytes`]), one block of filter scratch (when a shuffle
    /// filter is active or blocks are split) and the transient workspace of the sub-codec for
    /// the largest stream.
    ///
    /// Decoding block by block with [`Self::decode_block_into`] needs the same amount minus
    /// whatever output the caller does not allocate.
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
        // `j < nblocks`, and the table (`Header::table_end`) is inside `src`.
        let off_pos = Header::LEN + 4 * j;
        let &off_bytes = self
            .src
            .get(off_pos..)
            .and_then(|s| s.first_chunk::<4>())
            .ok_or(corrupt("truncated block offset"))?;
        let bstart = i32::from_le_bytes(off_bytes);
        let table_end = Header::LEN + 4 * self.nblocks;
        if bstart < 0 || (bstart as usize) < table_end || (bstart as usize) > self.header.cbytes {
            return Err(corrupt("block offset outside the compressed payload"));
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
            cbytes: self.header.cbytes,
            block: j,
            pos: bstart as usize,
            remaining: nstreams,
            nstreams,
            stream_uncomp: bsize / nstreams,
        })
    }

    /// Check block `j`'s offset and every stream envelope (cheap; touches no payload).
    fn check_block_envelope(&self, j: usize) -> Result<(), Error> {
        let mut streams = self.parse_block_streams(j)?;
        while streams.remaining > 0 {
            streams.next_stream()?;
        }
        Ok(())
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
        let mut streams = self.parse_block_streams(j)?;
        let bsize = out.len();
        let typesize = self.header.typesize();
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
            match streams.clone().next_stream()? {
                StreamSlice::Verbatim(comp_slice) => {
                    if filter == Filter::Shuffle {
                        unshuffle_into(comp_slice, out, typesize);
                    } else {
                        // `block_scratch` is otherwise unused on this path, so it doubles as the
                        // bit-transpose buffer for non-standard element widths. Size it up front
                        // so `unbitshuffle_into` never grows it with amortized over-allocation.
                        if !matches!(typesize, 1 | 2 | 4 | 8 | 16) {
                            scratch.ensure_len(self.max_block_len());
                        }
                        unbitshuffle_into(comp_slice, out, typesize, &mut scratch.block_scratch);
                    }
                    return Ok(());
                }
                StreamSlice::ZeroRun => {
                    // Filtering all zeros produces all zeros.
                    out.fill(0);
                    return Ok(());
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
                            scratch.ensure_len(self.max_block_len().max(bsize));
                            scratch_ready = true;
                        }
                        let start = k * stream_uncomp;
                        let stream_dst = &mut scratch.block_scratch[start..start + stream_uncomp];
                        if !decompress_blosc_stream(
                            compressor,
                            comp_slice,
                            stream_dst,
                            &mut scratch.codecs,
                        ) {
                            return Err(Error::Codec {
                                compressor,
                                block: j,
                            });
                        }
                        *slot = PlaneSrc::Scratch;
                    }
                }
            }

            if !any_non_zero {
                out.fill(0);
                return Ok(());
            }

            if any_zero {
                if !scratch_ready {
                    scratch.ensure_len(self.max_block_len().max(bsize));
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
                        2 => unbitshuffle_tiled_planes::<2>(
                            core::array::from_fn(plane),
                            out,
                            n_groups,
                        ),
                        4 => unbitshuffle_tiled_planes::<4>(
                            core::array::from_fn(plane),
                            out,
                            n_groups,
                        ),
                        8 => unbitshuffle_tiled_planes::<8>(
                            core::array::from_fn(plane),
                            out,
                            n_groups,
                        ),
                        16 => unbitshuffle_tiled_planes::<16>(
                            core::array::from_fn(plane),
                            out,
                            n_groups,
                        ),
                        _ => unreachable!(),
                    }
                }
                Filter::None => unreachable!(),
            }
            return Ok(());
        }

        // Decode into scratch whenever a filter follows or several streams could fail part-way.
        let staged = filter != Filter::None || nstreams > 1;
        if staged {
            scratch.ensure_len(self.max_block_len().max(bsize));
        }
        let block_dst = if staged {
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
                    if !decompress_blosc_stream(
                        compressor,
                        comp_slice,
                        stream_dst,
                        &mut scratch.codecs,
                    ) {
                        return Err(Error::Codec {
                            compressor,
                            block: j,
                        });
                    }
                }
            }
        }

        match filter {
            Filter::None if staged => out.copy_from_slice(&scratch.block_scratch[..bsize]),
            Filter::None => {}
            Filter::Shuffle => unshuffle_into(&scratch.block_scratch[..bsize], out, typesize),
            // Reuses `block_scratch` as the transpose buffer: no second block-sized buffer.
            Filter::BitShuffle => {
                unbitshuffle_in_place_src(&mut scratch.block_scratch[..bsize], out, typesize);
            }
        }
        Ok(())
    }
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

/// See [`Chunk::working_bytes_estimate`].
fn working_bytes_estimate(header: &Header) -> usize {
    let block = header.blocksize.min(header.nbytes);
    let extra = match header.encoding {
        Encoding::Empty | Encoding::Stored => 0,
        Encoding::Compressed { compressor, filter } => {
            let has_split_blocks =
                header.nbytes >= header.blocksize && is_split_block(header, block);
            let scratch = if filter != Filter::None || has_split_blocks {
                block
            } else {
                0
            };
            scratch.saturating_add(codec_workspace_bytes(compressor, block))
        }
    };
    header.nbytes.saturating_add(extra)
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
    /// True compressed size: reads past it are corrupt, reads past `src` but within it are
    /// out of the prefix.
    cbytes: usize,
    block: usize,
    pos: usize,
    remaining: usize,
    nstreams: usize,
    stream_uncomp: usize,
}

impl<'a> BlockStreams<'a> {
    /// Check that `src[..end]` is readable.
    fn need(&self, end: Option<usize>, reason: &'static str) -> Result<usize, Error> {
        match end {
            Some(end) if end <= self.src.len() => Ok(end),
            Some(end) if end <= self.cbytes => Err(Error::OutOfPrefix {
                block: self.block,
                available: self.src.len(),
            }),
            _ => Err(Error::Corrupt {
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
    decompress_with(src, DecodeLimits::default())
}

/// Decompress a Blosc 1.x buffer under explicit decoded-size and working-memory limits.
///
/// Both limits, the version policy and the whole block-offset/stream-envelope table are
/// checked before the output buffer is allocated.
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
    decompress_with_scratch(src, limits, &mut Scratch::new())
}

/// Decompress a Blosc 1.x buffer into a new `Vec<u8>` under explicit [`DecodeLimits`], reusing
/// `scratch` for filter staging and sub-codec workspaces across calls.
///
/// Like [`decompress_with`], both limits, the version policy and the whole block-offset/stream
/// table are checked before allocating the output `Vec<u8>`.
///
/// # Errors
///
/// As for [`decompress_with`].
///
/// ```
/// use blosc_decode::{DecodeLimits, Scratch, decompress_with_scratch};
/// let mut buf = vec![2u8, 1, 0x02, 1];
/// for v in [3u32, 3, 19] {
///     buf.extend_from_slice(&v.to_le_bytes());
/// }
/// buf.extend_from_slice(b"abc");
/// let mut scratch = Scratch::new();
/// assert_eq!(decompress_with_scratch(&buf, DecodeLimits::new(16), &mut scratch)?, b"abc");
/// # Ok::<(), blosc_decode::Error>(())
/// ```
pub fn decompress_with_scratch(
    src: &[u8],
    limits: DecodeLimits,
    scratch: &mut Scratch,
) -> Result<Vec<u8>, Error> {
    let chunk = Chunk::open(src, limits)?;
    if let Some(stored) = chunk.stored_bytes() {
        return Ok(stored.to_vec());
    }
    let mut out = alloc_output(chunk.header.nbytes)?;
    chunk.decode_into(&mut out, scratch)?;
    Ok(out)
}

/// Allocate a zeroed output buffer of `len` bytes, failing instead of panicking when `len`
/// exceeds `Vec`'s capacity limit (`isize::MAX`, reachable on 32-bit targets) or the
/// allocator refuses.
fn alloc_output(len: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    if out.try_reserve_exact(len).is_err() {
        return Err(Error::DecodedLimitExceeded {
            declared: len,
            limit: isize::MAX as usize,
        });
    }
    out.resize(len, 0);
    Ok(out)
}

/// Decompress a Blosc 1.x buffer into `dst` and return the decoded length.
///
/// `dst.len()` is the decoded-size limit (the working-memory limit is derived from it as by
/// [`DecodeLimits::new`]), so a buffer that does not fit fails with
/// [`Error::DecodedLimitExceeded`] before anything is decoded. The contents of `dst` are
/// unspecified after an error.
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
    decompress_into_with_scratch(src, dst, &mut Scratch::new())
}

/// Decompress a Blosc 1.x buffer into `dst` reusing `scratch`, and return the decoded length.
///
/// Like [`decompress_into`], `dst.len()` is the decoded-size limit (with the working-memory
/// limit derived from it as by [`DecodeLimits::new`]). Reusing `scratch` across calls avoids
/// heap allocations in steady state across all sub-codecs (`blosclz`, `lz4`, `zlib`, `zstd`).
/// For explicit [`DecodeLimits`], use [`decompress_into_with`]; to allocate an owned `Vec<u8>`
/// while reusing `scratch`, use [`decompress_with_scratch`].
///
/// The contents of `dst` are unspecified after an error.
///
/// # Errors
///
/// As for [`decompress_with`].
///
/// ```
/// use blosc_decode::{Scratch, decompress_into_with_scratch};
/// let mut buf = vec![2u8, 1, 0x02, 1];
/// for v in [3u32, 3, 19] {
///     buf.extend_from_slice(&v.to_le_bytes());
/// }
/// buf.extend_from_slice(b"abc");
/// let mut out = [0u8; 8];
/// let mut scratch = Scratch::new();
/// let n = decompress_into_with_scratch(&buf, &mut out, &mut scratch)?;
/// assert_eq!(&out[..n], b"abc");
/// # Ok::<(), blosc_decode::Error>(())
/// ```
pub fn decompress_into_with_scratch(
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut Scratch,
) -> Result<usize, Error> {
    Chunk::open(src, DecodeLimits::new(dst.len()))?.decode_into(dst, scratch)
}

/// Decompress a Blosc 1.x buffer into `dst` under explicit [`DecodeLimits`], reusing `scratch`,
/// and return the decoded length.
///
/// Both `limits` and `dst.len()` are enforced before any payload is decompressed (returning
/// [`Error::DecodedLimitExceeded`] / [`Error::WorkingLimitExceeded`] for limit violations and
/// [`Error::OutputTooSmall`] if `dst` is shorter than the declared decoded size). Reusing
/// `scratch` across calls avoids heap allocations in steady state. When `dst.len()` itself is the
/// desired decoded limit, [`decompress_into_with_scratch`] is a shorter equivalent.
///
/// The contents of `dst` are unspecified after an error.
///
/// # Errors
///
/// As for [`Chunk::open`] and [`Chunk::decode_into`].
///
/// ```
/// use blosc_decode::{DecodeLimits, Scratch, decompress_into_with};
/// let mut buf = vec![2u8, 1, 0x02, 1];
/// for v in [3u32, 3, 19] {
///     buf.extend_from_slice(&v.to_le_bytes());
/// }
/// buf.extend_from_slice(b"abc");
/// let mut out = [0u8; 8];
/// let mut scratch = Scratch::new();
/// let n = decompress_into_with(&buf, &mut out, DecodeLimits::new(8), &mut scratch)?;
/// assert_eq!(&out[..n], b"abc");
/// # Ok::<(), blosc_decode::Error>(())
/// ```
pub fn decompress_into_with(
    src: &[u8],
    dst: &mut [u8],
    limits: DecodeLimits,
    scratch: &mut Scratch,
) -> Result<usize, Error> {
    Chunk::open(src, limits)?.decode_into(dst, scratch)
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

/// Decompress one sub-codec stream into exactly `dst`; `false` if it is malformed or does not
/// decode to exactly `dst.len()` bytes.
fn decompress_blosc_stream(
    compressor: Compressor,
    src: &[u8],
    dst: &mut [u8],
    #[allow(unused_variables)] codecs: &mut CodecScratch,
) -> bool {
    let written = match compressor {
        Compressor::BloscLz => decompress_blosclz(src, dst),
        Compressor::Lz4 => crate::lz4::decompress_into(src, dst).ok(),
        #[cfg(feature = "zlib")]
        Compressor::Zlib => inflate_zlib_into(src, dst, codecs),
        #[cfg(feature = "zstd")]
        Compressor::Zstd => zstd_into(src, dst, codecs).ok(),
        // `Header::parse` rejects sub-codecs whose feature is disabled.
        #[cfg(not(feature = "zlib"))]
        Compressor::Zlib => None,
        #[cfg(not(feature = "zstd"))]
        Compressor::Zstd => None,
    };
    written == Some(dst.len())
}

#[cfg(feature = "zlib")]
/// Decode a zlib stream into exactly `dst`, requiring the stream to end at `dst.len()` bytes.
fn inflate_zlib_into(src: &[u8], dst: &mut [u8], codecs: &mut CodecScratch) -> Option<usize> {
    if src.len() < 6 {
        return None;
    }
    let dec = codecs.zlib_decoder();
    let status = dec
        .decompress(src, dst, flate2::FlushDecompress::Finish)
        .ok()?;
    if matches!(status, flate2::Status::StreamEnd) && dec.total_in() == src.len() as u64 {
        usize::try_from(dec.total_out()).ok()
    } else {
        None
    }
}

#[cfg(feature = "zstd")]
/// Decode a single zstd frame into exactly `dst`; extra output beyond `dst.len()` is an error.
fn zstd_into(src: &[u8], dst: &mut [u8], codecs: &mut CodecScratch) -> Result<usize, &'static str> {
    use ruzstd::decoding::BlockDecodingStrategy;
    use ruzstd::io::Read;
    if src.len() < 4 {
        return Err("truncated zstd frame");
    }
    check_zstd_frame_header(src, dst.len())?;
    let had_zstd = codecs.zstd.is_some();
    let dec = codecs
        .zstd
        .get_or_insert_with(|| alloc::boxed::Box::new(ruzstd::decoding::FrameDecoder::new()));
    dec.set_max_window_size(zstd_window_cap(dst.len()) as u64);
    let mut cursor = src;
    if dec.reset(&mut cursor).is_err() {
        if !had_zstd {
            codecs.zstd = None;
        }
        return Err("invalid zstd frame header");
    }
    codecs.zstd_max_stream_len = codecs.zstd_max_stream_len.max(dst.len());
    let mut total = 0usize;
    loop {
        if !dec.is_finished() {
            dec.decode_blocks(&mut cursor, BlockDecodingStrategy::UptoBlocks(1))
                .map_err(|_| "corrupt zstd frame")?;
        }
        while dec.can_collect() > 0 {
            if total == dst.len() {
                return Err("frame decodes to more bytes than expected");
            }
            let n = dec
                .read(&mut dst[total..])
                .map_err(|_| "corrupt zstd frame")?;
            if n == 0 {
                return Err("corrupt zstd frame");
            }
            total += n;
        }
        if dec.is_finished() && dec.can_collect() == 0 {
            break;
        }
    }
    if !cursor.is_empty() {
        return Err("trailing bytes after zstd frame");
    }
    if let Some(stored) = dec.get_checksum_from_data()
        && dec.get_calculated_checksum() != Some(stored)
    {
        return Err("zstd content checksum mismatch");
    }
    Ok(total)
}

#[cfg(feature = "zstd")]
/// Validate the zstd frame header of a stream expected to decode to `expected` bytes.
///
/// Rejects skippable frames, frames whose declared content size differs from `expected`, and
/// frames whose window exceeds [`zstd_window_cap`]`(expected)`: the decoder reserves the
/// declared window up front, so an unchecked window lets a tiny stream force a large
/// allocation.
fn check_zstd_frame_header(src: &[u8], expected: usize) -> Result<(), &'static str> {
    const ZSTD_MAGIC: u32 = 0xFD2F_B528;
    let Some((&magic, rest)) = src.split_first_chunk::<4>() else {
        return Err("truncated zstd frame");
    };
    if u32::from_le_bytes(magic) != ZSTD_MAGIC {
        return Err("not a zstd frame (bad magic or skippable frame)");
    }
    let Some((&fhd, mut rest)) = rest.split_first() else {
        return Err("truncated zstd frame header");
    };
    let fcs_flag = fhd >> 6;
    let single_segment = (fhd & 0x20) != 0;
    if (fhd & 0x08) != 0 {
        return Err("zstd frame header reserved bit set");
    }
    let mut window: Option<u64> = None;
    if !single_segment {
        let Some((&wd, r)) = rest.split_first() else {
            return Err("truncated zstd window descriptor");
        };
        rest = r;
        let exponent = u32::from(wd >> 3);
        let base = 1u64 << (10 + exponent);
        window = Some(base + (base / 8) * u64::from(wd & 7));
    }
    let dict_len = [0usize, 1, 2, 4][usize::from(fhd & 3)];
    let Some(r) = rest.get(dict_len..) else {
        return Err("truncated zstd dictionary id");
    };
    rest = r;
    let fcs_len = match fcs_flag {
        0 if single_segment => 1,
        0 => 0,
        1 => 2,
        2 => 4,
        _ => 8,
    };
    if fcs_len > 0 {
        let Some(bytes) = rest.get(..fcs_len) else {
            return Err("truncated zstd frame content size");
        };
        let mut le = [0u8; 8];
        le[..fcs_len].copy_from_slice(bytes);
        let mut fcs = u64::from_le_bytes(le);
        if fcs_len == 2 {
            fcs += 256;
        }
        if fcs != expected as u64 {
            return Err("frame content size differs from the stream's decoded size");
        }
        if single_segment {
            window = Some(fcs);
        }
    }
    let window = window.unwrap_or(0);
    let cap = zstd_window_cap(expected) as u64;
    if window > cap {
        return Err("frame window exceeds the cap for the stream's decoded size");
    }
    Ok(())
}

/// Write a repeating 8-byte pattern into `out` (exact length).
#[inline(always)]
fn blosclz_fill_pat8(out: &mut [u8], pat8: u64) {
    let p = pat8.to_ne_bytes();
    let (chunks32, rem) = out.as_chunks_mut::<32>();
    for c in chunks32 {
        c[0..8].copy_from_slice(&p);
        c[8..16].copy_from_slice(&p);
        c[16..24].copy_from_slice(&p);
        c[24..32].copy_from_slice(&p);
    }
    let (chunks8, rem8) = rem.as_chunks_mut::<8>();
    for c in chunks8 {
        *c = p;
    }
    for (d, &s) in rem8.iter_mut().zip(p.iter()) {
        *d = s;
    }
}

/// Pure-Rust bounds-checked BloscLZ decoder (Blosc1 format).
/// Returns the number of bytes written, or `None` if the stream is malformed.
fn decompress_blosclz(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    let iend = src.len();
    let oend = dst.len();
    if iend == 0 {
        return Some(0);
    }
    // The top 3 bits of the very first byte in a BloscLZ/FastLZ stream carry the format
    // level; masking with 31 yields the initial literal run count (always < 32).
    let first_lit = (src[0] & 31) as usize + 1;
    if 1 + first_lit > iend || first_lit > oend {
        return None;
    }
    dst[..first_lit].copy_from_slice(&src[1..1 + first_lit]);
    let mut ip = 1 + first_lit;
    let mut op = first_lit;

    while ip < iend {
        let ctrl = src[ip];
        ip += 1;
        if ctrl < 32 {
            // Literal run: (ctrl + 1) bytes (1..=32)
            let lit_len = (ctrl as usize) + 1;
            if ip + 32 <= iend && op + 32 <= oend {
                if lit_len <= 16 {
                    dst[op..op + 16].copy_from_slice(&src[ip..ip + 16]);
                } else {
                    dst[op..op + 16].copy_from_slice(&src[ip..ip + 16]);
                    dst[op + 16..op + 32].copy_from_slice(&src[ip + 16..ip + 32]);
                }
                ip += lit_len;
                op += lit_len;
                continue;
            }
            if ip + lit_len > iend || lit_len > oend - op {
                return None;
            }
            dst[op..op + lit_len].copy_from_slice(&src[ip..ip + lit_len]);
            ip += lit_len;
            op += lit_len;
        } else {
            // Match copy
            let mut match_len = (ctrl >> 5) as usize;
            let mut ofs = ((ctrl & 31) as usize) << 8;
            if match_len == 7 {
                loop {
                    if ip >= iend {
                        return None;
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
            if ip >= iend {
                return None;
            }
            let ofs_lo = src[ip] as usize;
            ip += 1;
            ofs += ofs_lo;
            // BloscLZ extended 16-bit big-endian offset when low 13 bits are all ones (0x1FFF).
            if ofs == 0x1FFF {
                if ip + 2 > iend {
                    return None;
                }
                ofs += ((src[ip] as usize) << 8) | (src[ip + 1] as usize);
                ip += 2;
            }
            let dist = ofs + 1;
            if dist > op {
                // Invalid match distance: before the start of the output.
                return None;
            }
            if match_len > oend - op {
                return None;
            }

            // Fast inline path for common short matches with >= 16 bytes of output slack.
            if match_len <= 16 && op + 16 <= oend {
                if dist >= 16 {
                    let (left, right) = dst.split_at_mut(op);
                    let src_pos = op - dist;
                    right[..16].copy_from_slice(&left[src_pos..src_pos + 16]);
                    op += match_len;
                    continue;
                }
                if dist == 1 {
                    let p8 = u64::from(dst[op - 1]).wrapping_mul(0x0101_0101_0101_0101);
                    let p = p8.to_ne_bytes();
                    dst[op..op + 8].copy_from_slice(&p);
                    dst[op + 8..op + 16].copy_from_slice(&p);
                    op += match_len;
                    continue;
                }
                if dist == 2 {
                    let p2 = u64::from(u16::from_ne_bytes([dst[op - 2], dst[op - 1]]));
                    let p8 = p2.wrapping_mul(0x0001_0001_0001_0001);
                    let p = p8.to_ne_bytes();
                    dst[op..op + 8].copy_from_slice(&p);
                    dst[op + 8..op + 16].copy_from_slice(&p);
                    op += match_len;
                    continue;
                }
                if dist == 4 {
                    let p4 = u64::from(u32::from_ne_bytes([
                        dst[op - 4],
                        dst[op - 3],
                        dst[op - 2],
                        dst[op - 1],
                    ]));
                    let p8 = p4 | (p4 << 32);
                    let p = p8.to_ne_bytes();
                    dst[op..op + 8].copy_from_slice(&p);
                    dst[op + 8..op + 16].copy_from_slice(&p);
                    op += match_len;
                    continue;
                }
                if dist >= 8 {
                    let (left, right) = dst.split_at_mut(op);
                    let src_pos = op - dist;
                    right[..8].copy_from_slice(&left[src_pos..src_pos + 8]);
                    if match_len > 8 {
                        let (left, right) = dst.split_at_mut(op + 8);
                        right[..8].copy_from_slice(&left[src_pos + 8..src_pos + 16]);
                    }
                    op += match_len;
                    continue;
                }
            }

            if dist >= match_len {
                let (left, right) = dst.split_at_mut(op);
                let src_pos = op - dist;
                right[..match_len].copy_from_slice(&left[src_pos..src_pos + match_len]);
            } else if dist == 1 {
                let b = dst[op - 1];
                dst[op..op + match_len].fill(b);
            } else if dist == 2 {
                let p2 = u64::from(u16::from_ne_bytes([dst[op - 2], dst[op - 1]]));
                blosclz_fill_pat8(
                    &mut dst[op..op + match_len],
                    p2.wrapping_mul(0x0001_0001_0001_0001),
                );
            } else if dist == 4 {
                let p4 = u64::from(u32::from_ne_bytes([
                    dst[op - 4],
                    dst[op - 3],
                    dst[op - 2],
                    dst[op - 1],
                ]));
                blosclz_fill_pat8(&mut dst[op..op + match_len], p4 | (p4 << 32));
            } else if dist == 8 {
                let p8 = u64::from_ne_bytes([
                    dst[op - 8],
                    dst[op - 7],
                    dst[op - 6],
                    dst[op - 5],
                    dst[op - 4],
                    dst[op - 3],
                    dst[op - 2],
                    dst[op - 1],
                ]);
                blosclz_fill_pat8(&mut dst[op..op + match_len], p8);
            } else {
                let (left, right) = dst.split_at_mut(op);
                right[..dist].copy_from_slice(&left[op - dist..op]);
                let mut copied = dist;
                while copied < match_len {
                    let take = copied.min(match_len - copied);
                    let (left, right) = dst.split_at_mut(op + copied);
                    right[..take].copy_from_slice(&left[op..op + take]);
                    copied += take;
                }
            }
            op += match_len;
        }
    }
    Some(op)
}

#[cfg(test)]
mod tests;
