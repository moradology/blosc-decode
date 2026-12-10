//! Pure-Rust Blosc 1.x container decoder.
//!
//! Parses the 16-byte Blosc header and block offset table, decodes each block/stream with
//! `blosclz` (in-crate), `lz4` (vendored safe decoder), `zlib` (`flate2`/`zlib-rs`, feature
//! `zlib`) or `zstd` (`ruzstd`, feature `zstd`), and applies the header's `shuffle` or `bitshuffle` inverse filter.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::BloscError;
use crate::shuffle::{unbitshuffle_in_place_src, unbitshuffle_into, unshuffle_into};

/// Default cap on the decoded size of a single Blosc buffer: 128 MiB.
///
/// Header-declared sizes above the limit are rejected *before* any allocation happens.
pub const DEFAULT_MAX_DECODED_BYTES: usize = 128 * 1024 * 1024;

/// Default cap on the total working memory of [`decompress`]: 256 MiB.
///
/// Working memory is the decoded output plus filter scratch plus sub-codec workspace; see
/// [`DecodeLimits`].
pub const DEFAULT_MAX_WORKING_BYTES: usize = 256 * 1024 * 1024;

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
fn codec_workspace_bytes(codec: SubCodec, stream_len: usize) -> usize {
    match codec {
        SubCodec::Zlib => ZLIB_WORKSPACE_BYTES,
        SubCodec::Zstd => zstd_window_cap(stream_len)
            .saturating_mul(ZSTD_WINDOW_COPIES)
            .saturating_add(ZSTD_FIXED_WORKSPACE_BYTES),
        SubCodec::BloscLz | SubCodec::Lz4 => 0,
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
    /// Limits with the given decoded-size cap and a working-memory cap derived from it.
    ///
    /// The derived working cap is the largest working set any frame whose decoded size fits
    /// `max_decoded_bytes` can need (output + one full block of scratch + a zstd window for
    /// a single-stream block + fixed codec state), so it never rejects a frame that the decoded
    /// cap admits. Use [`Self::with_max_working_bytes`] for a tighter budget.
    pub fn new(max_decoded_bytes: usize) -> Self {
        let max_working_bytes = max_decoded_bytes
            .saturating_mul(2)
            .saturating_add(codec_workspace_bytes(SubCodec::Zstd, max_decoded_bytes))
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
    /// [`DEFAULT_MAX_DECODED_BYTES`] decoded, [`DEFAULT_MAX_WORKING_BYTES`] working.
    fn default() -> Self {
        Self {
            max_decoded_bytes: DEFAULT_MAX_DECODED_BYTES,
            max_working_bytes: DEFAULT_MAX_WORKING_BYTES,
        }
    }
}

/// Apply c-blosc's version policy (`blosc_run_decompression_with_context`): a non-empty buffer
/// must carry container format version 2, and a compressed (non-memcpy) buffer must carry
/// sub-codec format version 1 for a sub-codec this crate implements.
fn check_supported(version: u8, versionlz: u8, flags: u8, nbytes: usize) -> Result<(), BloscError> {
    if nbytes == 0 {
        // c-blosc returns before looking at versions for an empty buffer.
        return Ok(());
    }
    if version != BLOSC_VERSION_FORMAT {
        return Err(BloscError::Unsupported(format!(
            "blosc format version {version} (supported: {BLOSC_VERSION_FORMAT})"
        )));
    }
    if (flags & BLOSC_DODELTA) != 0 {
        // Blosc 1.x reserves bit 0x08 and c-blosc rejects it; reject consistently across
        // both full and block-level decoding rather than silently applying incompatible math.
        return Err(BloscError::Unsupported(
            "delta filter flag (0x08) in Blosc 1.x stream".into(),
        ));
    }
    if (flags & BLOSC_MEMCPYED) != 0 {
        return Ok(());
    }
    SubCodec::from_code(flags >> 5)?;
    if versionlz != BLOSC_CODEC_VERSION_FORMAT {
        return Err(BloscError::Unsupported(format!(
            "sub-codec format version {versionlz} (supported: {BLOSC_CODEC_VERSION_FORMAT})"
        )));
    }
    Ok(())
}

/// Sub-codec this crate can decode (the closed set `check_supported` admits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubCodec {
    BloscLz,
    Lz4,
    Zlib,
    Zstd,
}

impl SubCodec {
    /// Map the header's compressor code, rejecting codes (or feature-gated codecs) this build
    /// cannot decode with [`BloscError::Unsupported`].
    fn from_code(code: u8) -> Result<Self, BloscError> {
        match code {
            COMP_BLOSCLZ => Ok(Self::BloscLz),
            COMP_LZ4 => Ok(Self::Lz4),
            #[cfg(feature = "zlib")]
            COMP_ZLIB => Ok(Self::Zlib),
            #[cfg(not(feature = "zlib"))]
            COMP_ZLIB => Err(BloscError::Unsupported(
                "zlib sub-codec (crate built without the `zlib` feature)".into(),
            )),
            #[cfg(feature = "zstd")]
            COMP_ZSTD => Ok(Self::Zstd),
            #[cfg(not(feature = "zstd"))]
            COMP_ZSTD => Err(BloscError::Unsupported(
                "zstd sub-codec (crate built without the `zstd` feature)".into(),
            )),
            COMP_SNAPPY => Err(BloscError::Unsupported(
                "snappy sub-codec (supported: blosclz, lz4, zlib, zstd)".into(),
            )),
            other => Err(BloscError::Unsupported(format!(
                "unknown blosc sub-codec id {other}"
            ))),
        }
    }
}

/// The single shuffle filter a chunk applies (c-blosc never applies both).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Filter {
    None,
    ByteShuffle,
    BitShuffle,
}

impl Filter {
    /// c-blosc applies byte-shuffle when its flag is set and typesize > 1, otherwise
    /// bitshuffle when that flag is set.
    fn from_header(hdr: &BloscHeader) -> Self {
        if (hdr.flags & BLOSC_DOSHUFFLE) != 0 && hdr.typesize > 1 {
            Self::ByteShuffle
        } else if (hdr.flags & BLOSC_DOBITSHUFFLE) != 0 {
            Self::BitShuffle
        } else {
            Self::None
        }
    }
}

fn corrupt(detail: impl Into<String>) -> BloscError {
    BloscError::Corrupt(detail.into())
}

fn header_err(detail: impl Into<String>) -> BloscError {
    BloscError::InvalidHeader(detail.into())
}

const BLOSC_MIN_HEADER_LEN: usize = 16;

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

/// Parsed 16-byte Blosc 1.x header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BloscHeader {
    /// Blosc format version.
    pub version: u8,
    /// Version of the sub-codec's format.
    pub versionlz: u8,
    /// Raw flag byte (filter bits, memcpy/no-split bits, compressor code in bits 5..8).
    pub flags: u8,
    /// Element size in bytes (always >= 1).
    pub typesize: usize,
    /// Total decoded size in bytes.
    pub nbytes: usize,
    /// Decoded size of each block (the last block may be shorter).
    pub blocksize: usize,
    /// Total compressed size in bytes, including the header.
    pub cbytes: usize,
}

impl BloscHeader {
    /// Parse and sanity-check the 16-byte header at the start of `src`.
    ///
    /// Checks that the header is complete, `typesize != 0`, and `16 <= cbytes <= src.len()`.
    pub fn parse(src: &[u8]) -> Result<Self, BloscError> {
        let Some((hdr, _)) = src.split_first_chunk::<BLOSC_MIN_HEADER_LEN>() else {
            return Err(header_err(format!(
                "truncated blosc header ({} < 16 bytes)",
                src.len()
            )));
        };
        let version = hdr[0];
        let versionlz = hdr[1];
        let flags = hdr[2];
        let typesize = hdr[3] as usize;
        let nbytes = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let blocksize = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let cbytes = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;

        if typesize == 0 {
            return Err(header_err("blosc header has typesize 0"));
        }
        if cbytes < BLOSC_MIN_HEADER_LEN || cbytes > src.len() {
            return Err(header_err(format!(
                "blosc cbytes {cbytes} out of bounds for buffer of {} bytes",
                src.len()
            )));
        }

        Ok(Self {
            version,
            versionlz,
            flags,
            typesize,
            nbytes,
            blocksize,
            cbytes,
        })
    }

    /// Compressor code from bits 5..8 of `flags` (0 blosclz, 1 lz4/lz4hc, 2 snappy, 3 zlib, 4 zstd).
    pub fn compcode(&self) -> u8 {
        self.flags >> 5
    }
}

/// Reusable scratch buffers for [`BloscBlockDecoder::decode_block_into`], allocated lazily on
/// the first filtered block and reused across blocks without per-block heap churn.
#[derive(Debug, Default, Clone)]
pub struct BloscScratch {
    block_scratch: Vec<u8>,
}

impl BloscScratch {
    /// Bytes currently allocated for scratch (at most one decoded block,
    /// [`BloscBlockDecoder::max_block_len`], per decoder this scratch has been used with).
    pub fn allocated_bytes(&self) -> usize {
        self.block_scratch.capacity()
    }

    /// Grow the block scratch to at least `len` bytes, allocating exactly (no amortized
    /// doubling) so its capacity stays within the working-memory estimate.
    fn ensure_len(&mut self, len: usize) {
        let have = self.block_scratch.len();
        if have < len {
            self.block_scratch.reserve_exact(len - have);
            self.block_scratch.resize(len, 0);
        }
    }
}

/// Parsed, validated Blosc 1.x chunk handle capable of decoding arbitrary individual blocks
/// in place (for selective slice decoding and cache-friendly block-streaming).
#[derive(Debug, Clone)]
pub struct BloscBlockDecoder<'a> {
    src: &'a [u8],
    hdr: BloscHeader,
    nblocks: usize,
    bstarts_end: usize,
    /// Bytes of `src` that may be read: `hdr.cbytes` for a full open, `min(src.len(), cbytes)`
    /// for a prefix open. (`hdr.cbytes` itself is always the true compressed size.)
    available_len: usize,
    /// `None` for empty and memcpy'd chunks, which have no compressed streams.
    codec: Option<SubCodec>,
    filter: Filter,
    split: bool,
}

impl<'a> BloscBlockDecoder<'a> {
    /// Validate the header and block index of `src`.
    ///
    /// Fails with [`BloscError::SizeLimitExceeded`] if the header declares more than
    /// `max_decoded_bytes` decoded bytes. Equivalent to
    /// [`Self::open_with_limits`]`(src, `[`DecodeLimits::new`]`(max_decoded_bytes))`.
    pub fn open(src: &'a [u8], max_decoded_bytes: usize) -> Result<Self, BloscError> {
        Self::open_with_limits(src, DecodeLimits::new(max_decoded_bytes))
    }

    /// Validate the header and block index of `src` against `limits`.
    ///
    /// Fails with [`BloscError::SizeLimitExceeded`] if the header declares more decoded bytes
    /// than allowed, with [`BloscError::WorkingLimitExceeded`] if
    /// [`Self::working_bytes_estimate`] exceeds the working-memory cap, and with
    /// [`BloscError::Unsupported`] for format/sub-codec versions or sub-codecs c-blosc 1.x
    /// would not decode.
    pub fn open_with_limits(src: &'a [u8], limits: DecodeLimits) -> Result<Self, BloscError> {
        let dec = Self::open_unchecked_limits(src, limits.max_decoded_bytes)?;
        dec.check_working_limit(limits.max_working_bytes)?;
        Ok(dec)
    }

    fn check_working_limit(&self, limit: usize) -> Result<(), BloscError> {
        let required = self.working_bytes_estimate();
        if required > limit {
            return Err(BloscError::WorkingLimitExceeded { required, limit });
        }
        Ok(())
    }

    fn open_unchecked_limits(src: &'a [u8], max_decoded_bytes: usize) -> Result<Self, BloscError> {
        let hdr = BloscHeader::parse(src)?;
        if hdr.nbytes > max_decoded_bytes {
            return Err(BloscError::SizeLimitExceeded {
                declared: hdr.nbytes,
                limit: max_decoded_bytes,
            });
        }
        check_supported(hdr.version, hdr.versionlz, hdr.flags, hdr.nbytes)?;
        if hdr.nbytes == 0 || (hdr.flags & BLOSC_MEMCPYED) != 0 {
            if (hdr.flags & BLOSC_MEMCPYED) != 0 {
                let end = BLOSC_MIN_HEADER_LEN
                    .checked_add(hdr.nbytes)
                    .ok_or_else(|| corrupt("blosc memcpy length overflow"))?;
                if hdr.cbytes != end || end > src.len() {
                    return Err(corrupt(format!(
                        "inconsistent blosc memcpy payload (need cbytes={end}, got cbytes={}, src_len={})",
                        hdr.cbytes,
                        src.len()
                    )));
                }
            }
            return Ok(Self {
                src,
                hdr,
                nblocks: 0,
                available_len: hdr.cbytes,
                bstarts_end: BLOSC_MIN_HEADER_LEN,
                codec: None,
                filter: Filter::None,
                split: false,
            });
        }

        if hdr.blocksize == 0 {
            return Err(corrupt("blosc header has blocksize 0"));
        }

        let nblocks = hdr.nbytes.div_ceil(hdr.blocksize);
        let bstarts_end = BLOSC_MIN_HEADER_LEN
            .checked_add(
                nblocks
                    .checked_mul(4)
                    .ok_or_else(|| corrupt("nblocks overflow"))?,
            )
            .ok_or_else(|| corrupt("bstarts overflow"))?;
        if bstarts_end > hdr.cbytes {
            return Err(corrupt(format!(
                "truncated blosc block index (need {bstarts_end}, cbytes {})",
                hdr.cbytes
            )));
        }

        let codec = SubCodec::from_code(hdr.compcode())?;
        let filter = Filter::from_header(&hdr);
        let split = (hdr.flags & BLOSC_NON_SPLIT) == 0;

        Ok(Self {
            src,
            hdr,
            nblocks,
            bstarts_end,
            available_len: hdr.cbytes,
            codec: Some(codec),
            filter,
            split,
        })
    }

    /// Open a Blosc 1.x decoder on a compressed prefix `src` of a chunk whose full on-disk length
    /// is `full_cbytes`. Returns `Ok(None)` when the prefix is too short for the block offset
    /// table or the chunk uses memcpy/empty encoding (caller falls back to full fetch).
    ///
    /// Equivalent to [`Self::open_prefix_with_limits`] with [`DecodeLimits::new`].
    pub fn open_prefix(
        src: &'a [u8],
        full_cbytes: u64,
        max_decoded_bytes: usize,
    ) -> Result<Option<Self>, BloscError> {
        Self::open_prefix_with_limits(src, full_cbytes, DecodeLimits::new(max_decoded_bytes))
    }

    /// [`Self::open_prefix`] with explicit decoded-size and working-memory limits.
    ///
    /// Unsupported format or sub-codec versions are reported as [`BloscError::Unsupported`]
    /// (a full fetch would fail the same way).
    pub fn open_prefix_with_limits(
        src: &'a [u8],
        full_cbytes: u64,
        limits: DecodeLimits,
    ) -> Result<Option<Self>, BloscError> {
        let max_decoded_bytes = limits.max_decoded_bytes;
        let Some((hdr_bytes, _)) = src.split_first_chunk::<BLOSC_MIN_HEADER_LEN>() else {
            return Ok(None);
        };
        let version = hdr_bytes[0];
        let versionlz = hdr_bytes[1];
        let flags = hdr_bytes[2];
        let typesize = hdr_bytes[3] as usize;
        let nbytes =
            u32::from_le_bytes([hdr_bytes[4], hdr_bytes[5], hdr_bytes[6], hdr_bytes[7]]) as usize;
        let blocksize =
            u32::from_le_bytes([hdr_bytes[8], hdr_bytes[9], hdr_bytes[10], hdr_bytes[11]]) as usize;
        let cbytes =
            u32::from_le_bytes([hdr_bytes[12], hdr_bytes[13], hdr_bytes[14], hdr_bytes[15]])
                as usize;
        // Policy errors first, so a prefix open reports exactly what a full open would
        // (a fetch of the whole chunk would fail the same way).
        check_supported(version, versionlz, flags, nbytes)?;
        if typesize == 0 || cbytes < BLOSC_MIN_HEADER_LEN || (cbytes as u64) > full_cbytes {
            return Ok(None);
        }
        if nbytes > max_decoded_bytes {
            return Err(BloscError::SizeLimitExceeded {
                declared: nbytes,
                limit: max_decoded_bytes,
            });
        }
        if (flags & BLOSC_MEMCPYED) != 0 || nbytes == 0 || blocksize == 0 {
            return Ok(None);
        }
        let nblocks = nbytes.div_ceil(blocksize);
        let Some(bstarts_end) = nblocks
            .checked_mul(4)
            .and_then(|n| BLOSC_MIN_HEADER_LEN.checked_add(n))
        else {
            return Ok(None);
        };
        if bstarts_end > cbytes || bstarts_end > src.len() {
            return Ok(None);
        }
        let hdr = BloscHeader {
            version,
            versionlz,
            flags,
            typesize,
            nbytes,
            blocksize,
            cbytes,
        };
        let codec = SubCodec::from_code(hdr.compcode())?;
        let filter = Filter::from_header(&hdr);
        let split = (hdr.flags & BLOSC_NON_SPLIT) == 0;
        let dec = Self {
            src,
            hdr,
            nblocks,
            bstarts_end,
            available_len: src.len().min(cbytes),
            codec: Some(codec),
            filter,
            split,
        };
        dec.check_working_limit(limits.max_working_bytes)?;
        Ok(Some(dec))
    }

    /// Upper-bound estimate of the peak memory a whole-buffer decode of this chunk allocates:
    /// the decoded output ([`Self::nbytes`]), one block of filter scratch (when a shuffle filter
    /// is active) and the transient workspace of the sub-codec for the largest stream.
    ///
    /// Decoding block by block with [`Self::decode_block_into`] needs the same amount minus
    /// whatever output the caller does not allocate.
    pub fn working_bytes_estimate(&self) -> usize {
        let block = self.max_block_len();
        let scratch = if self.filter != Filter::None || self.has_split_blocks() {
            block
        } else {
            0
        };
        let codec = self
            .codec
            .map_or(0, |codec| codec_workspace_bytes(codec, block));
        self.hdr
            .nbytes
            .saturating_add(scratch)
            .saturating_add(codec)
    }

    /// Locate block `j` and return a cursor over its compressed streams, after checking that the
    /// block offset lies within `self.src[..self.available_len]`. Stream headers and payloads
    /// are validated as the cursor advances.
    ///
    /// This is the single parser of the block/stream envelope: both
    /// [`Self::validate_block_table`] / [`Self::block_in_prefix`] and
    /// [`Self::decode_block_into`] go through it.
    fn parse_block_streams(&self, j: usize) -> Result<BlockStreams<'a>, &'static str> {
        let bsize = self
            .checked_block_len(j)
            .ok_or("block index out of range")?;
        let off_pos = j
            .checked_mul(4)
            .and_then(|n| BLOSC_MIN_HEADER_LEN.checked_add(n))
            .ok_or("block offset position overflow")?;
        let src: &'a [u8] = &self.src[..self.available_len];
        let &off_bytes = src
            .get(off_pos..)
            .and_then(|s| s.first_chunk::<4>())
            .ok_or("truncated block offset")?;
        let bstart = i32::from_le_bytes(off_bytes);
        if bstart < 0 || (bstart as usize) < self.bstarts_end || (bstart as usize) > src.len() {
            return Err("block offset outside the compressed payload");
        }
        let is_split = self.is_split_block(bsize);
        if is_split && !bsize.is_multiple_of(self.hdr.typesize) {
            // c-blosc rejects this too: the streams would not cover the block.
            return Err("split block is not a multiple of typesize");
        }
        let nstreams = if is_split { self.hdr.typesize } else { 1 };
        Ok(BlockStreams {
            src,
            pos: bstart as usize,
            remaining: nstreams,
            bsize,
            nstreams,
            stream_uncomp: bsize / nstreams,
        })
    }

    /// Check block `j`'s offset and every stream envelope (cheap; touches no payload).
    fn check_block_envelope(&self, j: usize) -> Result<(), &'static str> {
        let mut streams = self.parse_block_streams(j)?;
        while streams.remaining > 0 {
            streams.next_stream()?;
        }
        Ok(())
    }

    /// Check the block offset table and every stream envelope (cheap; touches no payload).
    ///
    /// Run before allocating the whole output so a frame whose block table points outside the
    /// buffer is rejected without allocating `nbytes`.
    pub fn validate_block_table(&self) -> Result<(), BloscError> {
        for j in 0..self.nblocks {
            self.check_block_envelope(j)
                .map_err(|e| corrupt(format!("blosc block {j}: {e}")))?;
        }
        Ok(())
    }

    /// Whether any block of this chunk is split into several streams.
    fn has_split_blocks(&self) -> bool {
        self.nblocks > 0
            && self.is_split_block(self.hdr.blocksize)
            && self.hdr.nbytes >= self.hdr.blocksize
    }

    /// Whether block `j` of `bsize` bytes was split into `typesize` streams.
    fn is_split_block(&self, bsize: usize) -> bool {
        // Blosc 1.x splits a full block into `typesize` independent streams when the no-split
        // bit is clear; the trailing partial block (`bsize < hdr.blocksize`) is never split.
        self.split
            && self.hdr.typesize <= BLOSC_MAX_SPLITS
            && bsize / self.hdr.typesize >= BLOSC_MIN_BUFFERSIZE
            && bsize == self.hdr.blocksize
    }

    /// True if every compressed stream of block `j` lies completely within `self.src[..self.available_len]`.
    pub fn block_in_prefix(&self, j: usize) -> bool {
        self.check_block_envelope(j).is_ok()
    }

    /// The parsed Blosc header. `cbytes` is always the chunk's true compressed size, even when
    /// the decoder was opened on a shorter prefix (see [`Self::open_prefix`]).
    #[inline]
    pub fn header(&self) -> &BloscHeader {
        &self.hdr
    }

    #[inline]
    /// Total decoded size in bytes.
    pub fn nbytes(&self) -> usize {
        self.hdr.nbytes
    }

    #[inline]
    /// Nominal decoded block size from the header (use [`Self::max_block_len`] to size buffers).
    pub fn blocksize(&self) -> usize {
        self.hdr.blocksize
    }

    /// Maximum *actual* decoded length of any block in this chunk (`min(blocksize, nbytes)`).
    /// Always use this (never raw `blocksize()`) to size scratch buffers so a crafted header
    /// declaring `blocksize >> nbytes` cannot trigger an oversized allocation.
    #[inline]
    pub fn max_block_len(&self) -> usize {
        if self.nblocks == 0 {
            0
        } else {
            self.hdr.blocksize.min(self.hdr.nbytes)
        }
    }

    #[inline]
    /// Number of blocks (0 for empty or memcpy'd buffers).
    pub fn nblocks(&self) -> usize {
        self.nblocks
    }

    #[inline]
    /// Decoded length of block `j` (the last block may be short).
    ///
    /// Returns 0 for an out-of-range `j` (`j >= nblocks()`); use [`Self::checked_block_len`]
    /// to distinguish that case.
    pub fn block_len(&self, j: usize) -> usize {
        self.checked_block_len(j).unwrap_or(0)
    }

    #[inline]
    /// Decoded length of block `j` (the last block may be short), or `None` if
    /// `j >= nblocks()`.
    pub fn checked_block_len(&self, j: usize) -> Option<usize> {
        if j >= self.nblocks {
            None
        } else if j + 1 == self.nblocks {
            Some(self.hdr.nbytes - j * self.hdr.blocksize)
        } else {
            Some(self.hdr.blocksize)
        }
    }

    #[inline]
    /// The raw payload if the buffer is empty or stored uncompressed ("memcpy'd"), else `None`.
    pub fn memcpy_slice(&self) -> Option<&'a [u8]> {
        if self.hdr.nbytes == 0 {
            Some(&[])
        } else if (self.hdr.flags & BLOSC_MEMCPYED) != 0 {
            Some(&self.src[BLOSC_MIN_HEADER_LEN..BLOSC_MIN_HEADER_LEN + self.hdr.nbytes])
        } else {
            None
        }
    }

    /// Decode and unfilter block `j` directly into `&mut out_block[..bsize]` using in-place
    /// decompression and `unshuffle_into` / `unbitshuffle_into`.
    ///
    /// `out_block` is written only once the whole block has decoded: on `Err` its contents are
    /// untouched.
    pub fn decode_block_into(
        &self,
        j: usize,
        out_block: &mut [u8],
        scratch: &mut BloscScratch,
    ) -> Result<usize, BloscError> {
        let block_err = |e: &'static str| corrupt(format!("blosc block {j}: {e}"));
        let mut streams = self.parse_block_streams(j).map_err(block_err)?;
        let BlockStreams {
            bsize,
            nstreams,
            stream_uncomp,
            ..
        } = streams;
        if out_block.len() < bsize {
            return Err(corrupt(format!(
                "blosc block {j} output buffer too small (need {bsize}, have {})",
                out_block.len()
            )));
        }
        let Some(codec) = self.codec else {
            return Err(corrupt("chunk has no compressed blocks"));
        };
        let out_block = &mut out_block[..bsize];

        // A bitshuffle block whose element count is not a multiple of 8 was stored as-is.
        let filter = match self.filter {
            Filter::BitShuffle if !blosc_block_is_bitshuffled(bsize, self.hdr.typesize) => {
                Filter::None
            }
            f => f,
        };

        // Fast path: unsplit verbatim/zero filtered block — unshuffle/unbitshuffle directly from
        // the borrowed input slice into `out_block`, skipping `block_scratch` entirely.
        if filter != Filter::None && nstreams == 1 {
            match streams.clone().next_stream().map_err(block_err)? {
                StreamSlice::Verbatim(comp_slice) => {
                    if filter == Filter::ByteShuffle {
                        unshuffle_into(comp_slice, out_block, self.hdr.typesize);
                    } else {
                        // `block_scratch` is otherwise unused on this path, so it doubles as the
                        // bit-transpose buffer for non-standard element widths. Size it up front
                        // so `unbitshuffle_into` never grows it with amortized over-allocation.
                        if !matches!(self.hdr.typesize, 1 | 2 | 4 | 8 | 16) {
                            scratch.ensure_len(self.max_block_len());
                        }
                        unbitshuffle_into(
                            comp_slice,
                            out_block,
                            self.hdr.typesize,
                            &mut scratch.block_scratch,
                        );
                    }
                    return Ok(bsize);
                }
                StreamSlice::ZeroRun => {
                    // Filtering all zeros produces all zeros.
                    out_block.fill(0);
                    return Ok(bsize);
                }
                StreamSlice::Compressed(_) => {}
            }
        }

        // Decode into scratch whenever a filter follows or several streams could fail part-way,
        // so `out_block` is only written after the whole block succeeded.
        let staged = filter != Filter::None || nstreams > 1;
        let block_dst = if staged {
            scratch.ensure_len(self.max_block_len().max(bsize));
            &mut scratch.block_scratch[..bsize]
        } else {
            &mut *out_block
        };

        for stream_dst in block_dst.chunks_exact_mut(stream_uncomp) {
            match streams.next_stream().map_err(block_err)? {
                // Zero-run optimization: stream is all zero bytes.
                StreamSlice::ZeroRun => stream_dst.fill(0),
                // Stored verbatim because compression did not shrink it.
                StreamSlice::Verbatim(comp_slice) => stream_dst.copy_from_slice(comp_slice),
                StreamSlice::Compressed(comp_slice) => {
                    decompress_blosc_stream(codec, comp_slice, stream_dst, j)?;
                }
            }
        }

        match filter {
            Filter::None if staged => out_block.copy_from_slice(&scratch.block_scratch[..bsize]),
            Filter::None => {}
            Filter::ByteShuffle => unshuffle_into(
                &scratch.block_scratch[..bsize],
                out_block,
                self.hdr.typesize,
            ),
            // Reuses `block_scratch` as the transpose buffer: no second block-sized buffer.
            Filter::BitShuffle => unbitshuffle_in_place_src(
                &mut scratch.block_scratch[..bsize],
                out_block,
                self.hdr.typesize,
            ),
        }

        Ok(bsize)
    }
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

/// Cursor over the streams of one block (see [`BloscBlockDecoder::parse_block_streams`]).
#[derive(Debug, Clone)]
struct BlockStreams<'a> {
    /// The readable part of the chunk (`src[..available_len]`).
    src: &'a [u8],
    pos: usize,
    remaining: usize,
    bsize: usize,
    nstreams: usize,
    stream_uncomp: usize,
}

impl<'a> BlockStreams<'a> {
    fn next_stream(&mut self) -> Result<StreamSlice<'a>, &'static str> {
        debug_assert!(self.remaining > 0);
        self.remaining = self.remaining.saturating_sub(1);
        let &ct_bytes = self
            .src
            .get(self.pos..)
            .and_then(|s| s.first_chunk::<4>())
            .ok_or("truncated stream header")?;
        let ct =
            usize::try_from(i32::from_le_bytes(ct_bytes)).map_err(|_| "negative stream size")?;
        let start = self.pos + 4;
        let end = start
            .checked_add(ct)
            .filter(|&end| end <= self.src.len())
            .ok_or("truncated stream payload")?;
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

/// Decompress a Blosc 1.x buffer using [`DecodeLimits::default`]: at most
/// [`DEFAULT_MAX_DECODED_BYTES`] of output and [`DEFAULT_MAX_WORKING_BYTES`] of total working
/// memory.
///
/// # Errors
///
/// Returns a [`BloscError`] if the buffer is malformed, unsupported, or exceeds either limit.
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
/// # Ok::<(), blosc_decode::BloscError>(())
/// ```
pub fn decompress(src: &[u8]) -> Result<Vec<u8>, BloscError> {
    decompress_with_limits(src, DecodeLimits::default())
}

/// Decompress a Blosc 1.x buffer, rejecting (before allocating) any buffer whose header
/// declares more than `max_decoded_bytes` decoded bytes.
///
/// The working-memory cap is derived with [`DecodeLimits::new`]; use
/// [`decompress_with_limits`] to set it explicitly.
///
/// # Errors
///
/// Returns a [`BloscError`] if the buffer is malformed, unsupported, or over the limit.
pub fn decompress_with_limit(src: &[u8], max_decoded_bytes: usize) -> Result<Vec<u8>, BloscError> {
    decompress_with_limits(src, DecodeLimits::new(max_decoded_bytes))
}

/// Decompress a Blosc 1.x buffer under explicit decoded-size and working-memory limits.
///
/// Both limits, the version policy and the whole block-offset/stream-envelope table are
/// checked before the output buffer is allocated.
///
/// # Errors
///
/// Returns a [`BloscError`] if the buffer is malformed, unsupported, or exceeds either limit
/// ([`BloscError::SizeLimitExceeded`] / [`BloscError::WorkingLimitExceeded`]).
///
/// ```
/// use blosc_decode::{BloscError, DecodeLimits, decompress_with_limits};
/// let mut buf = vec![2u8, 1, 0x02, 1];
/// for v in [3u32, 3, 19] {
///     buf.extend_from_slice(&v.to_le_bytes());
/// }
/// buf.extend_from_slice(b"abc");
/// assert_eq!(decompress_with_limits(&buf, DecodeLimits::new(3))?, b"abc");
/// let tight = DecodeLimits::new(3).with_max_working_bytes(2);
/// assert!(matches!(
///     decompress_with_limits(&buf, tight),
///     Err(BloscError::WorkingLimitExceeded { required: 3, limit: 2 })
/// ));
/// # Ok::<(), BloscError>(())
/// ```
pub fn decompress_with_limits(src: &[u8], limits: DecodeLimits) -> Result<Vec<u8>, BloscError> {
    let dec = BloscBlockDecoder::open_with_limits(src, limits)?;
    if let Some(raw) = dec.memcpy_slice() {
        return Ok(raw.to_vec());
    }
    dec.validate_block_table()?;

    let mut out = vec![0u8; dec.nbytes()];
    let mut scratch = BloscScratch::default();

    for j in 0..dec.nblocks() {
        let dst_start = j * dec.blocksize();
        let bsize = dec.block_len(j);
        dec.decode_block_into(j, &mut out[dst_start..dst_start + bsize], &mut scratch)?;
    }

    Ok(out)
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

fn decompress_blosc_stream(
    codec: SubCodec,
    src: &[u8],
    dst: &mut [u8],
    block_index: usize,
) -> Result<(), BloscError> {
    let codec_error = |codec: &'static str, detail: String| BloscError::Codec { codec, detail };
    let written = match codec {
        SubCodec::BloscLz => return decompress_blosclz(src, dst, block_index),
        SubCodec::Lz4 => {
            crate::lz4::decompress_into(src, dst).map_err(|e| codec_error("lz4", e.to_string()))?
        }
        #[cfg(feature = "zlib")]
        SubCodec::Zlib => inflate_zlib_into(src, dst).map_err(|e| codec_error("zlib", e))?,
        #[cfg(feature = "zstd")]
        SubCodec::Zstd => zstd_into(src, dst).map_err(|e| codec_error("zstd", e))?,
        // `SubCodec::from_code` never yields these without their feature; stay defensive.
        #[cfg(not(feature = "zlib"))]
        SubCodec::Zlib => {
            return Err(BloscError::Unsupported(
                "zlib sub-codec (crate built without the `zlib` feature)".into(),
            ));
        }
        #[cfg(not(feature = "zstd"))]
        SubCodec::Zstd => {
            return Err(BloscError::Unsupported(
                "zstd sub-codec (crate built without the `zstd` feature)".into(),
            ));
        }
    };
    check_blosc_stream_size(written, dst.len(), block_index)
}

fn check_blosc_stream_size(
    written: usize,
    expected: usize,
    block_index: usize,
) -> Result<(), BloscError> {
    if written != expected {
        return Err(corrupt(format!(
            "block {block_index} stream decoded {written} bytes, expected {expected}"
        )));
    }
    Ok(())
}

#[cfg(feature = "zlib")]
/// Decode a zlib stream into exactly `dst`, requiring the stream to end at `dst.len()` bytes.
fn inflate_zlib_into(src: &[u8], dst: &mut [u8]) -> Result<usize, String> {
    if src.len() < 6 {
        return Err("truncated zlib stream".into());
    }
    let mut dec = flate2::Decompress::new(true);
    let status = dec
        .decompress(src, dst, flate2::FlushDecompress::Finish)
        .map_err(|e| e.to_string())?;
    if matches!(status, flate2::Status::StreamEnd) {
        Ok(usize::try_from(dec.total_out()).unwrap_or(usize::MAX))
    } else {
        Err("incomplete stream or output buffer too small".into())
    }
}

#[cfg(feature = "zstd")]
/// Decode a single zstd frame into exactly `dst`; extra output beyond `dst.len()` is an error.
fn zstd_into(src: &[u8], dst: &mut [u8]) -> Result<usize, String> {
    use ruzstd::io::Read;
    if src.len() < 4 {
        return Err("truncated zstd frame".into());
    }
    check_zstd_frame_header(src, dst.len())?;
    let mut dec = ruzstd::decoding::StreamingDecoder::new(src).map_err(|e| e.to_string())?;
    let mut total = 0usize;
    while total < dst.len() {
        let n = dec.read(&mut dst[total..]).map_err(|e| e.to_string())?;
        if n == 0 {
            return Ok(total);
        }
        total += n;
    }
    let mut extra = [0u8; 1];
    if dec.read(&mut extra).map_err(|e| e.to_string())? > 0 {
        return Err(format!("frame decodes to more than {} bytes", dst.len()));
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
fn check_zstd_frame_header(src: &[u8], expected: usize) -> Result<(), String> {
    const ZSTD_MAGIC: u32 = 0xFD2F_B528;
    let Some((&magic, rest)) = src.split_first_chunk::<4>() else {
        return Err("truncated zstd frame".into());
    };
    if u32::from_le_bytes(magic) != ZSTD_MAGIC {
        return Err("not a zstd frame (bad magic or skippable frame)".into());
    }
    let Some((&fhd, mut rest)) = rest.split_first() else {
        return Err("truncated zstd frame header".into());
    };
    let fcs_flag = fhd >> 6;
    let single_segment = (fhd & 0x20) != 0;
    if (fhd & 0x08) != 0 {
        return Err("zstd frame header reserved bit set".into());
    }
    let mut window: Option<u64> = None;
    if !single_segment {
        let Some((&wd, r)) = rest.split_first() else {
            return Err("truncated zstd window descriptor".into());
        };
        rest = r;
        let exponent = u32::from(wd >> 3);
        let base = 1u64 << (10 + exponent);
        window = Some(base + (base / 8) * u64::from(wd & 7));
    }
    let dict_len = [0usize, 1, 2, 4][usize::from(fhd & 3)];
    let Some(r) = rest.get(dict_len..) else {
        return Err("truncated zstd dictionary id".into());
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
            return Err("truncated zstd frame content size".into());
        };
        let mut le = [0u8; 8];
        le[..fcs_len].copy_from_slice(bytes);
        let mut fcs = u64::from_le_bytes(le);
        if fcs_len == 2 {
            fcs += 256;
        }
        if fcs != expected as u64 {
            return Err(format!(
                "frame declares {fcs} content bytes, expected {expected}"
            ));
        }
        if single_segment {
            window = Some(fcs);
        }
    }
    let window = window.unwrap_or(0);
    let cap = zstd_window_cap(expected) as u64;
    if window > cap {
        return Err(format!(
            "frame window {window} exceeds {cap} for a {expected}-byte stream"
        ));
    }
    Ok(())
}

/// Pure-Rust bounds-checked BloscLZ decoder (Blosc1 format).
fn decompress_blosclz(src: &[u8], dst: &mut [u8], block_index: usize) -> Result<(), BloscError> {
    let mut ip = 0usize;
    let mut op = 0usize;
    let mut first = true;
    while ip < src.len() {
        // The top 3 bits of the very first byte in a BloscLZ/FastLZ stream carry the format
        // level; masking with 31 yields the initial literal run count.
        let ctrl = if first {
            first = false;
            src[ip] & 31
        } else {
            src[ip]
        };
        ip += 1;
        if ctrl < 32 {
            // Literal run: (ctrl + 1) bytes
            let lit_len = (ctrl as usize) + 1;
            if ip + lit_len > src.len() {
                return Err(corrupt("blosclz truncated literal run"));
            }
            if lit_len > dst.len() - op {
                return Err(corrupt("blosclz literal run exceeds block size"));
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
                    if ip >= src.len() {
                        return Err(corrupt("blosclz truncated match length"));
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
                return Err(corrupt("blosclz truncated match offset"));
            }
            let ofs_lo = src[ip] as usize;
            ip += 1;
            ofs += ofs_lo;
            // BloscLZ extended 16-bit big-endian offset when low 13 bits are all ones (0x1FFF).
            if ofs == 0x1FFF {
                if ip + 2 > src.len() {
                    return Err(corrupt("blosclz truncated extended offset"));
                }
                ofs += ((src[ip] as usize) << 8) | (src[ip + 1] as usize);
                ip += 2;
            }
            let dist = ofs + 1;
            if dist > op {
                return Err(corrupt(format!(
                    "blosclz invalid match distance {dist} at output len {op}"
                )));
            }
            if match_len > dst.len() - op {
                return Err(corrupt("blosclz match exceeds block size"));
            }
            if dist >= match_len {
                dst.copy_within(op - dist..op - dist + match_len, op);
            } else if dist == 1 {
                let b = dst[op - 1];
                dst[op..op + match_len].fill(b);
            } else {
                dst.copy_within(op - dist..op, op);
                let mut copied = dist;
                while copied < match_len {
                    let take = copied.min(match_len - copied);
                    dst.copy_within(op..op + take, op + copied);
                    copied += take;
                }
            }
            op += match_len;
        }
    }
    check_blosc_stream_size(op, dst.len(), block_index)
}

#[cfg(test)]
mod tests;
