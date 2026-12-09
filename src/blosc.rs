//! Pure-Rust Blosc 1.x container decoder.
//!
//! Parses the 16-byte Blosc header and block offset table, decodes each block/stream with
//! `blosclz` (in-crate), `lz4` (vendored safe decoder), `zlib` (`flate2`/`zlib-rs`) or `zstd`
//! (`ruzstd`), and applies the header's `shuffle` or `bitshuffle` inverse filter.

use crate::BloscError;
use crate::shuffle::{unbitshuffle_into, unshuffle_into};

/// Default cap on the decoded size of a single Blosc buffer: 128 MiB.
///
/// Header-declared sizes above the limit are rejected *before* any allocation happens.
pub const DEFAULT_MAX_DECODED_BYTES: usize = 128 * 1024 * 1024;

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
#[derive(Default)]
pub struct BloscScratch {
    block_scratch: Vec<u8>,
    bit_scratch: Vec<u8>,
}

/// Parsed, validated Blosc 1.x chunk handle capable of decoding arbitrary individual blocks
/// in place (for selective slice decoding and cache-friendly block-streaming).
pub struct BloscBlockDecoder<'a> {
    src: &'a [u8],
    hdr: BloscHeader,
    nblocks: usize,
    bstarts_end: usize,
    compcode: u8,
    do_shuffle: bool,
    do_bitshuffle: bool,
    split: bool,
}

impl<'a> BloscBlockDecoder<'a> {
    /// Validate the header and block index of `src`.
    ///
    /// Fails with [`BloscError::SizeLimitExceeded`] if the header declares more than
    /// `max_decoded_bytes` decoded bytes.
    pub fn open(src: &'a [u8], max_decoded_bytes: usize) -> Result<Self, BloscError> {
        let hdr = BloscHeader::parse(src)?;
        if hdr.nbytes > max_decoded_bytes {
            return Err(BloscError::SizeLimitExceeded {
                declared: hdr.nbytes,
                limit: max_decoded_bytes,
            });
        }
        if (hdr.flags & BLOSC_DODELTA) != 0 {
            // Blosc 1.x reserves bit 0x08 and c-blosc rejects it; reject consistently across
            // both full and block-level decoding rather than silently applying incompatible math.
            return Err(BloscError::Unsupported(
                "delta filter flag (0x08) in Blosc 1.x stream".into(),
            ));
        }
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
                bstarts_end: BLOSC_MIN_HEADER_LEN,
                compcode: hdr.compcode(),
                do_shuffle: false,
                do_bitshuffle: false,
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

        let compcode = hdr.compcode();
        // c-blosc applies one filter: byte-shuffle when its flag is set and typesize > 1,
        // otherwise bitshuffle when that flag is set.
        let do_shuffle = (hdr.flags & BLOSC_DOSHUFFLE) != 0 && hdr.typesize > 1;
        let do_bitshuffle = !do_shuffle && (hdr.flags & BLOSC_DOBITSHUFFLE) != 0;
        let split = (hdr.flags & BLOSC_NON_SPLIT) == 0;

        Ok(Self {
            src,
            hdr,
            nblocks,
            bstarts_end,
            compcode,
            do_shuffle,
            do_bitshuffle,
            split,
        })
    }

    /// Open a Blosc 1.x decoder on a compressed prefix `src` of a chunk whose full on-disk length
    /// is `full_cbytes`. Returns `Ok(None)` when the prefix is too short for the block offset
    /// table or the chunk uses delta/memcpy/empty encoding (caller falls back to full fetch).
    pub fn open_prefix(
        src: &'a [u8],
        full_cbytes: u64,
        max_decoded_bytes: usize,
    ) -> Result<Option<Self>, BloscError> {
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
        if typesize == 0 || cbytes < BLOSC_MIN_HEADER_LEN || (cbytes as u64) > full_cbytes {
            return Ok(None);
        }
        if nbytes > max_decoded_bytes {
            return Err(BloscError::SizeLimitExceeded {
                declared: nbytes,
                limit: max_decoded_bytes,
            });
        }
        if (flags & BLOSC_DODELTA) != 0
            || (flags & BLOSC_MEMCPYED) != 0
            || nbytes == 0
            || blocksize == 0
        {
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
            cbytes: src.len().min(cbytes),
        };
        let compcode = hdr.compcode();
        let do_shuffle = (hdr.flags & BLOSC_DOSHUFFLE) != 0 && hdr.typesize > 1;
        let do_bitshuffle = !do_shuffle && (hdr.flags & BLOSC_DOBITSHUFFLE) != 0;
        let split = (hdr.flags & BLOSC_NON_SPLIT) == 0;
        Ok(Some(Self {
            src,
            hdr,
            nblocks,
            bstarts_end,
            compcode,
            do_shuffle,
            do_bitshuffle,
            split,
        }))
    }

    /// True if every compressed stream of block `j` lies completely within `self.src[..self.hdr.cbytes]`.
    pub fn block_in_prefix(&self, j: usize) -> bool {
        if j >= self.nblocks {
            return false;
        }
        let Some(off_pos) = j
            .checked_mul(4)
            .and_then(|n| BLOSC_MIN_HEADER_LEN.checked_add(n))
        else {
            return false;
        };
        let Some(&off_bytes) = self
            .src
            .get(off_pos..self.hdr.cbytes)
            .and_then(|s| s.first_chunk::<4>())
        else {
            return false;
        };
        let bstart = i32::from_le_bytes(off_bytes);
        if bstart < 0 || (bstart as usize) < self.bstarts_end || (bstart as usize) > self.hdr.cbytes
        {
            return false;
        }
        let bsize = self.block_len(j);
        let is_split_block = self.split
            && self.hdr.typesize <= BLOSC_MAX_SPLITS
            && bsize / self.hdr.typesize >= BLOSC_MIN_BUFFERSIZE
            && bsize == self.hdr.blocksize;
        if is_split_block && !bsize.is_multiple_of(self.hdr.typesize) {
            return false;
        }
        let nstreams = if is_split_block { self.hdr.typesize } else { 1 };
        let mut pos = bstart as usize;
        for _ in 0..nstreams {
            let Some(&ct_bytes) = self
                .src
                .get(pos..self.hdr.cbytes)
                .and_then(|s| s.first_chunk::<4>())
            else {
                return false;
            };
            let ct = i32::from_le_bytes(ct_bytes);
            if ct < 0 {
                return false;
            }
            let Some(next) = pos.checked_add(4).and_then(|p| p.checked_add(ct as usize)) else {
                return false;
            };
            if next > self.hdr.cbytes {
                return false;
            }
            pos = next;
        }
        true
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
    /// Decoded length of block `j` (the last block may be short). `j` must be `< nblocks()`.
    pub fn block_len(&self, j: usize) -> usize {
        if j + 1 == self.nblocks {
            self.hdr.nbytes - j * self.hdr.blocksize
        } else {
            self.hdr.blocksize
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
    pub fn decode_block_into(
        &self,
        j: usize,
        out_block: &mut [u8],
        scratch: &mut BloscScratch,
    ) -> Result<usize, BloscError> {
        if j >= self.nblocks {
            return Err(corrupt(format!(
                "blosc block index {j} out of range (nblocks {})",
                self.nblocks
            )));
        }
        let bsize = self.block_len(j);
        if out_block.len() < bsize {
            return Err(corrupt(format!(
                "blosc block {j} output buffer too small (need {bsize}, have {})",
                out_block.len()
            )));
        }
        let off_pos = BLOSC_MIN_HEADER_LEN
            .checked_add(
                j.checked_mul(4)
                    .ok_or_else(|| corrupt("block offset overflow"))?,
            )
            .ok_or_else(|| corrupt("block offset overflow"))?;
        let Some(&off_bytes) = self
            .src
            .get(off_pos..self.hdr.cbytes)
            .and_then(|s| s.first_chunk::<4>())
        else {
            return Err(corrupt(format!("truncated blosc block {j} offset")));
        };
        let bstart = i32::from_le_bytes(off_bytes);
        if bstart < 0 || (bstart as usize) < self.bstarts_end || (bstart as usize) > self.hdr.cbytes
        {
            return Err(corrupt(format!("invalid blosc block {j} offset {bstart}")));
        }
        let out_block = &mut out_block[..bsize];

        let mut pos = bstart as usize;

        // Blosc 1.x splits a full block into `typesize` independent streams when the no-split
        // bit is clear; the trailing partial block (`bsize < hdr.blocksize`) is never split.
        let is_split_block = self.split
            && self.hdr.typesize <= BLOSC_MAX_SPLITS
            && bsize / self.hdr.typesize >= BLOSC_MIN_BUFFERSIZE
            && bsize == self.hdr.blocksize;
        if is_split_block && !bsize.is_multiple_of(self.hdr.typesize) {
            // c-blosc rejects this too: the streams would not cover the block.
            return Err(corrupt(format!(
                "split block {j} of {bsize} bytes is not a multiple of typesize {}",
                self.hdr.typesize
            )));
        }
        let nstreams = if is_split_block { self.hdr.typesize } else { 1 };
        let stream_uncomp = bsize / nstreams;

        // A bitshuffle block whose element count is not a multiple of 8 was stored as-is.
        let filter_block = self.do_shuffle
            || (self.do_bitshuffle && blosc_block_is_bitshuffled(bsize, self.hdr.typesize));

        // Fast path: unsplit verbatim filtered block — unshuffle/unbitshuffle directly from the
        // borrowed input slice into `out_block`, skipping `block_scratch` entirely.
        if filter_block && nstreams == 1 {
            let Some(&ct_bytes) = self
                .src
                .get(pos..self.hdr.cbytes)
                .and_then(|s| s.first_chunk::<4>())
            else {
                return Err(corrupt(format!("truncated stream header in block {j}")));
            };
            let ctbytes_raw = i32::from_le_bytes(ct_bytes);
            if ctbytes_raw < 0 {
                return Err(corrupt(format!(
                    "negative stream cbytes {ctbytes_raw} in block {j}"
                )));
            }
            let ctbytes = ctbytes_raw as usize;
            if ctbytes == bsize {
                pos += 4;
                if pos + ctbytes > self.hdr.cbytes {
                    return Err(corrupt(format!(
                        "truncated stream payload in block {j} (need {ctbytes})"
                    )));
                }
                let comp_slice = &self.src[pos..pos + ctbytes];
                if self.do_shuffle {
                    unshuffle_into(comp_slice, out_block, self.hdr.typesize);
                } else {
                    unbitshuffle_into(
                        comp_slice,
                        out_block,
                        self.hdr.typesize,
                        &mut scratch.bit_scratch,
                    );
                }
                return Ok(bsize);
            }
            if ctbytes == 0 {
                // Zero-run optimization: filtering all zeros produces all zeros.
                out_block.fill(0);
                return Ok(bsize);
            }
        }

        let block_dst = if filter_block {
            if scratch.block_scratch.len() < bsize {
                scratch
                    .block_scratch
                    .resize(self.hdr.blocksize.min(self.hdr.nbytes).max(bsize), 0);
            }
            &mut scratch.block_scratch[..bsize]
        } else {
            &mut *out_block
        };

        for stream_dst in block_dst.chunks_exact_mut(stream_uncomp) {
            let Some(&ct_bytes) = self
                .src
                .get(pos..self.hdr.cbytes)
                .and_then(|s| s.first_chunk::<4>())
            else {
                return Err(corrupt(format!("truncated stream header in block {j}")));
            };
            let ctbytes_raw = i32::from_le_bytes(ct_bytes);
            pos += 4;
            if ctbytes_raw < 0 {
                return Err(corrupt(format!(
                    "negative stream cbytes {ctbytes_raw} in block {j}"
                )));
            }
            let ctbytes = ctbytes_raw as usize;
            if ctbytes == 0 {
                // Zero-run optimization: stream is all zero bytes.
                stream_dst.fill(0);
                continue;
            }
            if pos + ctbytes > self.hdr.cbytes {
                return Err(corrupt(format!(
                    "truncated stream payload in block {j} (need {ctbytes})"
                )));
            }
            let comp_slice = &self.src[pos..pos + ctbytes];
            pos += ctbytes;

            if ctbytes == stream_uncomp {
                // Uncompressed stream (stored verbatim because compression did not shrink it).
                stream_dst.copy_from_slice(comp_slice);
            } else {
                decompress_blosc_stream(self.compcode, comp_slice, stream_dst, j)?;
            }
        }

        // Apply inverse filter(s) to the decoded block.
        if filter_block {
            let block_src = &scratch.block_scratch[..bsize];
            if self.do_shuffle {
                unshuffle_into(block_src, out_block, self.hdr.typesize);
            } else {
                unbitshuffle_into(
                    block_src,
                    out_block,
                    self.hdr.typesize,
                    &mut scratch.bit_scratch,
                );
            }
        }

        Ok(bsize)
    }
}

/// Decompress a Blosc 1.x buffer using [`DEFAULT_MAX_DECODED_BYTES`] as the output cap.
///
/// # Errors
///
/// Returns a [`BloscError`] if the buffer is malformed, unsupported, or declares more than the
/// default limit of decoded bytes.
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
    decompress_with_limit(src, DEFAULT_MAX_DECODED_BYTES)
}

/// Decompress a Blosc 1.x buffer, rejecting (before allocating) any buffer whose header
/// declares more than `max_decoded_bytes` decoded bytes.
///
/// # Errors
///
/// Returns a [`BloscError`] if the buffer is malformed, unsupported, or over the limit.
pub fn decompress_with_limit(src: &[u8], max_decoded_bytes: usize) -> Result<Vec<u8>, BloscError> {
    let dec = BloscBlockDecoder::open(src, max_decoded_bytes)?;
    if let Some(raw) = dec.memcpy_slice() {
        return Ok(raw.to_vec());
    }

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
    compcode: u8,
    src: &[u8],
    dst: &mut [u8],
    block_index: usize,
) -> Result<(), BloscError> {
    let codec_error = |codec: &'static str, detail: String| BloscError::Codec { codec, detail };
    let written = match compcode {
        COMP_BLOSCLZ => return decompress_blosclz(src, dst, block_index),
        COMP_LZ4 => {
            crate::lz4::decompress_into(src, dst).map_err(|e| codec_error("lz4", e.to_string()))?
        }
        COMP_ZLIB => inflate_zlib_into(src, dst).map_err(|e| codec_error("zlib", e))?,
        COMP_ZSTD => zstd_into(src, dst).map_err(|e| codec_error("zstd", e))?,
        COMP_SNAPPY => {
            return Err(BloscError::Unsupported(
                "snappy sub-codec (supported: blosclz, lz4, zlib, zstd)".into(),
            ));
        }
        other => {
            return Err(BloscError::Unsupported(format!(
                "unknown blosc sub-codec id {other}"
            )));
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

/// Decode a single zstd frame into exactly `dst`; extra output beyond `dst.len()` is an error.
fn zstd_into(src: &[u8], dst: &mut [u8]) -> Result<usize, String> {
    use std::io::Read;
    if src.len() < 4 {
        return Err("truncated zstd frame".into());
    }
    let magic = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    if magic != 0xFD2F_B528 && (magic & 0xFFFF_FFF0) != 0x184D_2A50 {
        return Err("corrupt zstd frame header".into());
    }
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
