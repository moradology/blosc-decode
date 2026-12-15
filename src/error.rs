//! Error types for Blosc decoding.
//!
//! Every type here is `Copy` and allocation-free: match on the variants rather than on
//! [`Display`](core::fmt::Display) output.

use core::fmt;

use crate::Compressor;

/// Errors returned while decoding a Blosc buffer or applying a shuffle filter.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Error {
    /// The 16-byte header is truncated or self-inconsistent, or the buffer is shorter than the
    /// header says.
    InvalidHeader(HeaderError),

    /// The buffer is well-formed but uses something this decoder does not implement.
    Unsupported(Unsupported),

    /// The block-offset table or a stream envelope is malformed.
    Corrupt {
        /// Index of the offending block, when the problem is local to one block.
        block: Option<usize>,
        /// What is wrong.
        reason: &'static str,
    },

    /// A sub-codec stream of `block` failed to decode, or decoded to the wrong length.
    Codec {
        /// The sub-codec that failed.
        compressor: Compressor,
        /// Index of the block the stream belongs to.
        block: usize,
        /// Why the sub-codec rejected the stream.
        reason: &'static str,
    },

    /// Block `block` lies (partly) beyond the bytes of a prefix opened with
    /// [`Chunk::open_prefix`](crate::Chunk::open_prefix). Fetching more of the chunk fixes it.
    OutOfPrefix {
        /// Index of the block that could not be read.
        block: usize,
        /// Bytes of the chunk that were available.
        available: usize,
    },

    /// The header declares more decoded bytes than the limit allows.
    DecodedLimitExceeded {
        /// Decoded size declared by the header (`nbytes`).
        declared: usize,
        /// The limit that was in force.
        limit: usize,
    },

    /// The estimated total working memory (output + filter scratch + sub-codec workspace)
    /// exceeds the limit (see [`DecodeLimits`](crate::DecodeLimits)).
    WorkingLimitExceeded {
        /// Estimated peak working memory for this buffer.
        required: usize,
        /// The limit that was in force.
        limit: usize,
    },

    /// A block index passed to [`Chunk`](crate::Chunk) is not below `nblocks`.
    BlockOutOfRange {
        /// The index that was passed.
        index: usize,
        /// Number of blocks in the chunk.
        nblocks: usize,
    },

    /// A caller-supplied output buffer is shorter than the data to be written.
    OutputTooSmall {
        /// Bytes required.
        needed: usize,
        /// Bytes provided.
        got: usize,
    },

    /// A caller-supplied scratch buffer is shorter than required (used by
    /// [`shuffle::unbitshuffle_into`](crate::shuffle::unbitshuffle_into)).
    ScratchTooSmall {
        /// Bytes required.
        needed: usize,
        /// Bytes provided.
        got: usize,
    },

    /// A standalone raw LZ4 block decode via [`lz4::decompress_into`](crate::lz4::decompress_into)
    /// failed.
    Lz4(crate::lz4::Error),

    /// A caller-supplied argument is invalid (used by the [`shuffle`](crate::shuffle) helpers).
    InvalidArgument(&'static str),
}

/// Why a Blosc header was rejected (see [`Error::InvalidHeader`]).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeaderError {
    /// Fewer than 16 bytes are available for the header.
    Truncated {
        /// Bytes available.
        len: usize,
    },
    /// The element size (`typesize`) is zero.
    ZeroTypesize,
    /// The block size is zero although the buffer holds compressed data.
    ZeroBlocksize,
    /// The compressed size (`cbytes`) is smaller than the 16-byte header itself.
    CbytesTooSmall {
        /// Compressed size declared by the header.
        cbytes: usize,
    },
    /// The compressed size (`cbytes`) is larger than the bytes available for the chunk.
    CbytesOutOfBounds {
        /// Compressed size declared by the header.
        cbytes: usize,
        /// Bytes available for the chunk (`src.len()` for [`Chunk::open`](crate::Chunk::open),
        /// `stored_len` for [`Chunk::open_prefix`](crate::Chunk::open_prefix)).
        available: usize,
    },
    /// A stored (memcpy'd) buffer whose `cbytes` is not `16 + nbytes`.
    StoredSizeMismatch {
        /// Decoded size declared by the header.
        nbytes: usize,
        /// Compressed size declared by the header.
        cbytes: usize,
    },
    /// The block-offset table (4 bytes per block) does not fit in `cbytes`.
    BlockTable,
}

/// A feature of the Blosc format that this decoder does not implement (see
/// [`Error::Unsupported`]).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Unsupported {
    /// Container format version other than 2 (c-blosc 1.x `BLOSC_VERSION_FORMAT`).
    FormatVersion(u8),
    /// Sub-codec format version other than 1.
    CodecVersion(u8),
    /// The `snappy` sub-codec.
    Snappy,
    /// The reserved delta-filter flag (`0x08`), which c-blosc 1.x also rejects.
    DeltaFilter,
    /// A sub-codec whose Cargo feature is disabled in this build.
    CodecDisabled(Compressor),
    /// A compressor code (bits 5..8 of the flags byte) with no known sub-codec.
    UnknownCompressor(u8),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidHeader(_) => f.write_str("invalid blosc header"),
            Self::Unsupported(_) => f.write_str("unsupported blosc feature"),
            Self::Corrupt {
                block: Some(block),
                reason,
            } => write!(f, "corrupt blosc block {block}: {reason}"),
            Self::Corrupt {
                block: None,
                reason,
            } => write!(f, "corrupt blosc data: {reason}"),
            Self::Codec {
                compressor,
                block,
                reason,
            } => {
                write!(
                    f,
                    "{compressor} stream of blosc block {block} failed to decode: {reason}"
                )
            }
            Self::OutOfPrefix { block, available } => write!(
                f,
                "blosc block {block} extends past the {available} bytes of the prefix"
            ),
            Self::DecodedLimitExceeded { declared, limit } => write!(
                f,
                "blosc header declares {declared} decoded bytes, exceeding the limit of {limit}"
            ),
            Self::WorkingLimitExceeded { required, limit } => write!(
                f,
                "blosc decode needs ~{required} bytes of working memory, exceeding the limit of {limit}"
            ),
            Self::BlockOutOfRange { index, nblocks } => write!(
                f,
                "blosc block index {index} out of range for {nblocks} blocks"
            ),
            Self::OutputTooSmall { needed, got } => write!(
                f,
                "output buffer too small (need {needed} bytes, got {got})"
            ),
            Self::ScratchTooSmall { needed, got } => write!(
                f,
                "scratch buffer too small (need {needed} bytes, got {got})"
            ),
            Self::Lz4(_) => f.write_str("raw lz4 decode failed"),
            Self::InvalidArgument(what) => write!(f, "invalid argument: {what}"),
        }
    }
}

impl fmt::Display for HeaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Truncated { len } => write!(f, "truncated header ({len} < 16 bytes)"),
            Self::ZeroTypesize => f.write_str("typesize is 0"),
            Self::ZeroBlocksize => f.write_str("blocksize is 0"),
            Self::CbytesTooSmall { cbytes } => {
                write!(f, "cbytes {cbytes} is smaller than the 16-byte header")
            }
            Self::CbytesOutOfBounds { cbytes, available } => write!(
                f,
                "cbytes {cbytes} out of bounds ({available} bytes available)"
            ),
            Self::StoredSizeMismatch { nbytes, cbytes } => write!(
                f,
                "stored buffer of {nbytes} bytes needs cbytes {}, got {cbytes}",
                nbytes.saturating_add(16)
            ),
            Self::BlockTable => f.write_str("block-offset table does not fit in cbytes"),
        }
    }
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::FormatVersion(v) => write!(f, "blosc format version {v} (supported: 2)"),
            Self::CodecVersion(v) => write!(f, "sub-codec format version {v} (supported: 1)"),
            Self::Snappy => f.write_str("snappy sub-codec"),
            Self::DeltaFilter => f.write_str("delta filter flag (0x08) in a Blosc 1.x buffer"),
            Self::CodecDisabled(c) => {
                write!(f, "{c} sub-codec (crate built without the `{c}` feature)")
            }
            Self::UnknownCompressor(code) => write!(f, "unknown sub-codec id {code}"),
        }
    }
}

impl core::error::Error for Error {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::InvalidHeader(e) => Some(e),
            Self::Unsupported(e) => Some(e),
            Self::Lz4(e) => Some(e),
            _ => None,
        }
    }
}

impl core::error::Error for HeaderError {}
impl core::error::Error for Unsupported {}

impl From<HeaderError> for Error {
    fn from(e: HeaderError) -> Self {
        Self::InvalidHeader(e)
    }
}

impl From<Unsupported> for Error {
    fn from(e: Unsupported) -> Self {
        Self::Unsupported(e)
    }
}

impl From<crate::lz4::Error> for Error {
    fn from(e: crate::lz4::Error) -> Self {
        Self::Lz4(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lz4;
    use alloc::string::ToString;
    use core::error::Error as _;

    #[test]
    fn wrapped_errors_expose_their_source() {
        let header = HeaderError::Truncated { len: 7 };
        let unsupported = Unsupported::FormatVersion(3);
        let malformed = lz4::Error::Malformed;

        assert_eq!(
            Error::InvalidHeader(header)
                .source()
                .unwrap()
                .downcast_ref::<HeaderError>(),
            Some(&header)
        );
        assert_eq!(
            Error::Unsupported(unsupported)
                .source()
                .unwrap()
                .downcast_ref::<Unsupported>(),
            Some(&unsupported)
        );
        assert_eq!(
            Error::Lz4(malformed)
                .source()
                .unwrap()
                .downcast_ref::<lz4::Error>(),
            Some(&malformed)
        );
    }

    #[test]
    fn leaf_errors_have_no_source() {
        for error in [
            Error::Corrupt {
                block: None,
                reason: "bad offset",
            },
            Error::Codec {
                compressor: Compressor::Lz4,
                block: 0,
                reason: "bad stream",
            },
            Error::OutOfPrefix {
                block: 1,
                available: 16,
            },
            Error::DecodedLimitExceeded {
                declared: 2,
                limit: 1,
            },
            Error::WorkingLimitExceeded {
                required: 2,
                limit: 1,
            },
            Error::BlockOutOfRange {
                index: 1,
                nblocks: 1,
            },
            Error::OutputTooSmall { needed: 2, got: 1 },
            Error::ScratchTooSmall { needed: 2, got: 1 },
            Error::InvalidArgument("bad size"),
        ] {
            assert!(error.source().is_none(), "{error:?}");
        }
    }

    #[test]
    fn display_keeps_context_separate_from_source() {
        for (error, context, cause) in [
            (
                Error::InvalidHeader(HeaderError::ZeroTypesize),
                "invalid blosc header",
                "typesize is 0",
            ),
            (
                Error::Unsupported(Unsupported::Snappy),
                "unsupported blosc feature",
                "snappy sub-codec",
            ),
            (
                Error::Lz4(lz4::Error::Malformed),
                "raw lz4 decode failed",
                "malformed LZ4 block",
            ),
        ] {
            assert_eq!(error.to_string(), context);
            assert_eq!(error.source().unwrap().to_string(), cause);
        }
        assert_eq!(
            Error::InvalidArgument("bad size").to_string(),
            "invalid argument: bad size"
        );
    }
}
