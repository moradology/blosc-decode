//! Error type for Blosc decoding.

use alloc::string::String;

/// Errors returned while decoding a Blosc buffer or applying a shuffle filter.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum BloscError {
    /// The 16-byte Blosc header (or the block index) is truncated or inconsistent.
    #[error("invalid blosc header: {0}")]
    InvalidHeader(String),

    /// The compressed payload is malformed (bad offsets, truncated streams, size mismatch, ...).
    #[error("corrupt blosc data: {0}")]
    Corrupt(String),

    /// The header declares a decoded size above the configured limit.
    #[error("blosc header declares {declared} decoded bytes, exceeding the limit of {limit}")]
    SizeLimitExceeded {
        /// Decoded size declared by the header (`nbytes`).
        declared: usize,
        /// The limit that was in force.
        limit: usize,
    },

    /// The estimated total working memory (output + filter scratch + sub-codec workspace)
    /// exceeds the configured cap (see `DecodeLimits`).
    #[error(
        "blosc decode needs ~{required} bytes of working memory, exceeding the limit of {limit}"
    )]
    WorkingLimitExceeded {
        /// Estimated peak working memory for this buffer.
        required: usize,
        /// The limit that was in force.
        limit: usize,
    },

    /// The buffer uses a feature this decoder does not implement (e.g. snappy, delta filter).
    #[error("unsupported blosc feature: {0}")]
    Unsupported(String),

    /// A sub-codec (`blosclz`, `lz4`, `zlib`, `zstd`) failed to decode a stream.
    #[error("{codec} decode error: {detail}")]
    Codec {
        /// Name of the failing sub-codec.
        codec: &'static str,
        /// Human-readable detail.
        detail: String,
    },

    /// A caller-supplied argument is invalid (e.g. element size 0, undersized output buffer).
    #[error("invalid argument: {0}")]
    InvalidArgument(&'static str),
}
