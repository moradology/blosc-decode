#![forbid(unsafe_code)]
#![warn(unreachable_pub)]
#![warn(missing_docs)]
#![allow(clippy::chunks_exact_to_as_chunks)] // plain chunk iteration is clearer than `as_chunks` here
//! Pure-Rust, `unsafe`-free decoder for Blosc 1.x containers (as written by c-blosc,
//! `numcodecs.Blosc`, Zarr v2 and Zarr v3 `blosc` codecs).
//!
//! * Sub-codecs: `blosclz`, `lz4` / `lz4hc`, `zlib` and `zstd`.
//! * Filters: byte `shuffle` and `bitshuffle` (plus standalone helpers in [`shuffle`]).
//! * Decoded output and total working memory (output + filter scratch + sub-codec workspace)
//!   are capped by explicit [`DecodeLimits`] that are enforced before allocating, so hostile
//!   headers cannot force huge allocations.
//!
//! ```
//! # let mut buf = vec![2u8, 1, 0x02, 1];
//! # buf.extend_from_slice(&3u32.to_le_bytes());
//! # buf.extend_from_slice(&3u32.to_le_bytes());
//! # buf.extend_from_slice(&19u32.to_le_bytes());
//! # buf.extend_from_slice(b"abc");
//! let bytes = blosc_decode::decompress_with_limit(&buf, 1 << 20)?;
//! assert_eq!(bytes, b"abc");
//! # Ok::<(), blosc_decode::BloscError>(())
//! ```

mod blosc;
mod error;
pub mod lz4;
pub mod shuffle;

pub use blosc::{
    BloscBlockDecoder, BloscHeader, BloscScratch, DEFAULT_MAX_DECODED_BYTES,
    DEFAULT_MAX_WORKING_BYTES, DecodeLimits, decompress, decompress_with_limit,
    decompress_with_limits,
};
pub use error::BloscError;
