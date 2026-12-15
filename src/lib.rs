#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)] // plain chunk iteration is clearer than `as_chunks` here
//! Pure-Rust decoder for Blosc 1.x containers (`#![forbid(unsafe_code)]` by default, with an opt-in `simd` feature; as written by c-blosc,
//! `numcodecs.Blosc`, Zarr v2 and Zarr v3 `blosc` codecs).
//!
//! * Sub-codecs: `blosclz`, `lz4` / `lz4hc`, `zlib` and `zstd`.
//! * Filters: byte `shuffle` and `bitshuffle` (plus standalone helpers in [`shuffle`]).
//! * Decoded output and total working memory (output + filter scratch + sub-codec workspace)
//!   are capped by explicit [`DecodeLimits`] that are enforced before allocating, so hostile
//!   headers cannot force huge allocations.
//!
//! # Cargo features
//!
//! | Feature | Default | Effect |
//! |---------|---------|--------|
//! | `std`   | yes     | Link `std`. Without it the crate is `no_std + alloc`. |
//! | `zlib`  | yes     | `zlib` sub-codec (in-crate RFC 1950/1951 decoder; works without `std`). |
//! | `zstd`  | yes     | `zstd` sub-codec (in-crate RFC 8878 decoder; works without `std`). |
//! | `simd`  | no      | Opt-in `unsafe` SIMD kernels: runtime-dispatched AVX2/BMI1/BMI2 on `x86_64`, baseline NEON on `aarch64`, and compile-time `simd128` on `wasm32` (all work in `no_std`) for `shuffle`, `bitshuffle`, `zlib`, and `zstd`. |
//!
//! `blosclz`, `lz4`/`lz4hc` and both shuffle filters are always available. A buffer that needs
//! a sub-codec whose feature is disabled fails with [`Unsupported::CodecDisabled`] when opened.
//!
//! # Entry points
//!
//! * [`decompress`], [`decompress_with`], and [`decompress_into`] decode a whole buffer in one
//!   call.
//! * [`Scratch`] holds reusable staging buffers and sub-codec workspaces (`zlib`, `zstd`) with
//!   matching [`Scratch::decompress`], [`Scratch::decompress_with`], [`Scratch::decompress_into`],
//!   and [`Scratch::decompress_into_with`] methods for zero steady-state allocations across calls
//!   (plus [`Scratch::shrink_to`] and [`Scratch::clear`] to bound retained memory).
//! * [`Header::parse`] inspects the 16-byte header without decoding anything, and
//!   [`Header::block_table_range`] / [`Header::block_compressed_range`] /
//!   [`Header::block_compressed_ranges_into`] /
//!   [`Header::decode_block_slice_into`] decode individual blocks from disjoint slices without
//!   retaining earlier blocks in memory.
//! * [`StreamingBloscDecoder`] accepts arbitrary input fragments and emits blocks to a
//!   sink or caller-owned destination, optionally using a [`CodecProvider`].
//! * [`Chunk`] decodes block by block, from the whole chunk ([`Chunk::open`]) or from a
//!   prefix of it ([`Chunk::open_prefix`]).
//! * [`lz4::decompress_into`] decodes raw LZ4 blocks and [`shuffle`] holds the inverse
//!   filters, both usable on their own.
//! * `zstd::decompress_into` (feature `zstd`) decodes standalone RFC 8878 Zstandard frames and
//!   `zlib::decompress_into` (feature `zlib`) standalone RFC 1950 zlib streams, each with a
//!   reusable, allocation-free scratch workspace (`zstd::ZstdScratch`, `zlib::ZlibScratch`),
//!   for formats such as Parquet, Zarr or TIFF that use these codecs without Blosc.
//!
//! ```
//! # let mut buf = vec![2u8, 1, 0x02, 1];
//! # buf.extend_from_slice(&3u32.to_le_bytes());
//! # buf.extend_from_slice(&3u32.to_le_bytes());
//! # buf.extend_from_slice(&19u32.to_le_bytes());
//! # buf.extend_from_slice(b"abc");
//! use blosc_decode::{DecodeLimits, decompress_with};
//! let bytes = decompress_with(&buf, DecodeLimits::new(1 << 20))?;
//! assert_eq!(bytes, b"abc");
//! # Ok::<(), blosc_decode::Error>(())
//! ```

extern crate alloc;

mod blosc;
mod error;
#[cfg(kani)]
mod kani_proofs;
pub mod lz4;
pub mod shuffle;
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_pointer_width = "64"),
        all(
            target_arch = "aarch64",
            target_pointer_width = "64",
            target_feature = "neon"
        ),
        all(target_arch = "wasm32", target_feature = "simd128"),
        kani
    )
))]
pub(crate) mod simd_intrinsics;
#[cfg(feature = "zlib")]
pub mod zlib;
#[cfg(feature = "zstd")]
pub mod zstd;

pub use blosc::{
    Block, Chunk, CodecProvider, Compressor, DecodeLimits, Encoding, Filter, Header, PrefixOpen,
    Scratch, StreamingBloscDecoder, decompress, decompress_into, decompress_with,
};
pub use error::{Error, HeaderError, Unsupported};

/// Runtime/compile-time AVX2 availability check shared by `shuffle::simd` and `zlib::simd`.
///
/// When `std` is disabled (`no_std`), runtime CPU feature detection is unavailable, so AVX2 is
/// only reported when enabled at compile time (e.g. `-C target-feature=+avx2`).
#[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
#[inline]
pub(crate) fn has_avx2() -> bool {
    #[cfg(kani)]
    {
        return false;
    }
    #[cfg(all(not(kani), target_feature = "avx2"))]
    {
        true
    }
    #[cfg(all(not(kani), not(target_feature = "avx2"), feature = "std"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(all(not(kani), not(target_feature = "avx2"), not(feature = "std")))]
    {
        false
    }
}

/// Compiles and runs the README examples as doctests under every feature set. The README's
/// standalone `zstd` snippet is marked `ignore` there because it needs the `zstd` feature; the
/// same code runs as the `zstd` module's doctest, and a `zstd` unit test keeps the two in sync.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
