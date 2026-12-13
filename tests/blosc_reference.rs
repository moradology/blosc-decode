//! Blosc chunks written by numcodecs (c-blosc 1.21.7), decoded against the bytes that went in.
//!
//! The fixtures are committed, so these tests do not depend on the generated `benches/fixtures`.
//! `fixtures/blosc_reference/generate.py` lists what each case covers.

#![cfg(all(feature = "zlib", feature = "zstd"))]

use blosc_decode::{Chunk, DecodeLimits, Header, Scratch, decompress_with};

macro_rules! reference_cases {
    ($($name:ident),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let encoded: &[u8] = include_bytes!(concat!(
                    "fixtures/blosc_reference/",
                    stringify!($name),
                    ".blosc"
                ));
                let raw: &[u8] = include_bytes!(concat!(
                    "fixtures/blosc_reference/",
                    stringify!($name),
                    ".raw"
                ));
                let decoded = decompress_with(encoded, DecodeLimits::new(raw.len())).unwrap();
                assert_eq!(decoded.len(), raw.len(), "decoded length");
                let wrong = decoded.iter().zip(raw).filter(|(got, want)| got != want).count();
                assert_eq!(wrong, 0, "{wrong} of {} bytes differ from the reference", raw.len());

                // Verify sans-IO disjoint-slice per-block decoding in reverse order (without
                // retaining earlier blocks in memory).
                let header = Header::parse(&encoded[..Header::LEN]).unwrap();
                let table: &[u8] = header
                    .block_table_range()
                    .map_or(&[], |r| &encoded[r]);
                let mut scratch = Scratch::new();
                let mut block_out = vec![0u8; header.max_block_len()];
                let mut reassembled = vec![0u8; header.nbytes()];
                for j in (0..header.nblocks()).rev() {
                    let comp_range = header.block_compressed_range(table, j).unwrap();
                    let isolated = encoded[comp_range.clone()].to_vec();
                    let out_range = header.block_range(j).unwrap();
                    let (n, consumed) = header
                        .decode_block_slice_into(j, &isolated, &mut block_out, &mut scratch)
                        .unwrap();
                    assert_eq!(n, out_range.len(), "block {j} decoded len");
                    assert!(
                        consumed <= isolated.len() && consumed > 0,
                        "block {j} consumed {consumed} of {} bytes",
                        isolated.len()
                    );
                    reassembled[out_range].copy_from_slice(&block_out[..n]);
                }
                assert_eq!(reassembled, raw, "disjoint per-block decode mismatch");
            }
        )*
    };
}

reference_cases!(
    zstd_bitshuffle_f4_4096,
    zstd_bitshuffle_f4_2500,
    zstd_bitshuffle_u1_4099,
    zstd_bitshuffle_u2_3001,
    zstd_bitshuffle_i4_365,
    zstd_bitshuffle_f8_1001,
    zstd_bitshuffle_i4_3003_bs4096,
    zstd_bitshuffle_i4_2500_bs4004,
    zstd_bitshuffle_t4_2056_plus3_bs4096,
    zstd_bitshuffle_t4_2057_plus3_bs4096,
    zstd_bitshuffle_t4_4096_plus3,
    zstd_bitshuffle_t4_2501_plus3,
    zstd_bitshuffle_t8_192_plus5_bs512,
    zstd_bitshuffle_i4_5,
    zlib_noshuffle_f4_4096,
    zlib_shuffle_f4_4096,
    zlib_bitshuffle_f4_4096,
    zlib_bitshuffle_f4_2500,
    zlib_shuffle_i4_3003,
    lz4_bitshuffle_f4_2500,
    lz4_bitshuffle_u1_4099,
    lz4_bitshuffle_i4_19387_bs65536,
    lz4hc_bitshuffle_u2_3001,
    blosclz_bitshuffle_f8_1001,
    lz4_shuffle_i4_365_bs400,
    zstd_bitshuffle_u1_4096,
    zstd_bitshuffle_u2_4096,
    zstd_bitshuffle_f8_1024,
    zstd_bitshuffle_c16_512,
    zstd_bitshuffle_t3_1024,
    zstd_bitshuffle_t12_256,
    zstd_shuffle_u2_3001,
    zstd_shuffle_f4_2500,
    zstd_shuffle_f8_1001,
    zstd_shuffle_c16_513,
    zstd_shuffle_t3_1024_plus2,
    zstd_shuffle_t12_256,
    lz4_shuffle_c16_513,
    legacy_nosplit_bit_clear_127_elems,
    legacy_nosplit_bit_clear_typesize_32,
    legacy_split_128_elems,
    both_shuffle_flags_typesize_4,
);

fn reference_fixtures() -> Vec<(String, Vec<u8>, Vec<u8>)> {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/blosc_reference");
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "blosc") {
            let raw = std::fs::read(path.with_extension("raw")).unwrap();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            out.push((name, std::fs::read(&path).unwrap(), raw));
        }
    }
    assert!(out.len() > 40);
    out
}

#[test]
fn working_estimate_bounds_actual_allocations_and_legacy_limit_admits_fixtures() {
    for (name, encoded, raw) in reference_fixtures() {
        // The derived limit for an exact decoded size never rejects a valid frame.
        let dec = Chunk::open(&encoded, DecodeLimits::new(raw.len()))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let estimate = dec.working_bytes_estimate();
        assert!(
            estimate <= DecodeLimits::new(raw.len()).max_working_bytes(),
            "{name}"
        );

        if let Some(memcpy) = dec.stored_bytes() {
            assert_eq!(memcpy, raw, "{name}");
            assert_eq!(estimate, raw.len(), "{name}");
            continue;
        }
        // Output + scratch actually allocated stays within the estimate.
        let mut out = vec![0u8; dec.header().nbytes()];
        let mut scratch = Scratch::new();
        for j in 0..dec.nblocks() {
            let range = dec.block_range(j).unwrap();
            dec.decode_block_into(j, &mut out[range], &mut scratch)
                .unwrap();
        }
        assert_eq!(out, raw, "{name}");
        assert!(out.len() + scratch.allocated_bytes() <= estimate, "{name}");
        assert_eq!(
            decompress_with(
                &encoded,
                DecodeLimits::new(raw.len()).with_max_working_bytes(estimate)
            )
            .unwrap(),
            raw,
            "{name}"
        );
    }
}
