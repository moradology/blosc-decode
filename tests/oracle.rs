//! Differential oracle against pinned c-blosc 1.21.7 and liblz4; see `tests/oracle/run.sh`.
//!
//! Skipped (passes trivially) unless `BLOSC_ORACLE_DIR` points at the output of
//! `tests/oracle/generate.py`, so plain `cargo test` needs neither Python nor network.
//! Valid frames must match byte-for-byte. Malformed-input acceptance differences are only
//! reported.

#![cfg(all(feature = "zlib", feature = "zstd"))]

use blosc_decode::{DecodeLimits, decompress_with};
use std::{fs, path::Path};

fn rows(dir: &Path, file: &str) -> Vec<Vec<String>> {
    fs::read_to_string(dir.join(file))
        .unwrap_or_else(|e| panic!("{file}: {e}"))
        .lines()
        .map(|l| l.split('\t').map(str::to_owned).collect())
        .collect()
}

fn oracle_dir() -> Option<std::path::PathBuf> {
    let dir = std::env::var_os("BLOSC_ORACLE_DIR")?;
    Some(dir.into())
}

#[test]
fn valid_frames_match_reference() {
    let Some(dir) = oracle_dir() else { return };
    let cases = rows(&dir, "valid.tsv");
    assert!(
        cases.len() > 1000,
        "suspiciously few cases: {}",
        cases.len()
    );
    let mut failures = Vec::new();
    for c in &cases {
        let frame = fs::read(dir.join(&c[1])).unwrap();
        let raw = fs::read(dir.join(&c[2])).unwrap();
        let header = blosc_decode::Header::parse(&frame).unwrap();
        let table = header.block_table_range().map_or(&[][..], |r| &frame[r]);
        let mut ranges = vec![0..0; header.nblocks()];
        header
            .block_compressed_ranges_into(table, &mut ranges)
            .unwrap();
        for (j, range) in ranges.into_iter().enumerate() {
            assert_eq!(
                range,
                header.block_compressed_range(table, j).unwrap(),
                "{}",
                c[0]
            );
        }
        match decompress_with(&frame, DecodeLimits::new(raw.len())) {
            Ok(got) if got == raw => {}
            Ok(got) => failures.push(format!("{}: {} bytes differ", c[0], mismatch(&got, &raw))),
            Err(e) => failures.push(format!("{}: {e}", c[0])),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} mismatched:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
    println!("{} valid frames match c-blosc", cases.len());
}

fn mismatch(got: &[u8], want: &[u8]) -> usize {
    got.iter().zip(want).filter(|(a, b)| a != b).count() + got.len().abs_diff(want.len())
}

#[test]
fn raw_lz4_blocks_match_liblz4() {
    let Some(dir) = oracle_dir() else { return };
    let cases = rows(&dir, "lz4.tsv");
    assert!(!cases.is_empty());
    for c in &cases {
        let block = fs::read(dir.join(&c[1])).unwrap();
        let raw = fs::read(dir.join(&c[2])).unwrap();
        let mut out = vec![0u8; raw.len()];
        let n = blosc_decode::lz4::decompress_into(&block, &mut out)
            .unwrap_or_else(|e| panic!("{}: {e:?}", c[0]));
        assert_eq!(&out[..n], &raw[..], "{}", c[0]);
    }
}

/// Informational: where acceptance differs from c-blosc. Never fails.
#[test]
fn malformed_acceptance_report() {
    let Some(dir) = oracle_dir() else { return };
    let mut differences = 0;
    for c in rows(&dir, "malformed.tsv") {
        let frame = fs::read(dir.join(&c[1])).unwrap();
        let reference_accepts = c[2] == "1";
        let ours = decompress_with(&frame, DecodeLimits::new(1 << 24));
        if ours.is_ok() != reference_accepts {
            differences += 1;
            println!(
                "ACCEPTANCE DIFF {}: c-blosc {}, blosc-decode {}",
                c[0],
                if reference_accepts {
                    "accepts"
                } else {
                    "rejects"
                },
                match &ours {
                    Ok(_) => "accepts".to_string(),
                    Err(e) => format!("rejects ({e})"),
                }
            );
        }
    }
    println!("{differences} malformed-input acceptance differences (informational)");
}

/// Regression oracle for #48: RFC 1951 §3.2.7 permits HDIST up to 32 (verified against
/// `libdeflate`, which decodes this HDIST=32 raw DEFLATE stream to `b"A"`).
#[cfg(feature = "zlib")]
#[test]
#[ignore = "tracks #48: inflate_raw rejects valid RFC 1951 HDIST=31/32"]
fn zlib_raw_deflate_accepts_hdist_32_matches_libdeflate_48() {
    let raw: &[u8] = &[
        0x05, 0xdf, 0x01, 0x04, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x03, 0x00, 0x00, 0x00,
        0x02,
    ];
    let mut out = [0u8; 4];
    let mut scratch = blosc_decode::zlib::ZlibScratch::new();
    let (_, n) = blosc_decode::zlib::decompress_raw_into(raw, &mut out, &mut scratch)
        .expect("valid RFC 1951 HDIST=32 stream must decode");
    assert_eq!(&out[..n], b"A");
}
