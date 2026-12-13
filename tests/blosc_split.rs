//! Blosc 1.x chunks written by c-blosc (through numcodecs) for every combination of
//! compressor and shuffle mode that can split a block into `typesize` streams.
//! Regenerate with `tests/fixtures/blosc_split/generate.py`.

use std::path::PathBuf;

use blosc_decode::{DecodeLimits, decompress_with};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/blosc_split")
}

#[test]
fn decodes_every_compressor_and_shuffle_mode() {
    let dir = fixtures();
    let mut failures = Vec::new();
    let mut decoded_count = 0;
    for source in ["smooth_f32", "steps_i32"] {
        let raw = std::fs::read(dir.join(format!("{source}.raw.bin"))).unwrap();
        for cname in ["lz4", "lz4hc", "blosclz"] {
            for shuffle in ["noshuffle", "shuffle", "bitshuffle"] {
                let name = format!("{source}.{cname}_{shuffle}.blosc");
                let encoded = std::fs::read(dir.join(&name)).unwrap();
                match decompress_with(&encoded, DecodeLimits::new(raw.len())) {
                    Ok(decoded) if decoded == raw => decoded_count += 1,
                    Ok(_) => failures.push(format!("{name}: decoded bytes differ")),
                    Err(err) => failures.push(format!("{name}: {err}")),
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of 18 failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert_eq!(decoded_count, 18);
}

#[cfg(feature = "zstd")]
#[test]
fn blosc_hostile_streams_error_without_panicking() {
    use blosc_decode::Header;
    let lz4 = include_bytes!("fixtures/blosc_split/steps_i32.lz4_bitshuffle.blosc");
    let blosclz = include_bytes!("fixtures/blosc_split/steps_i32.blosclz_shuffle.blosc");
    let steps = include_bytes!("fixtures/blosc_split/steps_i32.raw.bin");

    // A single-segment Zstd frame with one RLE block of 64 bytes.
    // Flags byte: 0x10 (BLOSC_NON_SPLIT) | (4 << 5) (COMP_ZSTD).
    let zstd_frame = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 64, 0x03, 0x02, 0, 42];
    let nbytes = 64u32;
    let bstart = Header::LEN as u32 + 4;
    let frame_size = zstd_frame.len() as u32;
    let cbytes = bstart + 4 + frame_size;
    let mut zstd = vec![2, 1, 0x10 | (4 << 5), 1];
    for value in [nbytes, nbytes, cbytes, bstart, frame_size] {
        zstd.extend_from_slice(&value.to_le_bytes());
    }
    zstd.extend_from_slice(&zstd_frame);

    for (_name, encoded, raw) in [
        ("lz4", lz4.as_slice(), steps.as_slice()),
        ("blosclz", blosclz.as_slice(), steps.as_slice()),
        ("zstd", zstd.as_slice(), [42u8; 64].as_slice()),
    ] {
        assert_eq!(
            decompress_with(encoded, DecodeLimits::new(raw.len())).unwrap(),
            raw
        );
        for len in (Header::LEN..=encoded.len()).step_by(7) {
            let _ = decompress_with(&encoded[..len], DecodeLimits::new(raw.len()));
        }

        let mut corrupted = encoded.to_vec();
        for offset in (Header::LEN..encoded.len()).step_by(5) {
            corrupted[offset] ^= 0xff;
            let _ = decompress_with(&corrupted, DecodeLimits::new(raw.len()));
            corrupted[offset] ^= 0xff;
        }

        // Header fields: version, flags, typesize, nbytes, blocksize, cbytes.
        for offset in 0..Header::LEN {
            let original = corrupted[offset];
            for value in [0x00, 0x01, 0x02, 0x7f, 0x80, 0xff] {
                corrupted[offset] = value;
                let _ = decompress_with(&corrupted, DecodeLimits::new(raw.len()));
            }
            corrupted[offset] = original;
        }
    }
}
