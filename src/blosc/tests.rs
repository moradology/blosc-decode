use super::*;

#[test]
fn blosc_memcpy_and_hostile_headers_are_handled() {
    // Valid memcpy'd blosc buffer (4 float32s = 16 bytes)
    let payload: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut buf = vec![0u8; 16 + payload.len()];
    buf[0] = 2; // version
    buf[1] = 1; // versionlz
    buf[2] = BLOSC_MEMCPYED;
    buf[3] = 4; // typesize
    buf[4..8].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    buf[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    let total_len = buf.len() as u32;
    buf[12..16].copy_from_slice(&total_len.to_le_bytes());
    buf[16..].copy_from_slice(&payload);

    let dec = decompress_with_limit(&buf, payload.len()).unwrap();
    assert_eq!(dec, payload);

    // Hostile header claiming 1 GiB nbytes
    let mut hostile = buf.clone();
    hostile[4..8].copy_from_slice(&(1024u32 * 1024 * 1024).to_le_bytes());
    assert!(decompress_with_limit(&hostile, payload.len()).is_err());

    // Truncated header
    assert!(decompress_with_limit(&[2, 1, 0, 4], 16).is_err());
}

#[test]
fn blosc_trailing_partial_block_is_not_split() {
    // Construct a valid Blosc 1.x split-shuffle payload with 2 blocks:
    // block 0: full blocksize=512 (typesize=4, 128 elements -> 4 split streams of 128
    //          uncompressed bytes each; c-blosc does not split a block of fewer elements)
    // block 1: trailing partial bsize=8 < blocksize (NOT split -> 1 stream of 8 bytes)
    let typesize = 4usize;
    let blocksize = 512usize;
    let nbytes = 520usize;
    let expected: Vec<u8> = (0..nbytes).map(|i| (i * 7 % 251) as u8).collect();
    let shuffle = |raw: &[u8]| -> Vec<u8> {
        let count = raw.len() / typesize;
        (0..raw.len())
            .map(|k| raw[(k % count) * typesize + k / count])
            .collect()
    };
    let b0_shuffled = shuffle(&expected[..blocksize]);
    let b1_shuffled = shuffle(&expected[blocksize..]);

    let mut buf = vec![0u8; 16 + 8]; // 16-byte header + 2 * 4-byte bstarts
    let b0_start = buf.len() as i32;
    for stream in b0_shuffled.chunks_exact(128) {
        buf.extend_from_slice(&128i32.to_le_bytes()); // uncompressed stream
        buf.extend_from_slice(stream);
    }
    let b1_start = buf.len() as i32;
    buf.extend_from_slice(&8i32.to_le_bytes()); // single unsplit stream for partial block
    buf.extend_from_slice(&b1_shuffled);

    let cbytes = buf.len() as i32;
    buf[0] = 2; // version
    buf[1] = 1; // versionlz
    buf[2] = BLOSC_DOSHUFFLE | 0x20; // shuffle + split (BLOSC_NON_SPLIT=0) + LZ4
    buf[3] = typesize as u8;
    buf[4..8].copy_from_slice(&(nbytes as i32).to_le_bytes());
    buf[8..12].copy_from_slice(&(blocksize as i32).to_le_bytes());
    buf[12..16].copy_from_slice(&cbytes.to_le_bytes());
    buf[16..20].copy_from_slice(&b0_start.to_le_bytes());
    buf[20..24].copy_from_slice(&b1_start.to_le_bytes());

    let decoded = decompress_with_limit(&buf, nbytes).unwrap();
    assert_eq!(decoded, expected);

    // Verify BloscBlockDecoder bounded max_block_len on multi-block chunk.
    let dec = BloscBlockDecoder::open(&buf, nbytes).unwrap();
    assert_eq!(dec.nblocks(), 2);
    assert_eq!(dec.max_block_len(), blocksize);
}

#[cfg(feature = "zstd")]
#[test]
fn blosc_block_decoder_bounds_oversized_blocksize_header() {
    // Crafted header: nbytes=64, blocksize=1 GiB, valid pre-encoded Zstd RLE frame (pure-Rust).
    let zstd_frame = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 64, 0x03, 0x02, 0, 77];
    let nbytes = 64u32;
    let huge_blocksize = 1u32 << 30;
    let bstart = BLOSC_MIN_HEADER_LEN as u32 + 4;
    let frame_size = zstd_frame.len() as u32;
    let cbytes = bstart + 4 + frame_size;
    let mut zstd = vec![2, 1, BLOSC_NON_SPLIT | (COMP_ZSTD << 5), 1];
    for value in [nbytes, huge_blocksize, cbytes, bstart, frame_size] {
        zstd.extend_from_slice(&value.to_le_bytes());
    }
    zstd.extend_from_slice(&zstd_frame);

    let dec = BloscBlockDecoder::open(&zstd, 64).unwrap();
    assert_eq!(dec.nblocks(), 1);
    assert_eq!(
        dec.max_block_len(),
        64,
        "max_block_len must clamp to nbytes"
    );
    let mut out = vec![0u8; dec.max_block_len()];
    let mut scratch = BloscScratch::default();
    assert_eq!(
        dec.decode_block_into(0, &mut out, &mut scratch).unwrap(),
        64
    );
    assert_eq!(out, [77u8; 64]);
    assert!(dec.decode_block_into(1, &mut out, &mut scratch).is_err());
    assert!(
        dec.decode_block_into(0, &mut out[..16], &mut scratch)
            .is_err()
    );

    // Memcpy frame with inconsistent cbytes (smaller than 16 + nbytes) must be rejected
    // rather than reading trailing buffer bytes past cbytes.
    let mut bad_memcpy = vec![2, 1, BLOSC_MEMCPYED, 1];
    for value in [8u32, 8, 20 /* != 16 + 8 */, 0] {
        bad_memcpy.extend_from_slice(&value.to_le_bytes());
    }
    bad_memcpy.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(BloscBlockDecoder::open(&bad_memcpy, 8).is_err());

    // Blosc 1.x reserved delta flag (0x08) must be rejected consistently.
    let mut delta_frame = zstd.clone();
    delta_frame[2] |= BLOSC_DODELTA;
    assert!(BloscBlockDecoder::open(&delta_frame, 64).is_err());
    assert!(decompress_with_limit(&delta_frame, 64).is_err());
}

#[cfg(feature = "zstd")]
#[test]
fn blosc_hostile_streams_error_without_panicking() {
    let lz4 = include_bytes!("../../tests/fixtures/blosc_split/steps_i32.lz4_bitshuffle.blosc");
    let blosclz =
        include_bytes!("../../tests/fixtures/blosc_split/steps_i32.blosclz_shuffle.blosc");
    let steps = include_bytes!("../../tests/fixtures/blosc_split/steps_i32.raw.bin");

    // A single-segment Zstd frame with one RLE block of 64 bytes.
    let zstd_frame = [0x28, 0xb5, 0x2f, 0xfd, 0x20, 64, 0x03, 0x02, 0, 42];
    let nbytes = 64u32;
    let bstart = BLOSC_MIN_HEADER_LEN as u32 + 4;
    let frame_size = zstd_frame.len() as u32;
    let cbytes = bstart + 4 + frame_size;
    let mut zstd = vec![2, 1, BLOSC_NON_SPLIT | (COMP_ZSTD << 5), 1];
    for value in [nbytes, nbytes, cbytes, bstart, frame_size] {
        zstd.extend_from_slice(&value.to_le_bytes());
    }
    zstd.extend_from_slice(&zstd_frame);

    for (_name, encoded, raw) in [
        ("lz4", lz4.as_slice(), steps.as_slice()),
        ("blosclz", blosclz.as_slice(), steps.as_slice()),
        ("zstd", zstd.as_slice(), [42u8; 64].as_slice()),
    ] {
        assert_eq!(decompress_with_limit(encoded, raw.len()).unwrap(), raw);
        for len in (BLOSC_MIN_HEADER_LEN..=encoded.len()).step_by(7) {
            let _ = decompress_with_limit(&encoded[..len], raw.len());
        }

        let mut corrupted = encoded.to_vec();
        for offset in (BLOSC_MIN_HEADER_LEN..encoded.len()).step_by(5) {
            corrupted[offset] ^= 0xff;
            let _ = decompress_with_limit(&corrupted, raw.len());
            corrupted[offset] ^= 0xff;
        }

        // Header fields: version, flags, typesize, nbytes, blocksize, cbytes.
        for offset in 0..BLOSC_MIN_HEADER_LEN {
            let original = corrupted[offset];
            for value in [0x00, 0x01, 0x02, 0x7f, 0x80, 0xff] {
                corrupted[offset] = value;
                let _ = decompress_with_limit(&corrupted, raw.len());
            }
            corrupted[offset] = original;
        }
    }
}

#[test]
#[ignore = "manual benchmark requiring /tmp/blosc_bench/*.blosc fixtures"]
fn bench_blosc_throughput_4mb() {
    let dir = std::path::Path::new("/tmp/blosc_bench");
    for name in ["zstd", "lz4", "blosclz", "zlib"] {
        let enc = std::fs::read(dir.join(format!("{name}.blosc"))).unwrap();
        let expected = 1024 * 1024 * 4;
        for _ in 0..3 {
            let d = decompress_with_limit(&enc, expected).unwrap();
            assert_eq!(d.len(), expected);
        }
        let iters = 50usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let d = decompress_with_limit(&enc, expected).unwrap();
            std::hint::black_box(d);
        }
        let dt = t0.elapsed().as_secs_f64();
        let mb_s = (expected * iters) as f64 / 1e6 / dt;
        eprintln!("rust-blosc {name:8}: {mb_s:7.1} MB/s (1-thread)");
    }
}

#[test]
fn size_limit_is_enforced_before_allocation() {
    let mut buf = vec![2, 1, BLOSC_MEMCPYED, 1];
    for value in [1u32 << 30, 1 << 30, 20] {
        buf.extend_from_slice(&value.to_le_bytes());
    }
    buf.extend_from_slice(&[0u8; 4]);
    assert_eq!(
        decompress(&buf),
        Err(BloscError::SizeLimitExceeded {
            declared: 1 << 30,
            limit: DEFAULT_MAX_DECODED_BYTES
        })
    );
    assert!(matches!(
        decompress_with_limit(&buf, 16),
        Err(BloscError::SizeLimitExceeded { limit: 16, .. })
    ));
}

/// Single-block, unsplit zstd frame around `zstd_frame` decoding to `nbytes` bytes.
#[cfg(feature = "zstd")]
fn zstd_chunk(zstd_frame: &[u8], nbytes: u32, typesize: u8, extra_flags: u8) -> Vec<u8> {
    let bstart = BLOSC_MIN_HEADER_LEN as u32 + 4;
    let frame_size = zstd_frame.len() as u32;
    let cbytes = bstart + 4 + frame_size;
    let mut buf = vec![
        2,
        1,
        BLOSC_NON_SPLIT | (COMP_ZSTD << 5) | extra_flags,
        typesize,
    ];
    for value in [nbytes, nbytes, cbytes, bstart, frame_size] {
        buf.extend_from_slice(&value.to_le_bytes());
    }
    buf.extend_from_slice(zstd_frame);
    buf
}

/// Single-segment zstd frame with one RLE block of 64 bytes of `byte`.
#[cfg(feature = "zstd")]
fn zstd_rle_64(byte: u8) -> [u8; 10] {
    [0x28, 0xb5, 0x2f, 0xfd, 0x20, 64, 0x03, 0x02, 0, byte]
}

#[cfg(all(feature = "zlib", feature = "zstd"))]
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

#[cfg(feature = "zstd")]
#[test]
fn working_limit_is_enforced_before_allocation() {
    let buf = zstd_chunk(&zstd_rle_64(7), 64, 1, 0);
    let dec = BloscBlockDecoder::open(&buf, 64).unwrap();
    // 64 output bytes + ring-buffer growth peak (3 x the 1 KiB minimum window) + fixed codec state; no filter.
    let required = 64 + ZSTD_WINDOW_COPIES * ZSTD_MIN_WINDOW + ZSTD_FIXED_WORKSPACE_BYTES;
    assert_eq!(dec.working_bytes_estimate(), required);

    let tight = DecodeLimits::new(64).with_max_working_bytes(required - 1);
    assert_eq!(
        decompress_with_limits(&buf, tight),
        Err(BloscError::WorkingLimitExceeded {
            required,
            limit: required - 1
        })
    );
    assert!(matches!(
        BloscBlockDecoder::open_with_limits(&buf, tight),
        Err(BloscError::WorkingLimitExceeded { .. })
    ));
    assert!(matches!(
        BloscBlockDecoder::open_prefix_with_limits(&buf, buf.len() as u64, tight),
        Err(BloscError::WorkingLimitExceeded { .. })
    ));
    let exact = DecodeLimits::new(64).with_max_working_bytes(required);
    assert_eq!(decompress_with_limits(&buf, exact).unwrap(), [7u8; 64]);

    // A shuffle filter adds one block of scratch to the estimate.
    let shuffled = zstd_chunk(&zstd_rle_64(7), 64, 4, BLOSC_DOSHUFFLE);
    let dec = BloscBlockDecoder::open(&shuffled, 64).unwrap();
    assert_eq!(dec.working_bytes_estimate(), required + 64);

    // The default working cap is tighter than the derived one.
    assert_eq!(
        DecodeLimits::default().max_working_bytes(),
        DEFAULT_MAX_WORKING_BYTES
    );
    assert!(DecodeLimits::new(DEFAULT_MAX_DECODED_BYTES).max_working_bytes() >= 3 * (128 << 20));
}

#[test]
#[cfg(all(feature = "zlib", feature = "zstd"))]
fn working_estimate_bounds_actual_allocations_and_legacy_limit_admits_fixtures() {
    for (name, encoded, raw) in reference_fixtures() {
        // The derived limit for an exact decoded size never rejects a valid frame.
        let dec =
            BloscBlockDecoder::open(&encoded, raw.len()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let estimate = dec.working_bytes_estimate();
        assert!(
            estimate <= DecodeLimits::new(raw.len()).max_working_bytes(),
            "{name}"
        );

        if let Some(memcpy) = dec.memcpy_slice() {
            assert_eq!(memcpy, raw, "{name}");
            assert_eq!(estimate, raw.len(), "{name}");
            continue;
        }
        // Output + scratch actually allocated stays within the estimate.
        let mut out = vec![0u8; dec.nbytes()];
        let mut scratch = BloscScratch::default();
        for j in 0..dec.nblocks() {
            let start = j * dec.blocksize();
            let len = dec.block_len(j);
            dec.decode_block_into(j, &mut out[start..start + len], &mut scratch)
                .unwrap();
        }
        assert_eq!(out, raw, "{name}");
        assert!(scratch.allocated_bytes() <= dec.max_block_len(), "{name}");
        assert!(out.len() + scratch.allocated_bytes() <= estimate, "{name}");
        assert_eq!(
            decompress_with_limits(
                &encoded,
                DecodeLimits::new(raw.len()).with_max_working_bytes(estimate)
            )
            .unwrap(),
            raw,
            "{name}"
        );
    }
}

#[cfg(feature = "zstd")]
#[test]
fn block_table_is_validated_before_output_allocation() {
    // Two 64-byte blocks; block 1's offset points past cbytes. Before the fix the whole output
    // was allocated and block 0 decoded before the bad offset was noticed.
    let frame = zstd_rle_64(1);
    let mut buf = vec![2, 1, BLOSC_NON_SPLIT | (COMP_ZSTD << 5), 1];
    let bstart = BLOSC_MIN_HEADER_LEN as u32 + 8;
    let cbytes = bstart + 4 + frame.len() as u32;
    for value in [128u32, 64, cbytes, bstart, cbytes + 100, frame.len() as u32] {
        buf.extend_from_slice(&value.to_le_bytes());
    }
    buf.extend_from_slice(&frame);
    let dec = BloscBlockDecoder::open(&buf, 128).unwrap();
    assert!(dec.block_in_prefix(0));
    assert!(!dec.block_in_prefix(1));
    let err = dec.validate_block_table().unwrap_err();
    assert!(
        matches!(&err, BloscError::Corrupt(m) if m.starts_with("blosc block 1:")),
        "{err:?}"
    );
    assert_eq!(decompress_with_limit(&buf, 128), Err(err));

    // A stream size that runs past cbytes is caught by the same pre-pass.
    let mut truncated = zstd_chunk(&frame, 64, 1, 0);
    let ct_pos = BLOSC_MIN_HEADER_LEN + 4;
    truncated[ct_pos..ct_pos + 4].copy_from_slice(&1000i32.to_le_bytes());
    assert!(matches!(
        BloscBlockDecoder::open(&truncated, 64).unwrap().validate_block_table(),
        Err(BloscError::Corrupt(m)) if m.contains("truncated stream payload")
    ));
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_window_and_content_size_are_bounded() {
    // Non-single-segment frame declaring a 128 MiB window (exponent 17) for a 64-byte stream:
    // ruzstd would reserve the full window before decoding a byte.
    let mut huge_window = vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 17 << 3];
    huge_window.extend_from_slice(&[0x03, 0x02, 0, 9]); // last RLE block of 64 bytes
    let buf = zstd_chunk(&huge_window, 64, 1, 0);
    match decompress_with_limit(&buf, 64) {
        Err(BloscError::Codec {
            codec: "zstd",
            detail,
        }) => {
            assert!(detail.contains("window"), "{detail}")
        }
        other => panic!("expected zstd window error, got {other:?}"),
    }
    // The same frame with a 1 KiB window decodes.
    huge_window[5] = 0;
    assert_eq!(
        decompress_with_limit(&zstd_chunk(&huge_window, 64, 1, 0), 64).unwrap(),
        [9u8; 64]
    );

    // Declared content size must match the stream's decoded size.
    let mut wrong_fcs = zstd_rle_64(3);
    wrong_fcs[5] = 65;
    assert!(matches!(
        decompress_with_limit(&zstd_chunk(&wrong_fcs, 64, 1, 0), 64),
        Err(BloscError::Codec { codec: "zstd", detail }) if detail.contains("content")
    ));

    // Skippable frames are not zstd data frames.
    let mut skippable = vec![0x50, 0x2a, 0x4d, 0x18];
    skippable.extend_from_slice(&4u32.to_le_bytes());
    skippable.extend_from_slice(&[0; 4]);
    assert!(matches!(
        decompress_with_limit(&zstd_chunk(&skippable, 64, 1, 0), 64),
        Err(BloscError::Codec { codec: "zstd", .. })
    ));
}

#[cfg(feature = "zstd")]
#[test]
fn version_policy_matches_c_blosc() {
    let good = zstd_chunk(&zstd_rle_64(5), 64, 1, 0);
    assert_eq!(decompress_with_limit(&good, 64).unwrap(), [5u8; 64]);

    for version in [0u8, 1, 3, 0xff] {
        let mut buf = good.clone();
        buf[0] = version;
        assert!(
            matches!(decompress_with_limit(&buf, 64), Err(BloscError::Unsupported(m)) if m.contains("format version")),
            "version {version}"
        );
        assert!(matches!(
            BloscBlockDecoder::open_prefix(&buf, buf.len() as u64, 64),
            Err(BloscError::Unsupported(_))
        ));
    }
    for versionlz in [0u8, 2, 0xff] {
        let mut buf = good.clone();
        buf[1] = versionlz;
        assert!(
            matches!(decompress_with_limit(&buf, 64), Err(BloscError::Unsupported(m)) if m.contains("sub-codec format version")),
            "versionlz {versionlz}"
        );
    }

    // c-blosc only checks `versionlz` for compressed buffers ...
    let mut memcpy = vec![2, 0, BLOSC_MEMCPYED, 1];
    for value in [3u32, 3, 19] {
        memcpy.extend_from_slice(&value.to_le_bytes());
    }
    memcpy.extend_from_slice(b"xyz");
    assert_eq!(decompress(&memcpy).unwrap(), b"xyz");
    // ... but the container version for every non-empty buffer.
    memcpy[0] = 1;
    assert!(matches!(
        decompress(&memcpy),
        Err(BloscError::Unsupported(_))
    ));

    // An empty buffer returns before any version check, as in c-blosc.
    let mut empty = vec![9, 9, 0, 1];
    for value in [0u32, 0, 16] {
        empty.extend_from_slice(&value.to_le_bytes());
    }
    assert_eq!(decompress(&empty).unwrap(), b"");

    // Unsupported sub-codecs are rejected when the decoder is opened.
    let mut snappy = good.clone();
    snappy[2] = BLOSC_NON_SPLIT | (COMP_SNAPPY << 5);
    assert!(matches!(
        BloscBlockDecoder::open(&snappy, 64),
        Err(BloscError::Unsupported(m)) if m.contains("snappy")
    ));
}

#[cfg(feature = "zstd")]
#[test]
fn block_len_is_checked() {
    let buf = zstd_chunk(&zstd_rle_64(5), 64, 1, 0);
    let dec = BloscBlockDecoder::open(&buf, 64).unwrap();
    assert_eq!(dec.checked_block_len(0), Some(64));
    assert_eq!(dec.checked_block_len(1), None);
    assert_eq!(dec.checked_block_len(usize::MAX), None);
    // The infallible form no longer overflows on `j + 1` for an out-of-contract index.
    assert_eq!(dec.block_len(usize::MAX), 0);

    let empty_frame = {
        let mut b = vec![2, 1, 0, 1];
        for value in [0u32, 0, 16] {
            b.extend_from_slice(&value.to_le_bytes());
        }
        b
    };
    let empty = BloscBlockDecoder::open(&empty_frame, 0).unwrap();
    assert_eq!(empty.checked_block_len(0), None);
    assert_eq!(empty.block_len(0), 0);
}

#[cfg(not(all(feature = "zlib", feature = "zstd")))]
#[test]
fn disabled_sub_codecs_are_unsupported_at_open() {
    for (compcode, enabled) in [
        (COMP_ZLIB, cfg!(feature = "zlib")),
        (COMP_ZSTD, cfg!(feature = "zstd")),
    ] {
        if enabled {
            continue;
        }
        let mut buf = vec![2, 1, BLOSC_NON_SPLIT | (compcode << 5), 1];
        for value in [8u32, 8, 32, 20, 8] {
            buf.extend_from_slice(&value.to_le_bytes());
        }
        buf.extend_from_slice(&[0; 8]);
        assert!(matches!(
            BloscBlockDecoder::open(&buf, 8),
            Err(BloscError::Unsupported(m)) if m.contains("feature")
        ));
    }
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_estimate_covers_ring_buffer_growth_overlap() {
    // Growing the ring buffer holds the old (<= window + slack) and new (<= 2 x window + slack)
    // allocations at once, so the window term must be at least three windows.
    let window = 8usize << 20;
    let estimate = codec_workspace_bytes(SubCodec::Zstd, window);
    assert!(estimate >= 3 * window + 2 * 2 * 128 * 1024);
}

#[test]
fn open_prefix_rejects_delta_flag_like_open() {
    let mut buf = vec![2u8, 1, BLOSC_DODELTA, 1];
    for v in [8u32, 8, 16 + 4 + 8] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&[16 + 4, 0, 0, 0]);
    buf.extend_from_slice(&[8, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
    let full = BloscBlockDecoder::open(&buf, 64);
    assert!(matches!(full, Err(BloscError::Unsupported(_))), "{full:?}");
    let prefix = BloscBlockDecoder::open_prefix(&buf, buf.len() as u64, 64);
    assert!(
        matches!(prefix, Err(BloscError::Unsupported(_))),
        "{prefix:?}"
    );
    // Also from a prefix that would otherwise be "too short".
    let prefix = BloscBlockDecoder::open_prefix(&buf[..20], buf.len() as u64, 64);
    assert!(
        matches!(prefix, Err(BloscError::Unsupported(_))),
        "{prefix:?}"
    );
}

/// Two 8-byte blocks of verbatim (stored) streams, typesize 1, no filter.
fn two_block_verbatim_chunk() -> Vec<u8> {
    let first = 16 + 8;
    let second = first + 4 + 8;
    let cbytes = second + 4 + 8;
    let mut buf = vec![2u8, 1, 0, 1];
    for v in [16u32, 8, cbytes as u32, first as u32, second as u32] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for block in [[1u8; 8], [2u8; 8]] {
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&block);
    }
    buf
}

#[test]
fn open_prefix_preserves_true_header_cbytes() {
    let buf = two_block_verbatim_chunk();
    let full = buf.len();
    let prefix_len = 16 + 8 + 4 + 8; // block 0 only
    let dec = BloscBlockDecoder::open_prefix(&buf[..prefix_len], full as u64, 16)
        .unwrap()
        .expect("prefix covers the block table");
    assert_eq!(dec.header().cbytes, full);
    assert_eq!(dec.header(), &BloscHeader::parse(&buf).unwrap());
    assert!(dec.block_in_prefix(0));
    assert!(!dec.block_in_prefix(1));
    let mut out = [0u8; 8];
    dec.decode_block_into(0, &mut out, &mut BloscScratch::default())
        .unwrap();
    assert_eq!(out, [1u8; 8]);
    assert!(
        dec.decode_block_into(1, &mut out, &mut BloscScratch::default())
            .is_err()
    );

    let whole = BloscBlockDecoder::open(&buf, 16).unwrap();
    assert_eq!(whole.header().cbytes, full);
    assert!(whole.block_in_prefix(1));
}

#[test]
fn failed_later_stream_leaves_out_block_untouched() {
    // One split block: typesize 2, 512 bytes -> 2 streams of 256. Stream 0 is stored
    // verbatim (decodes fine); stream 1 is a 3-byte blosclz stream that cannot fill 256 bytes.
    let (typesize, bsize) = (2usize, 512usize);
    let bstart = 16 + 4;
    let cbytes = bstart + (4 + 256) + (4 + 3);
    let mut buf = vec![2u8, 1, 0, typesize as u8];
    for v in [bsize as u32, bsize as u32, cbytes as u32, bstart as u32] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&256u32.to_le_bytes());
    buf.extend_from_slice(&[0x11; 256]);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&[0x01, 0x22, 0x33]);

    let dec = BloscBlockDecoder::open(&buf, bsize).unwrap();
    let mut out = vec![0xAAu8; bsize];
    let err = dec.decode_block_into(0, &mut out, &mut BloscScratch::default());
    assert!(err.is_err(), "{err:?}");
    assert!(
        out.iter().all(|&b| b == 0xAA),
        "out_block was partially written"
    );

    // The working-memory estimate accounts for the staging block.
    assert_eq!(dec.working_bytes_estimate(), bsize + bsize);
}
