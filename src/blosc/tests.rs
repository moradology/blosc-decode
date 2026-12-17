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

    let dec = decompress_with(&buf, DecodeLimits::new(payload.len())).unwrap();
    assert_eq!(dec, payload);

    // Hostile header claiming 1 GiB nbytes
    let mut hostile = buf.clone();
    hostile[4..8].copy_from_slice(&(1024u32 * 1024 * 1024).to_le_bytes());
    assert!(decompress_with(&hostile, DecodeLimits::new(payload.len())).is_err());

    // Truncated header
    assert_eq!(
        decompress_with(&[2, 1, 0, 4], DecodeLimits::new(16)),
        Err(Error::InvalidHeader(HeaderError::Truncated { len: 4 }))
    );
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

    let decoded = decompress_with(&buf, DecodeLimits::new(nbytes)).unwrap();
    assert_eq!(decoded, expected);

    // Verify Chunk bounded max_block_len on multi-block chunk.
    let dec = Chunk::open(&buf, DecodeLimits::new(nbytes)).unwrap();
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
    let bstart = Header::LEN as u32 + 4;
    let frame_size = zstd_frame.len() as u32;
    let cbytes = bstart + 4 + frame_size;
    let mut zstd = vec![2, 1, BLOSC_NON_SPLIT | (COMP_ZSTD << 5), 1];
    for value in [nbytes, huge_blocksize, cbytes, bstart, frame_size] {
        zstd.extend_from_slice(&value.to_le_bytes());
    }
    zstd.extend_from_slice(&zstd_frame);

    let dec = Chunk::open(&zstd, DecodeLimits::new(64)).unwrap();
    assert_eq!(dec.nblocks(), 1);
    assert_eq!(
        dec.max_block_len(),
        64,
        "max_block_len must clamp to nbytes"
    );
    let mut out = vec![0u8; dec.max_block_len()];
    let mut scratch = Scratch::new();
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
    assert!(Chunk::open(&bad_memcpy, DecodeLimits::new(8)).is_err());

    // Blosc 1.x reserved delta flag (0x08) must be rejected consistently.
    let mut delta_frame = zstd.clone();
    delta_frame[2] |= BLOSC_DODELTA;
    assert!(Chunk::open(&delta_frame, DecodeLimits::new(64)).is_err());
    assert!(decompress_with(&delta_frame, DecodeLimits::new(64)).is_err());
}

#[test]
#[ignore = "manual benchmark requiring /tmp/blosc_bench/*.blosc fixtures"]
fn bench_blosc_throughput_4mb() {
    let dir = std::path::Path::new("/tmp/blosc_bench");
    for name in ["zstd", "lz4", "blosclz", "zlib"] {
        let enc = std::fs::read(dir.join(format!("{name}.blosc"))).unwrap();
        let expected = 1024 * 1024 * 4;
        for _ in 0..3 {
            let d = decompress_with(&enc, DecodeLimits::new(expected)).unwrap();
            assert_eq!(d.len(), expected);
        }
        let iters = 50usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let d = decompress_with(&enc, DecodeLimits::new(expected)).unwrap();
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
    for value in [1u32 << 30, 1 << 30, (1 << 30) + 16] {
        buf.extend_from_slice(&value.to_le_bytes());
    }
    buf.extend_from_slice(&[0u8; 4]);
    assert_eq!(
        decompress(&buf),
        Err(Error::DecodedLimitExceeded {
            declared: 1 << 30,
            limit: DecodeLimits::DEFAULT_MAX_DECODED_BYTES
        })
    );
    assert!(matches!(
        decompress_with(&buf, DecodeLimits::new(16)),
        Err(Error::DecodedLimitExceeded { limit: 16, .. })
    ));
}

/// Single-block, unsplit zstd frame around `zstd_frame` decoding to `nbytes` bytes.
#[cfg(feature = "zstd")]
fn zstd_chunk(zstd_frame: &[u8], nbytes: u32, typesize: u8, extra_flags: u8) -> Vec<u8> {
    let bstart = Header::LEN as u32 + 4;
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

#[cfg(feature = "zstd")]
#[test]
fn working_limit_is_enforced_before_allocation() {
    let buf = zstd_chunk(&zstd_rle_64(7), 64, 1, 0);
    let dec = Chunk::open(&buf, DecodeLimits::new(64)).unwrap();
    // 64 output bytes + fixed zstd codec workspace; no filter.
    let required = 64 + ZSTD_WORKSPACE_BYTES;
    assert_eq!(dec.working_bytes_estimate(), required);

    let tight = DecodeLimits::new(64).with_max_working_bytes(required - 1);
    assert_eq!(
        decompress_with(&buf, tight),
        Err(Error::WorkingLimitExceeded {
            required,
            limit: required - 1
        })
    );
    assert!(matches!(
        Chunk::open(&buf, tight),
        Err(Error::WorkingLimitExceeded { .. })
    ));
    assert!(matches!(
        Chunk::open_prefix(&buf, buf.len(), tight),
        Err(Error::WorkingLimitExceeded { .. })
    ));
    let exact = DecodeLimits::new(64).with_max_working_bytes(required);
    assert_eq!(decompress_with(&buf, exact).unwrap(), [7u8; 64]);

    // A shuffle filter adds one block of scratch to the estimate.
    let shuffled = zstd_chunk(&zstd_rle_64(7), 64, 4, BLOSC_DOSHUFFLE);
    let dec = Chunk::open(&shuffled, DecodeLimits::new(64)).unwrap();
    assert_eq!(dec.working_bytes_estimate(), required + 64);
}

/// Regression for #59: `default()` agrees with `new(DEFAULT_MAX_DECODED_BYTES)` and admits a
/// single-block 128 MiB shuffled zstd chunk.
#[cfg(feature = "zstd")]
#[test]
fn default_limits_match_new_and_admit_128_mib_shuffled_zstd() {
    let default = DecodeLimits::default();
    assert_eq!(
        default,
        DecodeLimits::new(DecodeLimits::DEFAULT_MAX_DECODED_BYTES)
    );
    let n = DecodeLimits::DEFAULT_MAX_DECODED_BYTES;
    let header = Header {
        nbytes: n,
        blocksize: n,
        ..Header::parse(&zstd_chunk(&zstd_rle_64(7), 64, 4, BLOSC_DOSHUFFLE)).unwrap()
    };
    let required = working_bytes_estimate(&header);
    assert!(required > n * 2);
    assert!(required <= default.max_working_bytes());
    assert!(Chunk::check_limits(&header, default).is_ok());
}

/// Regression for #59: a too-small `dst` is `OutputTooSmall` for the plain and `_with` forms.
#[test]
fn decompress_into_short_dst_is_output_too_small() {
    let mut buf = vec![2u8, 1, BLOSC_MEMCPYED, 1];
    for v in [6u32, 6, 22] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(b"abcdef");
    let want = Err(Error::OutputTooSmall { needed: 6, got: 5 });
    let mut out = [0u8; 5];
    assert_eq!(decompress_into(&buf, &mut out), want);
    assert_eq!(Scratch::new().decompress_into(&buf, &mut out), want);
    assert_eq!(
        Scratch::new().decompress_into_with(&buf, &mut out, DecodeLimits::default()),
        want
    );
}

#[cfg(feature = "zstd")]
#[test]
fn block_scratch_capacity_stays_bounded_by_max_block_len() {
    let buf = zstd_chunk(&zstd_rle_64(7), 64, 4, BLOSC_DOSHUFFLE);
    let dec = Chunk::open(&buf, DecodeLimits::new(64)).unwrap();
    let mut out = vec![0u8; dec.header().nbytes()];
    let mut scratch = Scratch::new();
    for j in 0..dec.nblocks() {
        let range = dec.block_range(j).unwrap();
        dec.decode_block_into(j, &mut out[range], &mut scratch)
            .unwrap();
    }
    assert_eq!(out, [7u8; 64]);
    assert!(scratch.block_scratch.capacity() <= dec.max_block_len());
}

#[cfg(feature = "zstd")]
#[test]
fn block_table_is_validated_before_output_allocation() {
    // Two 64-byte blocks; block 1's offset points past cbytes. Before the fix the whole output
    // was allocated and block 0 decoded before the bad offset was noticed.
    let frame = zstd_rle_64(1);
    let mut buf = vec![2, 1, BLOSC_NON_SPLIT | (COMP_ZSTD << 5), 1];
    let bstart = Header::LEN as u32 + 8;
    let cbytes = bstart + 4 + frame.len() as u32;
    for value in [128u32, 64, cbytes, bstart, cbytes + 100, frame.len() as u32] {
        buf.extend_from_slice(&value.to_le_bytes());
    }
    buf.extend_from_slice(&frame);
    let err = Chunk::open(&buf, DecodeLimits::new(128)).unwrap_err();
    assert_eq!(
        err,
        Error::Corrupt {
            block: Some(1),
            reason: "block offset outside the compressed payload"
        }
    );
    assert_eq!(decompress_with(&buf, DecodeLimits::new(128)), Err(err));
    // A prefix open validates per block instead: block 0 is fine, block 1 is not.
    let Ok(PrefixOpen::Ready(dec)) = Chunk::open_prefix(&buf, buf.len(), DecodeLimits::new(128))
    else {
        panic!("prefix open failed");
    };
    assert!(dec.block_available(0));
    assert!(!dec.block_available(1));
    assert_eq!(
        dec.decode_block_into(1, &mut [0; 64], &mut Scratch::new()),
        Err(err)
    );

    // A stream size that runs past cbytes is caught by the same pre-pass.
    let mut truncated = zstd_chunk(&frame, 64, 1, 0);
    let ct_pos = Header::LEN + 4;
    truncated[ct_pos..ct_pos + 4].copy_from_slice(&1000i32.to_le_bytes());
    assert!(matches!(
        Chunk::open(&truncated, DecodeLimits::new(64)),
        Err(Error::Corrupt {
            block: Some(0),
            reason: "truncated stream payload"
        })
    ));
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_window_and_content_size_are_bounded() {
    // Non-single-segment frame declaring a 128 MiB window (exponent 17) for a 64-byte stream:
    // the frame header validator rejects it before decoding.
    let mut huge_window = vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 17 << 3];
    huge_window.extend_from_slice(&[0x03, 0x02, 0, 9]); // last RLE block of 64 bytes
    let buf = zstd_chunk(&huge_window, 64, 1, 0);
    assert_eq!(
        decompress_with(&buf, DecodeLimits::new(64)),
        Err(Error::Codec {
            compressor: Compressor::Zstd,
            block: 0,
            reason: "zstd frame window exceeds stream cap",
        })
    );
    assert_eq!(
        crate::zstd::validate_frame_header(&huge_window, zstd_window_cap(64)),
        Err(crate::zstd::Error::WindowTooLarge)
    );
    // The same frame with a 1 KiB window decodes.
    huge_window[5] = 0;
    assert_eq!(
        decompress_with(&zstd_chunk(&huge_window, 64, 1, 0), DecodeLimits::new(64)).unwrap(),
        [9u8; 64]
    );

    // Declared content size must match the stream's decoded size.
    let mut wrong_fcs = zstd_rle_64(3);
    wrong_fcs[5] = 65;
    assert_eq!(
        decompress_with(&zstd_chunk(&wrong_fcs, 64, 1, 0), DecodeLimits::new(64)),
        Err(Error::Codec {
            compressor: Compressor::Zstd,
            block: 0,
            reason: "zstd frame content size does not match the stream size",
        })
    );
    assert_eq!(
        crate::zstd::validate_frame_header(&wrong_fcs, zstd_window_cap(64))
            .map(|h| h.content_size()),
        Ok(Some(65))
    );

    // Skippable frames are not zstd data frames.
    let mut skippable = vec![0x50, 0x2a, 0x4d, 0x18];
    skippable.extend_from_slice(&4u32.to_le_bytes());
    skippable.extend_from_slice(&[0; 4]);
    assert_eq!(
        decompress_with(&zstd_chunk(&skippable, 64, 1, 0), DecodeLimits::new(64)),
        Err(Error::Codec {
            compressor: Compressor::Zstd,
            block: 0,
            reason: "malformed zstd frame",
        })
    );
}

#[cfg(feature = "zstd")]
#[test]
fn version_policy_matches_c_blosc() {
    let good = zstd_chunk(&zstd_rle_64(5), 64, 1, 0);
    assert_eq!(
        decompress_with(&good, DecodeLimits::new(64)).unwrap(),
        [5u8; 64]
    );

    for version in [0u8, 1, 3, 0xff] {
        let mut buf = good.clone();
        buf[0] = version;
        let want = Err(Error::Unsupported(Unsupported::FormatVersion(version)));
        assert_eq!(decompress_with(&buf, DecodeLimits::new(64)), want);
        assert_eq!(
            Chunk::open_prefix(&buf, buf.len(), DecodeLimits::new(64)).map(|_| ()),
            want.map(|_: Vec<u8>| ())
        );
    }
    for versionlz in [0u8, 2, 0xff] {
        let mut buf = good.clone();
        buf[1] = versionlz;
        assert_eq!(
            decompress_with(&buf, DecodeLimits::new(64)),
            Err(Error::Unsupported(Unsupported::CodecVersion(versionlz)))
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
    assert_eq!(
        decompress(&memcpy),
        Err(Error::Unsupported(Unsupported::FormatVersion(1)))
    );

    // An empty buffer returns before any version check, as in c-blosc.
    let mut empty = vec![9, 9, 0, 1];
    for value in [0u32, 0, 16] {
        empty.extend_from_slice(&value.to_le_bytes());
    }
    assert_eq!(decompress(&empty).unwrap(), b"");
    assert_eq!(Header::parse(&empty).unwrap().encoding(), Encoding::Empty);

    // Unsupported sub-codecs are rejected when the header is parsed.
    let mut snappy = good.clone();
    snappy[2] = BLOSC_NON_SPLIT | (COMP_SNAPPY << 5);
    assert_eq!(
        Header::parse(&snappy),
        Err(Error::Unsupported(Unsupported::Snappy))
    );
    let mut unknown = good.clone();
    unknown[2] = BLOSC_NON_SPLIT | (6 << 5);
    assert_eq!(
        Chunk::open(&unknown, DecodeLimits::new(64)).map(|_| ()),
        Err(Error::Unsupported(Unsupported::UnknownCompressor(6)))
    );
}

#[test]
fn header_parse_needs_only_sixteen_bytes_and_rejects_bad_headers() {
    let chunk = two_block_verbatim_chunk();
    let header = Header::parse(&chunk[..Header::LEN]).unwrap();
    assert_eq!(header, Header::parse(&chunk).unwrap());
    assert_eq!(
        header.encoding(),
        Encoding::Compressed {
            compressor: Compressor::BloscLz,
            filter: Filter::None
        }
    );
    assert_eq!(
        (header.typesize(), header.nbytes(), header.blocksize()),
        (1, 16, 8)
    );
    assert_eq!(header.cbytes(), chunk.len());

    assert_eq!(
        Header::parse(&chunk[..15]),
        invalid(HeaderError::Truncated { len: 15 })
    );
    let with = |at: usize, bytes: &[u8]| {
        let mut buf = chunk.clone();
        buf[at..at + bytes.len()].copy_from_slice(bytes);
        Header::parse(&buf)
    };
    assert_eq!(with(3, &[0]), invalid(HeaderError::ZeroTypesize));
    assert_eq!(
        with(12, &15u32.to_le_bytes()),
        invalid(HeaderError::CbytesTooSmall { cbytes: 15 })
    );
    assert_eq!(
        with(8, &0u32.to_le_bytes()),
        invalid(HeaderError::ZeroBlocksize)
    );
    // 16 one-byte blocks need a 64-byte offset table, more than cbytes.
    assert_eq!(
        with(8, &1u32.to_le_bytes()),
        invalid(HeaderError::BlockTable)
    );
    assert_eq!(
        with(2, &[BLOSC_MEMCPYED]),
        invalid(HeaderError::StoredSizeMismatch {
            nbytes: 16,
            cbytes: chunk.len()
        })
    );
    assert_eq!(
        Chunk::open(&chunk[..chunk.len() - 1], DecodeLimits::new(16)).map(|_| ()),
        invalid(HeaderError::CbytesOutOfBounds {
            cbytes: chunk.len(),
            available: chunk.len() - 1
        })
    );

    // c-blosc applies byte-shuffle only above typesize 1; otherwise a bitshuffle flag wins.
    assert_eq!(
        with(2, &[BLOSC_DOSHUFFLE | BLOSC_DOBITSHUFFLE])
            .unwrap()
            .encoding(),
        Encoding::Compressed {
            compressor: Compressor::BloscLz,
            filter: Filter::BitShuffle
        }
    );
}

#[cfg(feature = "zstd")]
#[test]
fn block_range_is_checked() {
    let buf = zstd_chunk(&zstd_rle_64(5), 64, 1, 0);
    let dec = Chunk::open(&buf, DecodeLimits::new(64)).unwrap();
    assert_eq!(dec.block_range(0), Some(0..64));
    assert_eq!(dec.block_range(1), None);
    assert_eq!(dec.block_range(usize::MAX), None);
    assert!(dec.block_available(0));
    assert!(!dec.block_available(1));
    assert_eq!(
        dec.decode_block_into(1, &mut [0; 64], &mut Scratch::new()),
        Err(Error::BlockOutOfRange {
            index: 1,
            nblocks: 1
        })
    );
    assert_eq!(
        dec.decode_block_into(0, &mut [0; 63], &mut Scratch::new()),
        Err(Error::OutputTooSmall {
            needed: 64,
            got: 63
        })
    );

    let empty_frame = {
        let mut b = vec![2, 1, 0, 1];
        for value in [0u32, 0, 16] {
            b.extend_from_slice(&value.to_le_bytes());
        }
        b
    };
    let empty = Chunk::open(&empty_frame, DecodeLimits::new(0)).unwrap();
    assert_eq!(empty.nblocks(), 0);
    assert_eq!(empty.block_range(0), None);
    assert_eq!(empty.max_block_len(), 0);
    assert_eq!(empty.stored_bytes(), Some(&[][..]));
    assert_eq!(empty.decode_into(&mut [], &mut Scratch::new()), Ok(0));
}

#[test]
fn stored_chunks_decode_block_by_block() {
    let mut buf = vec![2u8, 1, BLOSC_MEMCPYED, 1];
    for v in [10u32, 4, 26] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(b"0123456789");
    let chunk = Chunk::open(&buf, DecodeLimits::new(10)).unwrap();
    assert_eq!(chunk.header().encoding(), Encoding::Stored);
    assert_eq!(chunk.nblocks(), 3);
    assert_eq!(chunk.block_range(2), Some(8..10));
    assert_eq!(chunk.stored_bytes(), Some(&b"0123456789"[..]));
    assert_eq!(chunk.working_bytes_estimate(), 10);
    let mut out = [0u8; 4];
    assert_eq!(
        chunk.decode_block_into(1, &mut out, &mut Scratch::new()),
        Ok(4)
    );
    assert_eq!(&out, b"4567");

    // From a prefix, only the blocks it covers are available, and there is no zero-copy view.
    let Ok(PrefixOpen::Ready(prefix)) =
        Chunk::open_prefix(&buf[..22], buf.len(), DecodeLimits::new(10))
    else {
        panic!("a stored chunk opens from its header");
    };
    assert_eq!(prefix.stored_bytes(), None);
    assert!(prefix.block_available(0));
    assert!(!prefix.block_available(1));
    assert_eq!(
        prefix.decode_block_into(1, &mut out, &mut Scratch::new()),
        Err(Error::OutOfPrefix {
            block: 1,
            available: 22
        })
    );
    let mut all = [0u8; 10];
    assert_eq!(
        prefix.decode_into(&mut all, &mut Scratch::new()),
        Err(Error::OutOfPrefix {
            block: 1,
            available: 22
        })
    );

    assert_eq!(decompress_into(&buf, &mut all), Ok(10));
    assert_eq!(&all, b"0123456789");
    assert_eq!(
        decompress_into(&buf, &mut all[..9]),
        Err(Error::OutputTooSmall { needed: 10, got: 9 })
    );
}

#[cfg(not(all(feature = "zlib", feature = "zstd")))]
#[test]
fn disabled_sub_codecs_are_unsupported_at_open() {
    for (compcode, compressor) in [(COMP_ZLIB, Compressor::Zlib), (COMP_ZSTD, Compressor::Zstd)] {
        if compressor.is_enabled() {
            continue;
        }
        let mut buf = vec![2, 1, BLOSC_NON_SPLIT | (compcode << 5), 1];
        for value in [8u32, 8, 32, 20, 8] {
            buf.extend_from_slice(&value.to_le_bytes());
        }
        buf.extend_from_slice(&[0; 8]);
        assert_eq!(
            Chunk::open(&buf, DecodeLimits::new(8)).map(|_| ()),
            Err(Error::Unsupported(Unsupported::CodecDisabled(compressor)))
        );
    }
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_estimate_covers_scratch_and_literals_buffer() {
    let estimate = codec_workspace_bytes(Compressor::Zstd, 8usize << 20);
    assert!(
        estimate >= core::mem::size_of::<crate::zstd::ZstdScratch>() + crate::zstd::MAX_BLOCK_SIZE
    );
}

#[test]
fn open_prefix_rejects_delta_flag_like_open() {
    let mut buf = vec![2u8, 1, BLOSC_DODELTA, 1];
    for v in [8u32, 8, 16 + 4 + 8] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&[16 + 4, 0, 0, 0]);
    buf.extend_from_slice(&[8, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
    let want = Error::Unsupported(Unsupported::DeltaFilter);
    let full = Chunk::open(&buf, DecodeLimits::new(64));
    assert_eq!(full.map(|_| ()), Err(want));
    let prefix = Chunk::open_prefix(&buf, buf.len(), DecodeLimits::new(64));
    assert_eq!(prefix.map(|_| ()), Err(want));
    // Also from a prefix that would otherwise be too short for the block table.
    let prefix = Chunk::open_prefix(&buf[..17], buf.len(), DecodeLimits::new(64));
    assert_eq!(prefix.map(|_| ()), Err(want));
}

fn invalid<T>(e: HeaderError) -> Result<T, Error> {
    Err(Error::InvalidHeader(e))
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
    let Ok(PrefixOpen::Ready(dec)) =
        Chunk::open_prefix(&buf[..prefix_len], full, DecodeLimits::new(16))
    else {
        panic!("prefix covers the block table");
    };
    assert_eq!(dec.header().cbytes(), full);
    assert_eq!(dec.header(), &Header::parse(&buf).unwrap());
    assert!(dec.block_available(0));
    assert!(!dec.block_available(1));
    let mut out = [0u8; 8];
    dec.decode_block_into(0, &mut out, &mut Scratch::new())
        .unwrap();
    assert_eq!(out, [1u8; 8]);
    assert_eq!(
        dec.decode_block_into(1, &mut out, &mut Scratch::new()),
        Err(Error::OutOfPrefix {
            block: 1,
            available: prefix_len
        })
    );

    let whole = Chunk::open(&buf, DecodeLimits::new(16)).unwrap();
    assert_eq!(whole.header().cbytes(), full);
    assert!(whole.block_available(1));
}

#[test]
fn open_prefix_asks_for_exactly_the_bytes_it_needs() {
    let buf = two_block_verbatim_chunk();
    let limits = DecodeLimits::new(16);
    for len in 0..Header::LEN {
        assert!(matches!(
            Chunk::open_prefix(&buf[..len], buf.len(), limits),
            Ok(PrefixOpen::NeedMore { min_len: 16 })
        ));
    }
    // Header present, two-entry block table not yet.
    for len in Header::LEN..Header::LEN + 8 {
        assert!(matches!(
            Chunk::open_prefix(&buf[..len], buf.len(), limits),
            Ok(PrefixOpen::NeedMore { min_len: 24 })
        ));
    }
    assert!(matches!(
        Chunk::open_prefix(&buf[..24], buf.len(), limits),
        Ok(PrefixOpen::Ready(_))
    ));
    // Limits are enforced as soon as the header is known.
    assert!(matches!(
        Chunk::open_prefix(&buf[..16], buf.len(), DecodeLimits::new(15)),
        Err(Error::DecodedLimitExceeded {
            declared: 16,
            limit: 15
        })
    ));
    // Invalid headers are errors, not requests for more data.
    assert_eq!(
        Chunk::open_prefix(&buf, buf.len() - 1, limits).map(|_| ()),
        invalid(HeaderError::CbytesOutOfBounds {
            cbytes: buf.len(),
            available: buf.len() - 1
        })
    );
    assert_eq!(
        Chunk::open_prefix(&buf[..8], 8, limits).map(|_| ()),
        invalid(HeaderError::Truncated { len: 8 })
    );
    let mut zero_typesize = buf.clone();
    zero_typesize[3] = 0;
    assert_eq!(
        Chunk::open_prefix(&zero_typesize, buf.len(), limits).map(|_| ()),
        invalid(HeaderError::ZeroTypesize)
    );
    // A stream that runs past cbytes is corrupt, not out of the prefix.
    let mut overlong = buf.clone();
    overlong[36..40].copy_from_slice(&9u32.to_le_bytes());
    let Ok(PrefixOpen::Ready(dec)) = Chunk::open_prefix(&overlong[..24], buf.len(), limits) else {
        panic!("prefix covers the block table");
    };
    assert_eq!(
        dec.decode_block_into(1, &mut [0; 8], &mut Scratch::new()),
        Err(Error::OutOfPrefix {
            block: 1,
            available: 24
        })
    );
    let Ok(PrefixOpen::Ready(dec)) = Chunk::open_prefix(&overlong, buf.len(), limits) else {
        panic!("prefix covers the block table");
    };
    assert_eq!(
        dec.decode_block_into(1, &mut [0; 8], &mut Scratch::new()),
        Err(Error::Corrupt {
            block: Some(1),
            reason: "truncated stream payload"
        })
    );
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

    let dec = Chunk::open(&buf, DecodeLimits::new(bsize)).unwrap();
    let mut out = vec![0xAAu8; bsize];
    let err = dec.decode_block_into(0, &mut out, &mut Scratch::new());
    assert_eq!(
        err,
        Err(Error::Codec {
            compressor: Compressor::BloscLz,
            block: 0,
            reason: "decoded length mismatch",
        })
    );
    // Preflight catches the short literal-only stream before writing stream 0.
    assert!(
        out.iter().all(|&b| b == 0xAA),
        "out_block was partially written"
    );

    assert_eq!(dec.working_bytes_estimate(), bsize);
}

#[test]
fn unfiltered_split_streams_decode_without_scratch() {
    // One zero run, one verbatim stream, and one literal followed by a 127-byte match.
    let mut buf = vec![2, 1, 0, 3];
    for v in [384u32, 384, 20 + 12 + 128 + 5, 20, 0, 128] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&[0x11; 128]);
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&[0, 0x22, 0xe0, 118, 0]);

    let limits = DecodeLimits::new(384).with_max_working_bytes(384);
    let dec = Chunk::open(&buf, limits).unwrap();
    assert_eq!(dec.header().block_working_bytes_estimate(), 0);
    let mut scratch = Scratch::new();
    let mut out = [0xaa; 384];
    assert_eq!(dec.decode_block_into(0, &mut out, &mut scratch), Ok(384));
    assert_eq!(scratch.allocated_bytes(), 0);
    assert_eq!(&out[..128], &[0; 128]);
    assert_eq!(&out[128..256], &[0x11; 128]);
    assert_eq!(&out[256..], &[0x22; 128]);
}

#[test]
fn oversized_output_allocation_is_an_error_not_a_panic() {
    // On 32-bit targets a `u32` nbytes above `isize::MAX` passes the caller's limit but cannot
    // be a `Vec`; the allocation helper must report it instead of panicking.
    assert_eq!(
        alloc_output(usize::MAX),
        Err(Error::DecodedLimitExceeded {
            declared: usize::MAX,
            limit: isize::MAX as usize
        })
    );
    assert_eq!(alloc_output(5).unwrap(), [0u8; 5]);
}

/// `zstd_rle_64(7)` with the content-checksum flag set and `checksum` appended.
#[cfg(feature = "zstd")]
fn zstd_rle_64_checksummed(checksum: [u8; 4]) -> Vec<u8> {
    let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0x24, 64, 0x03, 0x02, 0, 7];
    frame.extend_from_slice(&checksum);
    frame
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_content_checksum_is_verified() {
    // xxh64 of 64 bytes of 0x07, low 32 bits, little endian.
    let good = zstd_rle_64_checksummed([0x95, 0x92, 0xe5, 0x39]);
    assert_eq!(
        decompress_with(&zstd_chunk(&good, 64, 1, 0), DecodeLimits::new(64)).unwrap(),
        [7u8; 64]
    );
    let bad = zstd_rle_64_checksummed([0, 0, 0, 0]);
    assert_eq!(
        decompress_with(&zstd_chunk(&bad, 64, 1, 0), DecodeLimits::new(64)),
        Err(Error::Codec {
            compressor: Compressor::Zstd,
            block: 0,
            reason: "zstd content checksum mismatch",
        })
    );
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_trailing_bytes_and_second_frame_are_rejected() {
    let mut frame = zstd_rle_64(7).to_vec();
    frame.extend_from_slice(&zstd_rle_64(9));
    assert!(matches!(
        decompress_with(&zstd_chunk(&frame, 64, 1, 0), DecodeLimits::new(64)),
        Err(Error::Codec { .. })
    ));
    let mut junk = zstd_rle_64(7).to_vec();
    junk.push(0);
    assert!(matches!(
        decompress_with(&zstd_chunk(&junk, 64, 1, 0), DecodeLimits::new(64)),
        Err(Error::Codec { .. })
    ));
}

#[cfg(feature = "zlib")]
#[test]
fn zlib_trailing_bytes_are_rejected() {
    let stream = [120u8, 156, 99, 101, 165, 12, 0, 0, 40, 224, 1, 65];
    let mut out = [0u8; 64];
    let mut codecs = CodecScratch::default();
    assert_eq!(inflate_zlib_into(&stream, &mut out, &mut codecs), Ok(64));
    assert_eq!(out, [5u8; 64]);
    let mut padded = stream.to_vec();
    padded.push(0);
    assert_eq!(
        inflate_zlib_into(&padded, &mut out, &mut codecs),
        Err("malformed zlib stream")
    );
}

#[test]
fn scratch_traits_and_reusable_entry_points() {
    fn assert_traits<T: Send + Sync + fmt::Debug + Default>() {}
    assert_traits::<Scratch>();

    let mut stored = vec![2u8, 1, BLOSC_MEMCPYED, 1];
    for v in [6u32, 6, 22] {
        stored.extend_from_slice(&v.to_le_bytes());
    }
    stored.extend_from_slice(b"abcdef");

    let mut scratch = Scratch::new();
    assert_eq!(scratch.allocated_bytes(), 0);
    let mut out = [0u8; 8];
    assert_eq!(scratch.decompress_into(&stored, &mut out), Ok(6));
    assert_eq!(&out[..6], b"abcdef");
    assert_eq!(scratch.allocated_bytes(), 0);

    // `Scratch::decompress` and `Scratch::decompress_with` decode into an owned `Vec<u8>`.
    assert_eq!(scratch.decompress(&stored), Ok(b"abcdef".to_vec()));
    assert_eq!(
        scratch.decompress_with(&stored, DecodeLimits::new(16)),
        Ok(b"abcdef".to_vec())
    );
    assert_eq!(
        scratch.decompress_with(&stored, DecodeLimits::new(5)),
        Err(Error::DecodedLimitExceeded {
            declared: 6,
            limit: 5,
        })
    );
    // The shared fallible reservation path used by both stored and compressed outputs returns
    // `DecodedLimitExceeded` instead of aborting when an allocation cannot be satisfied.
    assert_eq!(
        reserve_output(usize::MAX),
        Err(Error::DecodedLimitExceeded {
            declared: usize::MAX,
            limit: isize::MAX as usize,
        })
    );

    // `Scratch::decompress_into` derives decoded limit from `dst.len()`.
    assert_eq!(
        scratch.decompress_into(&stored, &mut out[..5]),
        Err(Error::OutputTooSmall { needed: 6, got: 5 })
    );

    // `Scratch::decompress_into_with` enforces explicit limits before `dst.len()`.
    assert_eq!(
        scratch.decompress_into_with(
            &stored,
            &mut out,
            DecodeLimits::new(6).with_max_working_bytes(4),
        ),
        Err(Error::WorkingLimitExceeded {
            required: 6,
            limit: 4,
        })
    );
    assert_eq!(
        scratch.decompress_into_with(&stored, &mut out[..5], DecodeLimits::new(16)),
        Err(Error::OutputTooSmall { needed: 6, got: 5 })
    );
    assert_eq!(
        scratch.decompress_into_with(&stored, &mut out, DecodeLimits::new(16)),
        Ok(6)
    );

    scratch.ensure_len(4096).unwrap();
    assert!(scratch.allocated_bytes() >= 4096);

    // `shrink_to` trims `block_scratch` down to `max_bytes` (or no-ops when already smaller).
    let before = scratch.allocated_bytes();
    scratch.shrink_to(before);
    assert_eq!(scratch.allocated_bytes(), before);
    scratch.shrink_to(256);
    assert!(scratch.block_scratch.capacity() <= 256);
    scratch.shrink_to(0);
    assert_eq!(scratch.block_scratch.capacity(), 0);

    // `clear` releases everything (`allocated_bytes() == 0`).
    scratch.ensure_len(128).unwrap();
    assert!(scratch.allocated_bytes() >= 128);
    scratch.clear();
    assert_eq!(scratch.allocated_bytes(), 0);

    let dbg = alloc::format!("{scratch:?}");
    assert!(dbg.contains("Scratch"));
}

#[test]
fn split_all_zero_and_all_verbatim_skip_block_scratch_allocation() {
    // 1) Split shuffle block (typesize=4, 512 bytes = 128 elements) with all ZeroRun streams.
    let (typesize, bsize) = (4usize, 512usize);
    let bstart = 16 + 4;
    let cbytes = bstart + 4 * 4; // 4 stream headers, each ct=0
    let mut zero_buf = vec![2u8, 1, BLOSC_DOSHUFFLE | (COMP_LZ4 << 5), typesize as u8];
    for v in [bsize as u32, bsize as u32, cbytes as u32, bstart as u32] {
        zero_buf.extend_from_slice(&v.to_le_bytes());
    }
    for _ in 0..4 {
        zero_buf.extend_from_slice(&0i32.to_le_bytes());
    }
    let mut out = vec![0xFFu8; bsize];
    let mut scratch = Scratch::new();
    assert_eq!(scratch.decompress_into(&zero_buf, &mut out), Ok(bsize));
    assert!(out.iter().all(|&b| b == 0));
    assert_eq!(
        scratch.allocated_bytes(),
        0,
        "all-zero split block must not allocate block_scratch"
    );

    // 2) Split bitshuffle block (typesize=4, 512 bytes = 128 elements) with all Verbatim streams.
    let mut raw = vec![0u8; bsize];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = (i.wrapping_mul(37) ^ (i >> 3)) as u8;
    }
    let bstart = 16 + 4;
    let cbytes = bstart + 4 * (4 + 128);
    let mut verb_buf = vec![2u8, 1, BLOSC_DOSHUFFLE | (COMP_LZ4 << 5), typesize as u8];
    for v in [bsize as u32, bsize as u32, cbytes as u32, bstart as u32] {
        verb_buf.extend_from_slice(&v.to_le_bytes());
    }
    for plane in raw.chunks_exact(128) {
        verb_buf.extend_from_slice(&128i32.to_le_bytes());
        verb_buf.extend_from_slice(plane);
    }
    let mut expected = vec![0u8; bsize];
    unshuffle_slice(&raw, &mut expected, typesize);
    let mut scratch = Scratch::new();
    assert_eq!(scratch.decompress_into(&verb_buf, &mut out), Ok(bsize));
    assert_eq!(out, expected);
    assert_eq!(
        scratch.allocated_bytes(),
        0,
        "all-verbatim split block must not allocate block_scratch"
    );
}

#[cfg(all(feature = "zlib", feature = "zstd"))]
#[test]
fn scratch_recovers_cleanly_after_codec_errors_and_cross_codec_reuse() {
    let mut scratch = Scratch::new();
    let mut out = [0u8; 64];

    // Hostile zstd huge-window header must fail BEFORE allocating the cached zstd decoder.
    let mut huge_window = vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 17 << 3];
    huge_window.extend_from_slice(&[0x03, 0x02, 0, 9]);
    assert_eq!(
        scratch.decompress_into(&zstd_chunk(&huge_window, 64, 1, 0), &mut out),
        Err(Error::Codec {
            compressor: Compressor::Zstd,
            block: 0,
            reason: "zstd frame window exceeds stream cap",
        })
    );
    assert_eq!(
        scratch.allocated_bytes(),
        0,
        "rejected zstd header must not allocate cached FrameDecoder"
    );

    // Frame with an unsupported dictionary ID (`dict_id = 1`) must fail header validation
    // BEFORE allocating `ZstdScratch` or inflating `allocated_bytes()`.
    let dict_frame = [0x28u8, 0xb5, 0x2f, 0xfd, 0x21, 0x01, 64, 0x03, 0x02, 0, 9];
    assert_eq!(
        scratch.decompress_into(&zstd_chunk(&dict_frame, 64, 1, 0), &mut out),
        Err(Error::Codec {
            compressor: Compressor::Zstd,
            block: 0,
            reason: "zstd frame requires an unsupported dictionary",
        })
    );
    assert_eq!(
        scratch.allocated_bytes(),
        0,
        "failed first zstd reset must not inflate allocated_bytes"
    );

    // Bad zstd checksum -> then valid zstd checksum -> then trailing bytes -> then valid frame.
    let bad_cksum = zstd_chunk(&zstd_rle_64_checksummed([0, 0, 0, 0]), 64, 1, 0);
    let good_cksum = zstd_chunk(&zstd_rle_64_checksummed([0x95, 0x92, 0xe5, 0x39]), 64, 1, 0);
    let mut trailing = zstd_rle_64(11).to_vec();
    trailing.push(0xFF);
    let trailing_chunk = zstd_chunk(&trailing, 64, 1, 0);
    let good_plain = zstd_chunk(&zstd_rle_64(13), 64, 1, 0);

    assert!(scratch.decompress_into(&bad_cksum, &mut out).is_err());
    assert_eq!(scratch.decompress_into(&good_cksum, &mut out), Ok(64));
    assert_eq!(out, [7u8; 64]);
    assert!(scratch.decompress_into(&trailing_chunk, &mut out).is_err());
    assert_eq!(scratch.decompress_into(&good_plain, &mut out), Ok(64));
    assert_eq!(out, [13u8; 64]);

    // Reuse the SAME scratch for corrupt zlib, then valid zlib, then zstd again.
    let good_zlib_stream = [120u8, 156, 99, 101, 165, 12, 0, 0, 40, 224, 1, 65];
    let make_zlib_chunk = |stream: &[u8]| {
        let bstart = Header::LEN as u32 + 4;
        let slen = stream.len() as u32;
        let cbytes = bstart + 4 + slen;
        let mut buf = vec![2u8, 1, BLOSC_NON_SPLIT | (COMP_ZLIB << 5), 1];
        for v in [64u32, 64, cbytes, bstart, slen] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(stream);
        buf
    };
    let mut corrupt_zlib = good_zlib_stream.to_vec();
    corrupt_zlib[3] ^= 0xFF;
    assert!(
        scratch
            .decompress_into(&make_zlib_chunk(&corrupt_zlib), &mut out)
            .is_err()
    );
    assert_eq!(
        scratch.decompress_into(&make_zlib_chunk(&good_zlib_stream), &mut out),
        Ok(64)
    );
    assert_eq!(out, [5u8; 64]);
    assert_eq!(scratch.decompress_into(&good_cksum, &mut out), Ok(64));
    assert_eq!(out, [7u8; 64]);
    assert!(scratch.allocated_bytes() > ZLIB_WORKSPACE_BYTES);

    // `shrink_to` trims `block_scratch` while preserving cached `zlib` and `zstd` states.
    scratch.ensure_len(8192).unwrap();
    assert!(scratch.allocated_bytes() >= 8192 + ZLIB_WORKSPACE_BYTES + ZSTD_WORKSPACE_BYTES);
    scratch.shrink_to(0);
    assert_eq!(
        scratch.allocated_bytes(),
        ZLIB_WORKSPACE_BYTES + ZSTD_WORKSPACE_BYTES
    );
    assert_eq!(scratch.decompress_into(&good_cksum, &mut out), Ok(64));
    assert_eq!(out, [7u8; 64]);

    // `clear` releases both `block_scratch` and cached codec states.
    scratch.clear();
    assert_eq!(scratch.allocated_bytes(), 0);
    assert_eq!(scratch.decompress_into(&good_cksum, &mut out), Ok(64));
    assert_eq!(out, [7u8; 64]);
}

#[test]
fn blosclz_small_offsets_and_edge_cases() {
    // Empty input -> 0 bytes.
    assert_eq!(decompress_blosclz(&[], &mut []), Ok(0));

    // Exercise dist = 1, 2, 3, 4, 8 (both short <= 16 and long > 16 matches) and non-overlapping.
    for dist in [1usize, 2, 3, 4, 5, 8, 16, 20] {
        for match_len in [3usize, 8, 16, 40] {
            let mut src = Vec::new();
            // Initial literal run of `dist` bytes (ctrl = dist - 1).
            src.push((dist - 1) as u8);
            for i in 0..dist {
                src.push(0x30 + i as u8);
            }
            // Match token: length = match_len - 2, offset = dist - 1.
            let rem_len = match_len - 2;
            let ofs = dist - 1;
            if rem_len < 7 {
                src.push(((rem_len as u8) << 5) | ((ofs >> 8) as u8));
            } else {
                src.push((7u8 << 5) | ((ofs >> 8) as u8));
                let mut extra = rem_len - 7;
                while extra >= 255 {
                    src.push(255);
                    extra -= 255;
                }
                src.push(extra as u8);
            }
            src.push((ofs & 0xFF) as u8);
            // Trailing literal run of 20 bytes to exercise both slack and tail paths.
            src.push(19);
            src.extend_from_slice(&[0xEE; 20]);

            let mut expected = Vec::with_capacity(dist + match_len + 20);
            for i in 0..dist {
                expected.push(0x30 + i as u8);
            }
            for _ in 0..match_len {
                let b = expected[expected.len() - dist];
                expected.push(b);
            }
            expected.extend_from_slice(&[0xEE; 20]);

            let mut out = vec![0u8; expected.len()];
            assert_eq!(
                decompress_blosclz(&src, &mut out),
                Ok(expected.len()),
                "dist={dist} match_len={match_len}"
            );
            assert_eq!(out, expected, "dist={dist} match_len={match_len}");
        }
    }
}

#[cfg(feature = "zstd")]
#[test]
fn frame_prefix_ci_crash_input_respects_scratch_and_working_budget() {
    // Exact Blosc frame payload from the failing `fuzz-smoke` `frame_prefix` CI input
    // (`PARAMS_LEN = 18` all-zero prefix stripped): 4-block zstd bitshuffled chunk
    // (`nbytes = 1541, blocksize = 512, typesize = 8`).
    const FRAME: &[u8] = &[
        2, 1, 148, 8, 5, 6, 0, 0, 0, 2, 0, 0, 254, 0, 0, 0, 32, 0, 0, 0, 93, 0, 0, 0, 175, 0, 0, 0,
        245, 0, 0, 0, 57, 0, 0, 0, 40, 181, 47, 253, 96, 0, 1, 125, 1, 0, 68, 2, 11, 81, 26, 46,
        248, 170, 106, 142, 86, 104, 233, 27, 107, 155, 199, 218, 202, 247, 238, 5, 28, 220, 69,
        21, 61, 0, 16, 0, 0, 224, 71, 224, 0, 184, 255, 0, 3, 16, 0, 172, 170, 88, 112, 132, 39,
        78, 0, 0, 0, 40, 181, 47, 253, 96, 0, 1, 37, 2, 0, 100, 3, 44, 166, 54, 109, 224, 20, 95,
        77, 134, 252, 98, 120, 175, 49, 186, 64, 16, 229, 161, 141, 79, 39, 99, 113, 255, 27, 32,
        242, 15, 56, 3, 126, 255, 255, 223, 255, 15, 192, 252, 127, 255, 255, 255, 255, 15, 0, 0,
        128, 0, 240, 255, 255, 255, 0, 4, 0, 164, 64, 21, 172, 1, 192, 133, 185, 5, 10, 66, 0, 0,
        0, 40, 181, 47, 253, 96, 0, 1, 197, 1, 0, 164, 2, 173, 215, 186, 58, 106, 26, 126, 96, 173,
        118, 106, 80, 111, 171, 44, 129, 18, 191, 163, 196, 110, 2, 108, 96, 0, 0, 220, 192, 145,
        253, 147, 31, 0, 0, 0, 63, 0, 0, 0, 0, 255, 0, 4, 0, 133, 64, 133, 75, 149, 0, 218, 77, 6,
        202, 5, 0, 0, 0, 1, 2, 3, 4, 5,
    ];

    let limits = DecodeLimits::new(16 << 20);
    let full = decompress_with(FRAME, limits).unwrap();
    let dec = Chunk::open(FRAME, limits).unwrap();
    let nbytes = dec.header().nbytes();
    let estimate = dec.working_bytes_estimate();
    assert_eq!(nbytes, 1541);
    assert_eq!(dec.max_block_len(), 512);
    assert_eq!(full.len(), nbytes);
    assert!(estimate <= limits.max_working_bytes());

    let mut assembled = vec![0u8; nbytes];
    let mut scratch = Scratch::new();
    for j in (0..dec.nblocks()).rev() {
        let range = dec.block_range(j).unwrap();
        let written = dec
            .decode_block_into(j, &mut assembled[range.clone()], &mut scratch)
            .unwrap();
        assert_eq!(written, range.len());
        assert!(scratch.block_scratch.capacity() <= dec.max_block_len());
        assert!(scratch.allocated_bytes() <= estimate - nbytes);
        assert!(nbytes + scratch.allocated_bytes() <= estimate);
    }
    assert_eq!(assembled, full);
    // Cached zstd workspace is accounted for in `allocated_bytes()`, so it exceeds
    // `max_block_len()` (512 B) while staying strictly within `estimate - nbytes`.
    assert_eq!(
        scratch.allocated_bytes(),
        dec.max_block_len() + ZSTD_WORKSPACE_BYTES
    );

    // Prefix open at every prefix length that exposes the block table stays within budget.
    for cut in [32usize, 93, 175, 245, FRAME.len()] {
        let Ok(PrefixOpen::Ready(pdec)) = Chunk::open_prefix(&FRAME[..cut], FRAME.len(), limits)
        else {
            panic!("expected Ready at cut={cut}");
        };
        let mut pscratch = Scratch::new();
        let budget = pdec.working_bytes_estimate() - pdec.header().nbytes();
        for j in 0..pdec.nblocks() {
            let range = pdec.block_range(j).unwrap();
            let mut block = vec![0u8; range.len()];
            let res = pdec.decode_block_into(j, &mut block, &mut pscratch);
            if pdec.block_available(j) {
                assert_eq!(res, Ok(range.len()));
                assert_eq!(&block[..], &full[range]);
            } else {
                assert!(matches!(res, Err(Error::OutOfPrefix { .. })));
            }
            assert!(pscratch.block_scratch.capacity() <= pdec.max_block_len());
            assert!(pscratch.allocated_bytes() <= budget);
        }
    }
}

#[test]
fn standard_traits_const_limits_and_header_nblocks() {
    use core::hash::Hash;

    fn assert_hash_eq_copy<T: Copy + Eq + Hash>() {}
    fn assert_copy<T: Copy>() {}

    assert_hash_eq_copy::<Header>();
    assert_hash_eq_copy::<DecodeLimits>();
    assert_hash_eq_copy::<Error>();
    assert_hash_eq_copy::<HeaderError>();
    assert_hash_eq_copy::<Unsupported>();
    assert_hash_eq_copy::<Compressor>();
    assert_hash_eq_copy::<Filter>();
    assert_hash_eq_copy::<Encoding>();
    assert_copy::<Chunk<'_>>();
    assert_copy::<PrefixOpen<'_>>();

    // `DecodeLimits` constructors and accessors work in `const` context.
    const LIMITS: DecodeLimits = DecodeLimits::new(64 << 20).with_max_working_bytes(128 << 20);
    const MAX_DEC: usize = LIMITS.max_decoded_bytes();
    const MAX_WORK: usize = LIMITS.max_working_bytes();
    assert_eq!(MAX_DEC, 64 << 20);
    assert_eq!(MAX_WORK, 128 << 20);

    // `Header::nblocks()` is public and matches `Chunk::nblocks()`.
    let chunk_bytes = two_block_verbatim_chunk();
    let header = Header::parse(&chunk_bytes[..Header::LEN]).unwrap();
    assert_eq!(header.nblocks(), 2);
    let chunk = Chunk::open(&chunk_bytes, DecodeLimits::new(16)).unwrap();
    let chunk_copy = chunk; // proves `Chunk: Copy`
    assert_eq!(chunk.nblocks(), header.nblocks());
    assert_eq!(chunk_copy.nblocks(), 2);

    // `Filter` Display
    assert_eq!(alloc::format!("{}", Filter::None), "none");
    assert_eq!(alloc::format!("{}", Filter::Shuffle), "shuffle");
    assert_eq!(alloc::format!("{}", Filter::BitShuffle), "bitshuffle");
}

#[test]
fn ensure_len_propagates_capacity_overflow() {
    let mut scratch = Scratch::new();
    let too_large = (isize::MAX as usize) + 1;
    assert_eq!(
        scratch.ensure_len(too_large),
        Err(Error::WorkingLimitExceeded {
            required: too_large,
            limit: isize::MAX as usize,
        })
    );
    assert_eq!(scratch.block_scratch.capacity(), 0);
}

#[test]
fn small_trailing_block_does_not_allocate_max_block_len() {
    // Regression test: when `blocksize` exceeds `isize::MAX` on 32-bit targets (here ~2 GiB)
    // and decode limits are explicitly raised, decoding a small trailing block must size
    // `block_scratch` from the current block's `bsize` (or `needed` for verbatim bitshuffle),
    // not `self.max_block_len()`.
    let raised = DecodeLimits::new(u32::MAX as usize).with_max_working_bytes(usize::MAX);

    // 1. Verbatim bitshuffle trailing block with non-standard `typesize = 3`, `bsize = 24`.
    {
        let blocksize: u32 = 0x8000_0001; // divisible by 3, > i32::MAX
        let trailing: u32 = 24; // 8 elements of 3 bytes -> bitshuffled, needed = 24
        let nbytes = blocksize + trailing;
        let flags = BLOSC_DOBITSHUFFLE | BLOSC_NON_SPLIT;
        let bstart0: u32 = 24;
        let bstart1: u32 = 28; // block 0 is a 4-byte zero-run stream
        let cbytes: u32 = bstart1 + 4 + trailing;

        let mut buf = Vec::with_capacity(cbytes as usize);
        buf.extend_from_slice(&[2, 1, flags, 3]);
        buf.extend_from_slice(&nbytes.to_le_bytes());
        buf.extend_from_slice(&blocksize.to_le_bytes());
        buf.extend_from_slice(&cbytes.to_le_bytes());
        buf.extend_from_slice(&bstart0.to_le_bytes());
        buf.extend_from_slice(&bstart1.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // block 0: zero run
        buf.extend_from_slice(&trailing.to_le_bytes()); // block 1: verbatim
        let payload: Vec<u8> = (0..trailing as u8).collect();
        buf.extend_from_slice(&payload);

        let chunk = Chunk::open(&buf, raised).unwrap();
        assert_eq!(chunk.nblocks(), 2);
        assert_eq!(chunk.max_block_len(), blocksize as usize);
        assert_eq!(
            chunk.block_range(1).map(|r| r.len()),
            Some(trailing as usize)
        );

        let mut out = vec![0u8; trailing as usize];
        let mut scratch = Scratch::new();
        assert_eq!(chunk.decode_block_into(1, &mut out, &mut scratch), Ok(24));
        assert_eq!(scratch.block_scratch.capacity(), trailing as usize);
    }

    // 2. Staged compressed-shuffle trailing block (`typesize = 4`, `bsize = 16`).
    {
        let blocksize: u32 = 0x8000_0000; // divisible by 4, > i32::MAX
        let trailing: u32 = 16; // 4 elements of 4 bytes; partial trailing block is unsplit
        let nbytes = blocksize + trailing;
        let flags = BLOSC_DOSHUFFLE | BLOSC_NON_SPLIT;
        // BloscLZ stream decoding to 16 bytes of 0x5A: 1 literal (0x5A) + match(len=15, dist=1).
        let blosclz_payload: [u8; 5] = [0x00, 0x5A, 7 << 5, 6, 0];
        let bstart0: u32 = 24;
        let bstart1: u32 = 28; // block 0 is a 4-byte zero-run stream
        let cbytes: u32 = bstart1 + 4 + blosclz_payload.len() as u32;

        let mut buf = Vec::with_capacity(cbytes as usize);
        buf.extend_from_slice(&[2, 1, flags, 4]);
        buf.extend_from_slice(&nbytes.to_le_bytes());
        buf.extend_from_slice(&blocksize.to_le_bytes());
        buf.extend_from_slice(&cbytes.to_le_bytes());
        buf.extend_from_slice(&bstart0.to_le_bytes());
        buf.extend_from_slice(&bstart1.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // block 0: zero run
        buf.extend_from_slice(&(blosclz_payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&blosclz_payload);

        let chunk = Chunk::open(&buf, raised).unwrap();
        assert_eq!(chunk.nblocks(), 2);
        assert_eq!(chunk.max_block_len(), blocksize as usize);

        let mut out = vec![0u8; trailing as usize];
        let mut scratch = Scratch::new();
        assert_eq!(chunk.decode_block_into(1, &mut out, &mut scratch), Ok(16));
        assert_eq!(out, [0x5A; 16]);
        assert_eq!(scratch.block_scratch.capacity(), trailing as usize);
    }
}

#[test]
fn header_disjoint_block_slice_streaming_and_errors() {
    // 1. Empty chunk
    let mut empty = vec![2u8, 1, 0, 4];
    for v in [0u32, 0, 16] {
        empty.extend_from_slice(&v.to_le_bytes());
    }
    let hdr = Header::parse(&empty).unwrap();
    assert_eq!(hdr.nblocks(), 0);
    assert_eq!(hdr.max_block_len(), 0);
    assert_eq!(hdr.block_range(0), None);
    assert_eq!(hdr.block_table_range(), None);
    assert_eq!(hdr.block_working_bytes_estimate(), 0);
    assert!(matches!(
        hdr.block_compressed_offset(&[], 0),
        Err(Error::BlockOutOfRange {
            index: 0,
            nblocks: 0
        })
    ));
    assert!(matches!(
        hdr.decode_block_slice_into(0, &[], &mut [], &mut Scratch::new()),
        Err(Error::BlockOutOfRange {
            index: 0,
            nblocks: 0
        })
    ));

    // 2. Stored (memcpy'd) chunk with 2 blocks (4 + 2 bytes)
    let mut stored = vec![2u8, 1, BLOSC_MEMCPYED, 1];
    for v in [6u32, 4, 22] {
        stored.extend_from_slice(&v.to_le_bytes());
    }
    stored.extend_from_slice(b"abcdef");
    let hdr = Header::parse(&stored[..Header::LEN]).unwrap();
    assert_eq!(hdr.block_table_range(), None);
    assert_eq!(hdr.block_working_bytes_estimate(), 0);
    assert_eq!(hdr.block_compressed_range(&[], 0).unwrap(), 16..20);
    assert_eq!(hdr.block_compressed_range(&[], 1).unwrap(), 20..22);
    let mut out = [0u8; 4];
    let mut scratch = Scratch::new();
    // Truncated slice -> OutOfPrefix
    assert!(matches!(
        hdr.decode_block_slice_into(0, &stored[16..19], &mut out, &mut scratch),
        Err(Error::OutOfPrefix {
            block: 0,
            available: 3
        })
    ));
    assert_eq!(
        hdr.decode_block_slice_into(0, &stored[16..20], &mut out, &mut scratch),
        Ok((4, 4))
    );
    assert_eq!(&out[..4], b"abcd");
    assert_eq!(
        hdr.decode_block_slice_into(1, &stored[20..22], &mut out, &mut scratch),
        Ok((2, 2))
    );
    assert_eq!(&out[..2], b"ef");

    // 3. Compressed chunk: push-streaming partial block returns OutOfPrefix until complete,
    //    and consumes exact compressed bytes.
    let blocksize: u32 = 16;
    let nbytes: u32 = 32;
    let flags = BLOSC_DOSHUFFLE | BLOSC_NON_SPLIT;
    let blosclz_payload: [u8; 5] = [0x00, 0x5A, 7 << 5, 6, 0];
    let bstart0: u32 = 24;
    let bstart1: u32 = 28; // block 0 is a 4-byte zero-run stream
    let cbytes: u32 = bstart1 + 4 + blosclz_payload.len() as u32;
    let mut buf = Vec::with_capacity(cbytes as usize);
    buf.extend_from_slice(&[2, 1, flags, 4]);
    buf.extend_from_slice(&nbytes.to_le_bytes());
    buf.extend_from_slice(&blocksize.to_le_bytes());
    buf.extend_from_slice(&cbytes.to_le_bytes());
    buf.extend_from_slice(&bstart0.to_le_bytes());
    buf.extend_from_slice(&bstart1.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&(blosclz_payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(&blosclz_payload);

    let hdr = Header::parse(&buf[..Header::LEN]).unwrap();
    let table_range = hdr.block_table_range().unwrap();
    assert_eq!(table_range, 16..24);
    let table = &buf[table_range];
    assert_eq!(hdr.block_compressed_range(table, 0).unwrap(), 24..28);
    assert_eq!(
        hdr.block_compressed_range(table, 1).unwrap(),
        28..(cbytes as usize)
    );
    assert!(hdr.block_working_bytes_estimate() >= 16);

    // Truncated table -> OutOfPrefix
    assert!(matches!(
        hdr.block_compressed_range(&table[..4], 0),
        Err(Error::OutOfPrefix {
            block: 0,
            available: 4
        })
    ));

    // Corrupt offset in table -> Corrupt
    let mut bad_table = table.to_vec();
    bad_table[4..8].copy_from_slice(&(cbytes + 1).to_le_bytes());
    assert!(matches!(
        hdr.block_compressed_range(&bad_table, 0),
        Err(Error::Corrupt { block: Some(1), .. })
    ));

    // Push-streaming block 1 byte-by-byte
    let block1 = &buf[28..];
    let mut block_out = [0u8; 16];
    for len in 0..block1.len() {
        assert!(matches!(
            hdr.decode_block_slice_into(1, &block1[..len], &mut block_out, &mut scratch),
            Err(Error::OutOfPrefix { block: 1, .. })
        ));
    }
    assert_eq!(
        hdr.decode_block_slice_into(1, block1, &mut block_out, &mut scratch),
        Ok((16, block1.len()))
    );
    assert_eq!(block_out, [0x5A; 16]);

    // OutputTooSmall
    let mut tiny = [0u8; 8];
    assert!(matches!(
        hdr.decode_block_slice_into(1, block1, &mut tiny, &mut scratch),
        Err(Error::OutputTooSmall { needed: 16, got: 8 })
    ));
}

#[test]
fn batch_ranges_match_individual_reads_in_logical_order() {
    let mut bytes = vec![2, 1, BLOSC_NON_SPLIT, 1];
    for v in [64u32, 16, 80] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let header = Header::parse(&bytes).unwrap();
    let mut ranges = [0..0, 0..0, 0..0, 0..0];
    for offsets in [
        [32i32, 40, 40, 64],
        [64, 40, 32, 40],
        [64, 56, 48, 32],
        [32, 32, 80, 80],
    ] {
        let table: Vec<_> = offsets.into_iter().flat_map(i32::to_le_bytes).collect();
        header
            .block_compressed_ranges_into(&table, &mut ranges)
            .unwrap();
        for (j, range) in ranges.iter().enumerate() {
            assert_eq!(*range, header.block_compressed_range(&table, j).unwrap());
        }
    }
    assert!(matches!(
        header.block_compressed_ranges_into(&[], &mut ranges[..3]),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        header.block_compressed_ranges_into(&[32, 0, 0, 0], &mut ranges),
        Err(Error::OutOfPrefix { block: 1, .. })
    ));
    for invalid in [-1i32, 31, 81] {
        let mut table = [0u8; 16];
        table[..4].copy_from_slice(&invalid.to_le_bytes());
        assert!(matches!(
            header.block_compressed_ranges_into(&table, &mut ranges),
            Err(Error::Corrupt { block: Some(0), .. })
        ));
    }
    bytes[2] = BLOSC_MEMCPYED;
    bytes[8..12].copy_from_slice(&20u32.to_le_bytes());
    Header::parse(&bytes)
        .unwrap()
        .block_compressed_ranges_into(&[], &mut ranges)
        .unwrap();
    assert_eq!(ranges, [16..36, 36..56, 56..76, 76..80]);
    bytes[4..8].fill(0);
    Header::parse(&bytes)
        .unwrap()
        .block_compressed_ranges_into(&[], &mut [])
        .unwrap();
}

#[test]
fn decode_block_slice_and_prefix_reject_stream_exceeding_declared_cbytes() {
    // Blosc1 header: version=2, versionlz=1, flags=0 (no shuffle, blosclz), typesize=1,
    // nbytes=4, blocksize=4, cbytes=24 (16-byte header + 4-byte offset table + 4 bytes payload).
    // Supply a larger buffer containing an 8-byte verbatim stream `[4, 0, 0, 0, 1, 2, 3, 4]`
    // that extends 4 bytes past `cbytes = 24`.
    let mut chunk_buf = Vec::new();
    chunk_buf.extend_from_slice(&[2, 1, 0, 1]);
    chunk_buf.extend_from_slice(&4u32.to_le_bytes()); // nbytes
    chunk_buf.extend_from_slice(&4u32.to_le_bytes()); // blocksize
    chunk_buf.extend_from_slice(&24u32.to_le_bytes()); // cbytes
    chunk_buf.extend_from_slice(&20i32.to_le_bytes()); // block 0 offset = 20
    let block_slice = [4, 0, 0, 0, 1, 2, 3, 4];
    chunk_buf.extend_from_slice(&block_slice);

    let mut out = [0u8; 4];
    let mut scratch = Scratch::new();

    // Whole-chunk open validates envelopes and rejects the over-reading stream as Corrupt.
    assert!(matches!(
        Chunk::open(&chunk_buf, DecodeLimits::default()),
        Err(Error::Corrupt { block: Some(0), .. })
    ));

    // Prefix decode with trailing bytes past cbytes must agree.
    let PrefixOpen::Ready(prefix_chunk) =
        Chunk::open_prefix(&chunk_buf, chunk_buf.len(), DecodeLimits::default()).unwrap()
    else {
        panic!("expected PrefixOpen::Ready");
    };
    assert!(matches!(
        prefix_chunk.decode_block_into(0, &mut out, &mut scratch),
        Err(Error::Corrupt { block: Some(0), .. })
    ));

    // Disjoint block-slice decode with trailing bytes past cbytes must also agree.
    let header = Header::parse(&chunk_buf).unwrap();
    assert!(matches!(
        header.decode_block_slice_into(0, &block_slice, &mut out, &mut scratch),
        Err(Error::Corrupt { block: Some(0), .. })
    ));
}

fn stored_items_chunk(typesize: u8, blocksize: u32, data: &[u8]) -> Vec<u8> {
    let mut buf = vec![2u8, 1, BLOSC_MEMCPYED, typesize];
    for v in [data.len() as u32, blocksize, 16 + data.len() as u32] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(data);
    buf
}

#[test]
fn blocks_decode_in_reverse_and_in_parallel() {
    fn assert_traits<T: Copy + Send + Sync>() {}
    assert_traits::<Block<'_>>();

    let src = include_bytes!("../../tests/fixtures/blosc_reference/lz4_shuffle_i4_365_bs400.blosc");
    let expected = decompress(src).unwrap();
    let chunk = Chunk::open(src, DecodeLimits::default()).unwrap();
    let mut out = vec![0; expected.len()];
    let mut scratch = Scratch::new();
    for block in chunk.blocks().rev() {
        assert!(!block.is_empty());
        assert_eq!(block.len(), if block.index() == 3 { 260 } else { 400 });
        assert_eq!(
            block.decode_into(&mut out[block.range()], &mut scratch),
            Ok(block.len())
        );
    }
    assert_eq!(out, expected);

    out.fill(0);
    std::thread::scope(|scope| {
        for (block, dst) in chunk.blocks().zip(out.chunks_mut(chunk.max_block_len())) {
            scope.spawn(move || {
                assert_eq!(block.decode_into(dst, &mut Scratch::new()), Ok(dst.len()));
            });
        }
    });
    assert_eq!(out, expected);
}

#[test]
fn blocks_yields_copy_handles() {
    let buf = stored_items_chunk(1, 4, b"0123456789");
    let chunk = Chunk::open(&buf, DecodeLimits::new(10)).unwrap();
    let blocks: Vec<_> = chunk.blocks().collect();
    assert_eq!(blocks.len(), 3);
    assert_eq!(chunk.blocks().len(), 3);
    let mut out = vec![0u8; 10];
    let mut scratch = Scratch::new();
    for (i, b) in blocks.iter().enumerate() {
        let b2 = *b; // Copy
        assert_eq!(b2.index(), i);
        assert_eq!(b.range(), chunk.block_range(i).unwrap());
        assert_eq!(
            b.decode_into(&mut out[b.range()], &mut scratch),
            Ok(b.range().len())
        );
    }
    assert_eq!(&out, b"0123456789");
    let mut small = [0u8; 1];
    assert_eq!(
        blocks[0].decode_into(&mut small, &mut scratch),
        Err(Error::OutputTooSmall { needed: 4, got: 1 })
    );
}

#[test]
fn decode_items_into_cases() {
    // typesize 2, blocksize 4 bytes (2 items), 5 items => blocks of 4,4,2 bytes.
    let buf = stored_items_chunk(2, 4, b"aabbccddee");
    let chunk = Chunk::open(&buf, DecodeLimits::new(10)).unwrap();
    let mut s = Scratch::new();
    let mut out = [0u8; 10];

    // single block, exact
    assert_eq!(chunk.decode_items_into(2..4, &mut out, &mut s), Ok(4));
    assert_eq!(&out[..4], b"ccdd");
    // within a single block (partial)
    assert_eq!(chunk.decode_items_into(1..2, &mut out, &mut s), Ok(2));
    assert_eq!(&out[..2], b"bb");
    // spanning multiple blocks with partial ends
    assert_eq!(chunk.decode_items_into(1..5, &mut out, &mut s), Ok(8));
    assert_eq!(&out[..8], b"bbccddee");
    // whole chunk
    assert_eq!(chunk.decode_items_into(0..5, &mut out, &mut s), Ok(10));
    assert_eq!(&out, b"aabbccddee");
    // empty ranges (including at the end)
    assert_eq!(chunk.decode_items_into(3..3, &mut [], &mut s), Ok(0));
    assert_eq!(chunk.decode_items_into(5..5, &mut [], &mut s), Ok(0));
    // out of bounds
    assert!(matches!(
        chunk.decode_items_into(0..6, &mut out, &mut s),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        chunk.decode_items_into(6..6, &mut out, &mut s),
        Err(Error::InvalidArgument(_))
    ));
    #[allow(clippy::reversed_empty_ranges)]
    let rev = 3..2;
    assert!(matches!(
        chunk.decode_items_into(rev, &mut out, &mut s),
        Err(Error::InvalidArgument(_))
    ));
    // short dst
    assert_eq!(
        chunk.decode_items_into(1..5, &mut out[..7], &mut s),
        Err(Error::OutputTooSmall { needed: 8, got: 7 })
    );
}

#[test]
fn decode_items_into_empty_chunk() {
    let mut buf = vec![2u8, 1, BLOSC_MEMCPYED, 4];
    for v in [0u32, 4, 16] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let chunk = Chunk::open(&buf, DecodeLimits::new(0)).unwrap();
    assert_eq!(chunk.blocks().count(), 0);
    assert_eq!(
        chunk.decode_items_into(0..0, &mut [], &mut Scratch::new()),
        Ok(0)
    );
    assert!(
        chunk
            .decode_items_into(0..1, &mut [0; 4], &mut Scratch::new())
            .is_err()
    );
}

#[test]
fn partial_item_buffer_growth_is_fallible() {
    let mut tmp = vec![1; 8];
    assert_eq!(
        grow_buffer(&mut tmp, usize::MAX),
        Err(Error::WorkingLimitExceeded {
            required: usize::MAX,
            limit: isize::MAX as usize,
        })
    );
    assert_eq!(tmp, [1; 8]);
}

#[test]
fn block_envelopes_stop_at_the_next_physical_offset() {
    for next in [25u32, 26, 32] {
        let mut buf = two_block_verbatim_chunk();
        buf[20..24].copy_from_slice(&next.to_le_bytes());
        // A valid zero run inside the first stream would otherwise be decoded again.
        buf[28..36].fill(0);
        assert!(matches!(decompress(&buf), Err(Error::Corrupt { .. })));
        let PrefixOpen::Ready(chunk) =
            Chunk::open_prefix(&buf[..28], buf.len(), DecodeLimits::default()).unwrap()
        else {
            panic!("complete table")
        };
        assert!(!chunk.block_available(0));
        assert!(matches!(
            chunk.decode_items_into(1..2, &mut [0], &mut Scratch::new()),
            Err(Error::Corrupt { block: Some(0), .. })
        ));
    }
}

#[test]
fn reordered_blocks_must_be_disjoint() {
    let mut buf = two_block_verbatim_chunk();
    buf[16..24].rotate_left(4);
    assert_eq!(decompress(&buf).unwrap(), [[2; 8], [1; 8]].concat());
    let PrefixOpen::Ready(chunk) =
        Chunk::open_prefix(&buf[..36], buf.len(), DecodeLimits::default()).unwrap()
    else {
        panic!("complete table")
    };
    assert!(!chunk.block_available(0));
    assert!(chunk.block_available(1));

    buf[24..28].copy_from_slice(&9u32.to_le_bytes());
    assert!(matches!(
        decompress(&buf),
        Err(Error::Corrupt { block: Some(1), .. })
    ));
    assert!(matches!(
        Chunk::open_prefix(&buf[..28], buf.len(), DecodeLimits::default()),
        Err(Error::Corrupt { block: Some(1), .. })
    ));
}
