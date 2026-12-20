use alloc::vec;
use alloc::vec::Vec;

use super::{
    Error, HUF_MAX_LOG, HUF_TABLE_SIZE, LITERALS_SLACK, LL_BASELINE, LL_DEFAULT_DIST,
    LL_EXTRA_BITS, LL_MAX_LOG, ML_BASELINE, ML_DEFAULT_DIST, ML_EXTRA_BITS, OF_DEFAULT_DIST,
    PREDEFINED_LL_TABLE, PREDEFINED_ML_TABLE, PREDEFINED_OF_TABLE, SeqFseEntry, SeqKind, SeqLimits,
    ZstdScratch, build_const_seq_fse, build_fse_table, copy_match_short_offset,
    decode_huffman_tree, decompress_capped, decompress_frames_capped, decompress_frames_into,
    decompress_into, decompress_prefix_into, execute_sequences, huf_decode_1stream,
    validate_frame_header, xxh64,
};

/// Helper: build a single-segment Zstd frame with optional checksum from raw block bytes.
fn make_frame(content_size: usize, checksum: Option<u32>, blocks: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    let ck_bit = if checksum.is_some() { 0x04 } else { 0x00 };
    if content_size < 256 {
        out.push(0x20 | ck_bit); // single_segment, fcs_flag=0 (1 byte)
        out.push(content_size as u8);
    } else if content_size < 65536 + 256 {
        out.push(0x60 | ck_bit); // single_segment, fcs_flag=1 (2 bytes + 256)
        out.extend_from_slice(&((content_size - 256) as u16).to_le_bytes());
    } else {
        out.push(0xA0 | ck_bit); // single_segment, fcs_flag=2 (4 bytes)
        out.extend_from_slice(&(content_size as u32).to_le_bytes());
    }
    out.extend_from_slice(blocks);
    if let Some(ck) = checksum {
        out.extend_from_slice(&ck.to_le_bytes());
    }
    out
}

fn push_block_header(buf: &mut Vec<u8>, last: bool, block_type: u8, size: usize) {
    let bh = (u32::from(last)) | (u32::from(block_type) << 1) | ((size as u32) << 3);
    buf.push((bh & 0xFF) as u8);
    buf.push(((bh >> 8) & 0xFF) as u8);
    buf.push(((bh >> 16) & 0xFF) as u8);
}

/// Helper: build a backward bitstream from MSB-first bit chunks `(value, num_bits)`.
/// Encodes the chunks in forward order (the first chunk is read first by the decoder)
/// by writing bits in reverse order and appending the sentinel `1` bit at the top.
fn build_back_bitstream(chunks: &[(u32, u8)]) -> Vec<u8> {
    let mut bits = Vec::new();
    // Reverse order so the first chunk sits immediately below the sentinel bit.
    for &(val, nb) in chunks.iter().rev() {
        for i in 0..nb {
            bits.push(((val >> i) & 1) as u8);
        }
    }
    bits.push(1); // sentinel bit
    let mut out = vec![0u8; bits.len().div_ceil(8)];
    for (i, &b) in bits.iter().enumerate() {
        out[i >> 3] |= b << (i & 7);
    }
    out
}

fn decode_with_ruzstd(frame: &[u8]) -> Result<Vec<u8>, ()> {
    use ruzstd::io::Read;
    let mut dec = ruzstd::decoding::FrameDecoder::new();
    let mut cur = frame;
    dec.reset(&mut cur).map_err(|_| ())?;
    let mut out = Vec::new();
    dec.decode_blocks(&mut cur, ruzstd::decoding::BlockDecodingStrategy::All)
        .map_err(|_| ())?;
    let mut buf = [0u8; 4096];
    while dec.can_collect() > 0 {
        let n = dec.read(&mut buf).map_err(|_| ())?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
    }
    if let Some(stored) = dec.get_checksum_from_data()
        && dec.get_calculated_checksum() != Some(stored)
    {
        return Err(());
    }
    Ok(out)
}

/// Check that `frame` alone yields every proper prefix of its content `expected`.
fn check_prefixes(frame: &[u8], expected: &[u8]) {
    let mut scratch = ZstdScratch::new();
    for n in 0..expected.len() {
        let mut dst = vec![0xA5; n];
        let written = decompress_prefix_into(frame, &mut dst, usize::MAX, &mut scratch);
        assert_eq!(written, Ok(n), "n {n}");
        assert_eq!(dst, expected[..n], "n {n}");
    }
}

#[test]
fn xxh64_known_vectors() {
    // Reference values from xxHash specification (seed = 0).
    assert_eq!(xxh64(b"", 0), 0xEF46_DB37_51D8_E999);
    assert_eq!(xxh64(b"a", 0), 0xD24E_C4F1_A98C_6E5B);
    assert_eq!(xxh64(b"abc", 0), 0x44BC_2CF5_AD77_0999);
    assert_eq!(
        xxh64(b"0123456789abcdef0123456789abcdef", 0),
        0x642A_9495_8E71_E6C5
    );
    // 64 bytes of 0x07 (matches `zstd_rle_64_checksummed` in `blosc/tests.rs`).
    let ck = xxh64(&[7u8; 64], 0) as u32;
    assert_eq!(ck.to_le_bytes(), [0x95, 0x92, 0xE5, 0x39]);
}

#[test]
fn raw_rle_and_multi_block_frames_with_checksum() {
    let mut blocks = Vec::new();
    // Block 0: Raw (10 bytes)
    push_block_header(&mut blocks, false, 0, 10);
    blocks.extend_from_slice(b"0123456789");
    // Block 1: RLE (50 bytes of 'X')
    push_block_header(&mut blocks, false, 1, 50);
    blocks.push(b'X');
    // Block 2: Compressed with 0 sequences + Raw literals (5 bytes)
    let mut comp_blk = Vec::new();
    comp_blk.push(5 << 3); // Raw literals, size_format=0, regen=5
    comp_blk.extend_from_slice(b"HELLO");
    comp_blk.push(0); // 0 sequences
    push_block_header(&mut blocks, true, 2, comp_blk.len());
    blocks.extend_from_slice(&comp_blk);

    let mut expected = Vec::new();
    expected.extend_from_slice(b"0123456789");
    expected.extend_from_slice(&[b'X'; 50]);
    expected.extend_from_slice(b"HELLO");

    let ck = xxh64(&expected, 0) as u32;
    let frame = make_frame(expected.len(), Some(ck), &blocks);

    let mut scratch = ZstdScratch::new();
    let mut out = vec![0u8; expected.len()];
    let n = decompress_into(&frame, &mut out, 1024, &mut scratch).unwrap();
    assert_eq!(n, expected.len());
    assert_eq!(out, expected);
    assert_eq!(decode_with_ruzstd(&frame).unwrap(), expected);
    check_prefixes(&frame, &expected);

    // Corrupted checksum must fail with BadChecksum.
    let mut bad_ck = frame.clone();
    let last = bad_ck.len() - 1;
    bad_ck[last] ^= 0x01;
    assert_eq!(
        decompress_into(&bad_ck, &mut out, 1024, &mut scratch),
        Err(Error::BadChecksum)
    );
}

#[test]
fn crafted_repeat_offsets_and_rle_fse_modes() {
    // Craft a compressed block using RLE FSE tables to exercise:
    // - lit_len > 0 with offset_value == 1 (rep0)
    // - lit_len == 0 with offset_value == 3 (rep0 - 1)
    // - overlapping RLE match (offset == 1)
    // Sequence 0: lit_len=4 ("ABCD"), offset_value=4 (raw offset=1 -> rep=[1,1,4]), match_len=4 -> "ABCDDDDD"
    // Wait: to test rep0 - 1 safely (rep0 > 1), use raw offset = 4 first!
    // Block with 2 sequences using RLE LL=0? No, let's use Predefined FSE or RLE FSE:
    // With RLE FSE:
    //   LL = 0 (lit_len = 0), OF = 1 (offset_value = 2 + 1bit -> 2 or 3), ML = 0 (match_len = 3).
    // Start with a Raw block of "ABCDEFGH" (8 bytes) so rep = [1, 4, 8].
    // Seq 0 (lit_len=0, offset_value=2 -> idx=2 -> rep2=8, new rep=[8, 1, 4], ml=3 -> copies "ABC")
    // Seq 1 (lit_len=0, offset_value=3 -> idx=3 -> rep0-1=7, new rep=[7, 8, 1], ml=3 -> copies from pos 11-7=4: "EFG")
    // Seq 2 (lit_len=0, offset_value=1? OF=1 only emits 2..3, so use offset_value=2 -> idx=2 -> rep2=1, new rep=[1, 7, 8], ml=3 -> copies "GGG")
    let mut blocks = Vec::new();
    push_block_header(&mut blocks, false, 0, 8);
    blocks.extend_from_slice(b"ABCDEFGH");

    // Raw literals (regen=0), num_seq=3, modes=RLE/RLE/RLE (0x54), LL=0, OF=1, ML=0.
    let mut comp_blk = vec![0, 3, 0x54, 0, 1, 0];
    // Bitstream: initial states (0 bits each), then 1 extra bit per sequence:
    // seq0: 0 (of_val=2), seq1: 1 (of_val=3), seq2: 0 (of_val=2)
    let bs = build_back_bitstream(&[(0, 1), (1, 1), (0, 1)]);
    comp_blk.extend_from_slice(&bs);
    push_block_header(&mut blocks, true, 2, comp_blk.len());
    blocks.extend_from_slice(&comp_blk);

    let expected = b"ABCDEFGHABCEFGGGG";
    let frame = make_frame(expected.len(), None, &blocks);

    let mut scratch = ZstdScratch::new();
    let mut out = vec![0u8; expected.len()];
    let n = decompress_into(&frame, &mut out, 1024, &mut scratch).unwrap();
    assert_eq!(n, expected.len());
    assert_eq!(&out, expected);
    assert_eq!(decode_with_ruzstd(&frame).unwrap(), expected);
    check_prefixes(&frame, expected);

    // Now test rejecting `lit_len == 0 && offset_value == 3` when `rep0 == 1` (gives offset 0!).
    let mut bad_blocks = Vec::new();
    push_block_header(&mut bad_blocks, false, 0, 8);
    bad_blocks.extend_from_slice(b"ABCDEFGH");
    // 0 literals, 1 sequence, all RLE, LL=0, OF=1, ML=0.
    let mut bad_blk = vec![0, 1, 0x54, 0, 1, 0];
    bad_blk.extend_from_slice(&build_back_bitstream(&[(1, 1)])); // of_val=3 with lit_len=0 -> rep0-1 = 0!
    push_block_header(&mut bad_blocks, true, 2, bad_blk.len());
    bad_blocks.extend_from_slice(&bad_blk);
    let bad_frame = make_frame(11, None, &bad_blocks);
    let mut bad_out = vec![0u8; 11];
    assert_eq!(
        decompress_into(&bad_frame, &mut bad_out, 1024, &mut scratch),
        Err(Error::Malformed)
    );
}

#[test]
fn crafted_1stream_huffman_direct_weights_and_treeless_repeat() {
    // 2-symbol alphabet: sym 0 ('\0') weight=1 (code 0, 1 bit), sym 1 ('\x01') weight=1 (code 1, 1 bit).
    // Direct 4-bit weights header byte: 127 + 1 = 128 (1 explicit weight: w[0]=1; implicit w[1]=1).
    // 1-stream Huffman literals of 8 bytes: [0, 1, 0, 1, 1, 0, 1, 0].
    let lit_stream = build_back_bitstream(&[
        (0, 1),
        (1, 1),
        (0, 1),
        (1, 1),
        (1, 1),
        (0, 1),
        (1, 1),
        (0, 1),
    ]);
    let mut comp_lit_payload = Vec::new();
    comp_lit_payload.push(128); // direct weights, num_weights=1
    comp_lit_payload.push(0x10); // w[0]=1 in high nibble
    comp_lit_payload.extend_from_slice(&lit_stream);

    // Block 0: Compressed literals (type=2, size_format=0 -> 1 stream, 3-byte header) + 0 seqs
    let mut blk0 = Vec::new();
    let hdr0 = 2u32 | ((8u32) << 4) | ((comp_lit_payload.len() as u32) << 14);
    blk0.push((hdr0 & 0xFF) as u8);
    blk0.push(((hdr0 >> 8) & 0xFF) as u8);
    blk0.push(((hdr0 >> 16) & 0xFF) as u8);
    blk0.extend_from_slice(&comp_lit_payload);
    blk0.push(0); // 0 sequences

    // Block 1: Treeless literals (type=3, size_format=0 -> 1 stream) reusing Block 0's Huffman tree!
    let mut blk1 = Vec::new();
    let hdr1 = 3u32 | ((8u32) << 4) | ((lit_stream.len() as u32) << 14);
    blk1.push((hdr1 & 0xFF) as u8);
    blk1.push(((hdr1 >> 8) & 0xFF) as u8);
    blk1.push(((hdr1 >> 16) & 0xFF) as u8);
    blk1.extend_from_slice(&lit_stream);
    blk1.push(0); // 0 sequences

    let mut blocks = Vec::new();
    push_block_header(&mut blocks, false, 2, blk0.len());
    blocks.extend_from_slice(&blk0);
    push_block_header(&mut blocks, true, 2, blk1.len());
    blocks.extend_from_slice(&blk1);

    let expected = [0u8, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0];
    let frame = make_frame(expected.len(), None, &blocks);

    let mut scratch = ZstdScratch::new();
    let mut out = vec![0u8; expected.len()];
    let n = decompress_into(&frame, &mut out, 1024, &mut scratch).unwrap();
    assert_eq!(n, expected.len());
    assert_eq!(out, expected);
    assert_eq!(decode_with_ruzstd(&frame).unwrap(), expected);
    check_prefixes(&frame, &expected);

    // Ensure `huf_ready` does NOT leak into a subsequent frame: a frame starting with Treeless must fail!
    let mut leak_blocks = Vec::new();
    push_block_header(&mut leak_blocks, true, 2, blk1.len());
    leak_blocks.extend_from_slice(&blk1);
    let leak_frame = make_frame(8, None, &leak_blocks);
    let mut leak_out = vec![0u8; 8];
    assert_eq!(
        decompress_into(&leak_frame, &mut leak_out, 1024, &mut scratch),
        Err(Error::Malformed)
    );
    // ... including when it follows the tree-defining frame in a concatenation.
    let concatenated = [&frame[..], &leak_frame[..]].concat();
    let mut concat_out = vec![0u8; 24];
    assert_eq!(
        decompress_frames_into(&concatenated, &mut concat_out, 1024, &mut scratch),
        Err(Error::Malformed)
    );
}

#[test]
fn header_validation_and_malformed_edge_cases() {
    let mut scratch = ZstdScratch::new();
    let mut out = [0u8; 64];

    // Skippable frame rejected.
    let skippable = [0x50u8, 0x2A, 0x4D, 0x18, 0, 0, 0, 0];
    assert_eq!(
        validate_frame_header(&skippable, 1024),
        Err(Error::SkippableFrame)
    );

    // Reserved bit (0x08) set in frame header descriptor.
    let reserved_fhd = [0x28u8, 0xB5, 0x2F, 0xFD, 0x28, 4, 0x03, 0x00, 0x00];
    assert_eq!(
        validate_frame_header(&reserved_fhd, 1024),
        Err(Error::Malformed)
    );

    // Non-zero dictionary ID rejected, zero dictionary ID accepted.
    let nonzero_dict = [0x28u8, 0xB5, 0x2F, 0xFD, 0x21, 0x01, 4, 0x03, 0x00, 0x00];
    assert_eq!(
        validate_frame_header(&nonzero_dict, 1024),
        Err(Error::UnsupportedDictionary)
    );
    let zero_dict = [0x28u8, 0xB5, 0x2F, 0xFD, 0x21, 0x00, 4, 0x23, 0x00, 0x00, 7];
    let n = decompress_into(&zero_dict, &mut out, 1024, &mut scratch).unwrap();
    assert_eq!(n, 4);
    assert_eq!(&out[..4], &[7u8; 4]);

    // Window cap enforced.
    let big_window = [0x28u8, 0xB5, 0x2F, 0xFD, 0x00, 17 << 3, 0x03, 0x02, 0, 9];
    assert_eq!(
        validate_frame_header(&big_window, 1024),
        Err(Error::WindowTooLarge)
    );

    // OutputTooSmall when dst < content_size.
    let rle64 = [0x28u8, 0xB5, 0x2F, 0xFD, 0x20, 64, 0x03, 0x02, 0, 42];
    let mut tiny = [0u8; 16];
    assert_eq!(
        decompress_into(&rle64, &mut tiny, 1024, &mut scratch),
        Err(Error::OutputTooSmall)
    );

    // Trailing bytes rejected.
    let mut trailing = rle64.to_vec();
    trailing.push(0x00);
    assert_eq!(
        decompress_into(&trailing, &mut out, 1024, &mut scratch),
        Err(Error::TrailingData)
    );

    // Reserved block type (3) rejected.
    let bad_blk_type = [0x28u8, 0xB5, 0x2F, 0xFD, 0x20, 4, 0x07, 0x00, 0x00];
    assert_eq!(
        decompress_into(&bad_blk_type, &mut out, 1024, &mut scratch),
        Err(Error::Malformed)
    );

    // Every 1-byte and 2-byte input never panics.
    for b in 0..=255u8 {
        assert!(decompress_into(&[b], &mut out, 1024, &mut scratch).is_err());
        assert!(decompress_into(&[0x28, b], &mut out, 1024, &mut scratch).is_err());
    }
}

/// Deterministic test data of the given flavour: 0 = text-like, 1 = zeros, 2 = noise,
/// 3 = mixed runs/words/noise.
fn sample_data(len: usize, flavour: u32) -> Vec<u8> {
    const WORDS: [&[u8]; 8] = [
        b"zarr ",
        b"chunk ",
        b"blosc ",
        b"decode ",
        b"parquet ",
        b"page ",
        b"\n",
        b"0.125 ",
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(flavour);
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out = Vec::with_capacity(len + 64);
    while out.len() < len {
        let r = next();
        match (flavour, r % 16) {
            (1, _) => out.push(0),
            (2, _) => out.push(r as u8),
            (0, _) | (3, 2..) => out.extend_from_slice(WORDS[(r >> 8) as usize % WORDS.len()]),
            (_, 0) => out.extend(core::iter::repeat_n(
                (r >> 8) as u8,
                (r >> 16) as usize % 64,
            )),
            _ => out.extend((0..(r >> 16) % 32).map(|_| next() as u8)),
        }
    }
    out.truncate(len);
    out
}

fn ruzstd_compress(data: &[u8], level: ruzstd::encoding::CompressionLevel) -> Vec<u8> {
    ruzstd::encoding::compress_to_vec(data, level)
}

#[test]
fn roundtrip_ruzstd_encoded_frames_of_many_shapes() {
    use ruzstd::encoding::CompressionLevel;
    let mut scratch = ZstdScratch::new();
    for len in [0usize, 1, 7, 100, 4095, 70_000, 131_072 + 17, 400_000] {
        for flavour in 0..4 {
            let data = sample_data(len, flavour);
            for level in [CompressionLevel::Uncompressed, CompressionLevel::Fastest] {
                let frame = ruzstd_compress(&data, level);
                let ctx = (len, flavour);
                let header = validate_frame_header(&frame, usize::MAX).unwrap();
                if let Some(size) = header.content_size() {
                    assert_eq!(size, len as u64, "{ctx:?}");
                }

                let mut out = vec![0u8; len];
                let n = decompress_into(&frame, &mut out, usize::MAX, &mut scratch);
                assert_eq!(n, Ok(len), "{ctx:?}");
                assert_eq!(out, data, "{ctx:?}");
                assert_eq!(decode_with_ruzstd(&frame).unwrap(), data, "{ctx:?}");

                if len > 0 {
                    let mut short = vec![0u8; len - 1];
                    assert_eq!(
                        decompress_into(&frame, &mut short, usize::MAX, &mut scratch),
                        Err(Error::OutputTooSmall),
                        "{ctx:?}"
                    );
                }
                if header.window_size() > 0 {
                    let window = usize::try_from(header.window_size()).unwrap();
                    assert_eq!(
                        decompress_into(&frame, &mut out, window - 1, &mut scratch),
                        Err(Error::WindowTooLarge),
                        "{ctx:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn decompress_frames_into_concatenation_and_skippable_frames() {
    use ruzstd::encoding::CompressionLevel;
    let a = sample_data(5000, 0);
    let b = sample_data(140_000, 3);
    let frame_a = ruzstd_compress(&a, CompressionLevel::Fastest);
    let frame_b = ruzstd_compress(&b, CompressionLevel::Fastest);
    let skippable = |magic_low: u8, payload: &[u8]| {
        let mut f = vec![0x50 | magic_low, 0x2A, 0x4D, 0x18];
        f.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        f.extend_from_slice(payload);
        f
    };
    let src = [
        &skippable(0, b"metadata")[..],
        &frame_a,
        &skippable(0xF, b"")[..],
        &frame_b,
        &skippable(7, &[0xFF; 300])[..],
    ]
    .concat();

    let mut scratch = ZstdScratch::new();
    let mut out = vec![0u8; a.len() + b.len()];
    let n = decompress_frames_into(&src, &mut out, 1 << 20, &mut scratch).unwrap();
    assert_eq!(n, a.len() + b.len());
    assert_eq!(&out[..a.len()], &a[..]);
    assert_eq!(&out[a.len()..n], &b[..]);

    // Empty input decodes to nothing; skippable-only input too.
    assert_eq!(
        decompress_frames_into(&[], &mut out, 1 << 20, &mut scratch),
        Ok(0)
    );
    assert_eq!(
        decompress_frames_into(&skippable(1, b"x"), &mut out, 1 << 20, &mut scratch),
        Ok(0)
    );

    // Too little room for the second frame.
    let mut short = vec![0u8; a.len() + b.len() - 1];
    assert_eq!(
        decompress_frames_into(&src, &mut short, 1 << 20, &mut scratch),
        Err(Error::OutputTooSmall)
    );

    // Trailing bytes that are neither a frame nor a complete skippable frame.
    let with_tail = |tail: &[u8]| [&frame_a[..], tail].concat();
    let mut out_a = vec![0u8; a.len()];
    for (tail, err) in [
        (&[0u8, 1, 2][..], Error::Malformed),
        (&[1u8, 2, 3, 4][..], Error::BadMagic),
        (&skippable(2, b"abc")[..9], Error::Malformed),
        (&[0x28, 0xB5, 0x2F, 0xFD][..], Error::Malformed),
    ] {
        assert_eq!(
            decompress_frames_into(&with_tail(tail), &mut out_a, 1 << 20, &mut scratch),
            Err(err),
            "tail {tail:?}"
        );
    }

    // The single-frame API rejects concatenations and skippable frames.
    let two = [&frame_a[..], &frame_a[..]].concat();
    assert_eq!(
        decompress_into(&two, &mut out, 1 << 20, &mut scratch),
        Err(Error::TrailingData)
    );
    assert_eq!(
        decompress_into(&skippable(0, b"x"), &mut out, 1 << 20, &mut scratch),
        Err(Error::SkippableFrame)
    );
    assert_eq!(
        decompress_into(b"\x28\xB5\x2F\xFE....", &mut out, 1 << 20, &mut scratch),
        Err(Error::BadMagic)
    );
}

#[test]
fn frame_header_fields() {
    let magic = [0x28u8, 0xB5, 0x2F, 0xFD];
    let header = |rest: &[u8]| validate_frame_header(&[&magic[..], rest].concat(), usize::MAX);

    // Window descriptor (exponent 10, mantissa 3): 1 MiB + 3/8 MiB; no content size.
    let h = header(&[0x04, (10 << 3) | 3]).unwrap();
    assert_eq!(h.header_len(), 6);
    assert_eq!(h.window_size(), (1 << 20) + 3 * (1 << 17));
    assert_eq!(h.block_max_size(), 128 * 1024);
    assert_eq!(h.content_size(), None);
    assert!(h.has_checksum());

    // Single segment with a 2-byte content size (stored minus 256): window = content size.
    let h = header(&[0x60, 0x10, 0x00]).unwrap();
    assert_eq!((h.header_len(), h.content_size()), (7, Some(256 + 16)));
    assert_eq!((h.window_size(), h.block_max_size()), (272, 272));
    assert!(!h.has_checksum());

    // 8-byte content size with a window descriptor and a zero 4-byte dictionary ID.
    let h = header(&[0xC3, 0x00, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    assert_eq!(h.header_len(), 4 + 1 + 1 + 4 + 8);
    assert_eq!(h.content_size(), Some(0x0807_0605_0403_0201));
    assert_eq!(h.window_size(), 1024);

    // Truncated headers.
    for len in 0..6 {
        let bytes = [&magic[..], &[0x04, 0x50]].concat();
        assert_eq!(
            validate_frame_header(&bytes[..len], usize::MAX),
            Err(Error::Malformed),
            "len {len}"
        );
    }
}

#[test]
fn content_size_mismatch_is_reported() {
    // Declares 64 bytes but its only (RLE) block produces 60.
    let frame = [0x28u8, 0xB5, 0x2F, 0xFD, 0x20, 64, 0xE3, 0x01, 0, 7];
    let mut out = [0u8; 64];
    assert_eq!(
        decompress_into(&frame, &mut out, 1 << 20, &mut ZstdScratch::new()),
        Err(Error::ContentSizeMismatch)
    );
}

#[test]
fn error_and_scratch_traits() {
    for e in [
        Error::OutputTooSmall,
        Error::Malformed,
        Error::BadMagic,
        Error::SkippableFrame,
        Error::BadChecksum,
        Error::UnsupportedDictionary,
        Error::WindowTooLarge,
        Error::ContentSizeMismatch,
        Error::TrailingData,
    ] {
        let as_error: &dyn core::error::Error = &e;
        assert!(as_error.to_string().starts_with("zstd") || as_error.to_string().contains("zstd"));
    }

    // `Hash` on the public value types.
    let errors: std::collections::HashSet<Error> = [Error::Malformed, Error::Malformed].into();
    assert_eq!(errors.len(), 1);
    let rle = [0x28u8, 0xB5, 0x2F, 0xFD, 0x20, 4, 0x23, 0x00, 0x00, 7];
    let headers: std::collections::HashSet<_> = [rle, rle]
        .iter()
        .map(|f| validate_frame_header(f, 1024).unwrap())
        .collect();
    assert_eq!(headers.len(), 1);

    // A compressed block whose 200 literals are RLE-coded: they are decoded into the scratch's
    // literals buffer, which therefore allocates.
    let mut blk = vec![0x05 | (200 & 0xF) << 4, 200 >> 4, b'q', 0];
    let mut blocks = Vec::new();
    push_block_header(&mut blocks, true, 2, blk.len());
    blocks.append(&mut blk);
    let frame = make_frame(200, None, &blocks);
    let data = vec![b'q'; 200];

    let mut scratch = ZstdScratch::default();
    let mut out = vec![0u8; data.len()];
    decompress_into(&frame, &mut out, 1 << 20, &mut scratch).unwrap();
    assert_eq!(out, data);
    let warm = scratch.allocated_bytes();
    assert!(warm >= 200);
    assert!(format!("{scratch:?}").starts_with("ZstdScratch"));
    let mut cloned = scratch.clone();
    out.fill(0);
    decompress_into(&frame, &mut out, 1 << 20, &mut cloned).unwrap();
    assert_eq!(out, data);

    // `shrink_to` is a no-op at or above the current capacity, trims below it, and `0`
    // releases everything; the scratch stays usable throughout.
    scratch.shrink_to(warm);
    assert_eq!(scratch.allocated_bytes(), warm);
    scratch.shrink_to(100);
    assert!(scratch.allocated_bytes() <= 100);
    decompress_into(&frame, &mut out, 1 << 20, &mut scratch).unwrap();
    assert_eq!(out, data);
    scratch.shrink_to(0);
    assert_eq!(scratch.allocated_bytes(), 0);
    decompress_into(&frame, &mut out, 1 << 20, &mut scratch).unwrap();
    assert_eq!(out, data);
    scratch.clear();
    assert_eq!(scratch.allocated_bytes(), 0);
    decompress_into(&frame, &mut out, 1 << 20, &mut scratch).unwrap();
    assert_eq!(out, data);
}

/// Truncations and random byte corruptions of real frames must be rejected (or decode to
/// some output) without panicking, and never report more output than `dst` holds.
#[test]
fn hostile_mutations_never_panic() {
    use ruzstd::encoding::CompressionLevel;
    let mut scratch = ZstdScratch::new();
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut rand = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize
    };
    for (len, flavour, mutations) in [(3000, 0, 3000), (3000, 3, 3000), (150_000, 3, 150)] {
        let data = sample_data(len, flavour);
        let frame = ruzstd_compress(&data, CompressionLevel::Fastest);
        let mut out = vec![0u8; len + 64];
        for cut in 0..frame.len().min(512) {
            let truncated = &frame[..frame.len() - 1 - cut];
            assert!(decompress_into(truncated, &mut out, 1 << 20, &mut scratch).is_err());
        }
        let mut corrupted = frame.clone();
        for _ in 0..mutations {
            corrupted.copy_from_slice(&frame);
            for _ in 0..1 + rand() % 4 {
                let i = rand() % corrupted.len();
                corrupted[i] ^= 1 << (rand() % 8);
            }
            for n in [
                decompress_into(&corrupted, &mut out, 1 << 20, &mut scratch),
                decompress_frames_into(&corrupted, &mut out, 1 << 20, &mut scratch),
            ]
            .into_iter()
            .flatten()
            {
                assert!(n <= out.len());
            }
        }
        // The scratch is still fully usable afterwards.
        assert_eq!(
            decompress_into(&frame, &mut out[..len], 1 << 20, &mut scratch),
            Ok(len)
        );
        assert_eq!(&out[..len], &data[..]);
    }
}

/// Largest Zstandard block (`MAX_BLOCK_SIZE`).
const MAX_BLOCK: usize = super::MAX_BLOCK_SIZE;

/// Deterministic xorshift generator for the property tests below.
fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut state = seed | 1;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    }
}

/// One sequence to encode: `(lit_len, offset, match_len)` with a real (non-repeat) offset.
type Seq = (usize, usize, usize);

/// `(code, extra-bit count, extra-bit value)` of `value` in a baseline/extra-bits table.
fn length_code(baselines: &[u32], extra: &[u8], value: usize) -> (u8, u8, u32) {
    let code = baselines
        .iter()
        .rposition(|&b| b as usize <= value)
        .unwrap();
    let rem = (value - baselines[code] as usize) as u32;
    assert!(
        rem < 1 << extra[code],
        "{value} is not encodable with code {code}"
    );
    (code as u8, extra[code], rem)
}

/// A compressed block of raw literals `lits` and `seqs`, all three sequence tables in RLE mode
/// (so every sequence must use the same literal-length, offset and match-length codes).
fn raw_literals_rle_block(lits: &[u8], seqs: &[Seq]) -> Vec<u8> {
    let codes = |&(ll, of, ml): &Seq| {
        let ov = of + 3;
        let of_code = (usize::BITS - 1 - ov.leading_zeros()) as u8;
        (
            length_code(&LL_BASELINE, &LL_EXTRA_BITS, ll),
            (of_code, of_code, (ov - (1 << of_code)) as u32),
            length_code(&ML_BASELINE, &ML_EXTRA_BITS, ml),
        )
    };
    let (ll0, of0, ml0) = codes(&seqs[0]);
    let mut chunks = Vec::new();
    for seq in seqs {
        let (ll, of, ml) = codes(seq);
        assert_eq!(
            (ll.0, of.0, ml.0),
            (ll0.0, of0.0, ml0.0),
            "RLE mode needs equal codes"
        );
        // Offset, match-length, literal-length extra bits; RLE states use no bits.
        chunks.extend([(of.2, of.1), (ml.2, ml.1), (ll.2, ll.1)]);
    }
    let mut blk = Vec::new();
    assert!(lits.len() < 1 << 12);
    blk.extend_from_slice(&(((lits.len() as u16) << 4) | 0b0100).to_le_bytes());
    blk.extend_from_slice(lits);
    assert!(seqs.len() < 128);
    blk.extend([seqs.len() as u8, 0x54, ll0.0, of0.0, ml0.0]);
    blk.extend(build_back_bitstream(&chunks));
    blk
}

/// Execute `seqs` and the trailing literals on top of `prefix` the obvious way.
fn reference_output(prefix: &[u8], lits: &[u8], seqs: &[Seq]) -> Vec<u8> {
    let mut out = prefix.to_vec();
    let mut lit_pos = 0;
    for &(ll, of, ml) in seqs {
        out.extend_from_slice(&lits[lit_pos..lit_pos + ll]);
        lit_pos += ll;
        for _ in 0..ml {
            out.push(out[out.len() - of]);
        }
    }
    out.extend_from_slice(&lits[lit_pos..]);
    out
}

/// Decode `prefix` (a raw block) followed by `block`, check the result against the reference
/// model and `ruzstd`, and return the scratch used.
fn check_prefix_and_block(prefix: &[u8], lits: &[u8], seqs: &[Seq], block: &[u8]) -> ZstdScratch {
    let expected = reference_output(prefix, lits, seqs);
    let mut blocks = Vec::new();
    push_block_header(&mut blocks, false, 0, prefix.len());
    blocks.extend_from_slice(prefix);
    push_block_header(&mut blocks, true, 2, block.len());
    blocks.extend_from_slice(block);
    let frame = make_frame(expected.len(), Some(xxh64(&expected, 0) as u32), &blocks);

    let mut scratch = ZstdScratch::new();
    // Exactly sized output, so the end-of-output checks are exercised too.
    let mut out = vec![0u8; expected.len()];
    assert_eq!(
        decompress_into(&frame, &mut out, usize::MAX, &mut scratch),
        Ok(expected.len())
    );
    assert!(out == expected, "seqs {:?}", &seqs[..seqs.len().min(3)]);
    assert_eq!(decode_with_ruzstd(&frame).unwrap(), expected);
    scratch
}

#[test]
fn short_offset_matches_in_fastloop_and_tail() {
    let mut next = rng(7);
    let prefix: Vec<u8> = (0..16).map(|_| next() as u8).collect();
    for offset in 1..=15 {
        for len in 3..=64 {
            // 120 sequences of at least 2 extra bits each: the bitstream (>= 30 bytes) is long
            // enough for the fastloop, and the last ~32 sequences take the exact tail path.
            let seqs = vec![(1, offset, len); 120];
            let lits: Vec<u8> = (0..120 + 48).map(|_| next() as u8).collect();
            let block = raw_literals_rle_block(&lits, &seqs);
            let scratch = check_prefix_and_block(&prefix, &lits, &seqs, &block);
            // Raw literals are read in place: no literals buffer is allocated.
            assert_eq!(scratch.allocated_bytes(), 0, "offset {offset} len {len}");
        }
    }
}

#[test]
fn sequences_overrunning_raw_literals_are_rejected() {
    let mut next = rng(13);
    let prefix: Vec<u8> = (0..16).map(|_| next() as u8).collect();
    let seqs = vec![(1, 8, 20); 120];
    let lits: Vec<u8> = (0..120 + 40).map(|_| next() as u8).collect();
    let mut out = vec![0u8; 16 + 120 * 21 + 40];
    // Literal sections one byte short of what the sequences use (the overrun happens in the
    // fastloop for the shorter ones and in the tail for the longer ones), or of exactly
    // the right size with no trailing literals.
    for lits_len in [1, 50, 100, 119, 120] {
        let block = raw_literals_rle_block(&lits[..lits_len], &seqs);
        let mut blocks = Vec::new();
        push_block_header(&mut blocks, false, 0, prefix.len());
        blocks.extend_from_slice(&prefix);
        push_block_header(&mut blocks, true, 2, block.len());
        blocks.extend_from_slice(&block);
        let frame = make_frame(16 + 120 * 21 - 120 + lits_len, None, &blocks);
        let result = decompress_into(&frame, &mut out, usize::MAX, &mut ZstdScratch::new());
        if lits_len == 120 {
            assert_eq!(result, Ok(16 + 120 * 21));
        } else {
            assert_eq!(result, Err(Error::Malformed), "{lits_len}");
        }
    }
}

#[test]
fn copy_match_short_offset_matches_reference() {
    let mut next = rng(11);
    for offset in 1..=15 {
        for len in 3..=80 {
            for op in [offset, offset + 5, 40] {
                // Room for the documented over-write of up to 16 bytes past the match.
                let mut buf: Vec<u8> = (0..op + len + 16 + 8).map(|_| next() as u8).collect();
                let mut expected = buf.clone();
                for i in op..op + len {
                    expected[i] = expected[i - offset];
                }
                copy_match_short_offset(&mut buf, op, offset, len);
                assert_eq!(buf[..op + len], expected[..op + len], "{offset} {len} {op}");
                assert_eq!(buf[op + len + 16..], expected[op + len + 16..]);
            }
        }
    }
}

#[test]
fn sequences_with_more_than_31_extra_bits() {
    // 11 literal-length + 11 match-length + 10 offset extra bits = 32 per sequence: the
    // fastloop hands these to `decode_long_sequence_bits`, the tail decodes them inline.
    let mut next = rng(3);
    let prefix: Vec<u8> = (0..2048).map(|_| next() as u8).collect();
    let seqs: Vec<Seq> = (0..6)
        .map(|_| {
            (
                2048 + (next() % 2048) as usize,
                1021 + (next() % 1024) as usize,
                2051 + (next() % 2048) as usize,
            )
        })
        .collect();
    let lit_total: usize = seqs.iter().map(|s| s.0).sum::<usize>() + 100;
    let lits: Vec<u8> = (0..lit_total).map(|_| next() as u8).collect();
    // Raw literals over 4095 bytes need the 3-byte literals header.
    let short = raw_literals_rle_block(&[], &seqs);
    let mut block = Vec::new();
    block.extend_from_slice(&((lits.len() as u32) << 4 | 0b1100).to_le_bytes()[..3]);
    block.extend_from_slice(&lits);
    block.extend_from_slice(&short[2..]);
    check_prefix_and_block(&prefix, &lits, &seqs, &block);

    // A sequence with 15 + 16 + 27 = 58 extra bits followed by a short one, decoded by the
    // tail loop (13-byte bitstream). The bit layout puts the long sequence at bit position 7
    // after its reload, so `7 + 58 > 64` forces the mid-sequence reload. A valid offset with
    // 27 extra bits needs a 128 MiB history (cheap RLE blocks here).
    let history = 1usize << 27;
    let mut blocks = Vec::new();
    for i in 0..history / MAX_BLOCK {
        push_block_header(&mut blocks, false, 1, MAX_BLOCK);
        blocks.push(i as u8);
    }
    // Predefined tables: LL 34, OF 27 and ML 52 are "less than 1" probability symbols, whose
    // states transition to any state, so both sequences can be steered freely.
    let state_of = |table: &[SeqFseEntry], base: u32| {
        table.iter().position(|e| e.base_value == base).unwrap() as u32
    };
    let (ll_long, ml_long) = (32768 + 1234, 65539 + 777);
    let of_long = history + 2; // Offset_Value = 2^27 + 5: code 27
    let (ll_short, of_short, ml_short) = (1, 100, 3); // codes 1, 6 (Offset_Value 103), 0
    let ll_s = [
        state_of(&PREDEFINED_LL_TABLE, 32768),
        state_of(&PREDEFINED_LL_TABLE, 1),
    ];
    let of_s = [
        state_of(&PREDEFINED_OF_TABLE, 1 << 27),
        state_of(&PREDEFINED_OF_TABLE, 64),
    ];
    let ml_s = [
        state_of(&PREDEFINED_ML_TABLE, 65539),
        state_of(&PREDEFINED_ML_TABLE, 3),
    ];
    for (table, s) in [
        (&PREDEFINED_LL_TABLE[..], ll_s[0]),
        (&PREDEFINED_OF_TABLE[..], of_s[0]),
        (&PREDEFINED_ML_TABLE[..], ml_s[0]),
    ] {
        let e = table[s as usize];
        assert_eq!((e.next_state, 1usize << e.nb_bits), (0, table.len()));
    }
    let chunks = [
        // Initial LL, OF, ML states.
        (ll_s[0], 6),
        (of_s[0], 5),
        (ml_s[0], 6),
        // Long sequence: offset, match-length, literal-length extra bits, then LL/ML/OF states.
        ((of_long + 3 - (1 << 27)) as u32, 27),
        (777, 16),
        (1234, 15),
        (ll_s[1], 6),
        (ml_s[1], 6),
        (of_s[1], 5),
        // Short last sequence: 6 offset extra bits only.
        ((of_short + 3 - 64) as u32, 6),
    ];
    let bitstream = build_back_bitstream(&chunks);
    assert_eq!(bitstream.len(), 13);
    let lits: Vec<u8> = (0..ll_long + ll_short + 9).map(|_| next() as u8).collect();
    let mut block = Vec::new();
    block.extend_from_slice(&((lits.len() as u32) << 4 | 0b1100).to_le_bytes()[..3]);
    block.extend_from_slice(&lits);
    block.extend([2, 0x00]); // two sequences, predefined modes
    block.extend_from_slice(&bitstream);
    push_block_header(&mut blocks, true, 2, block.len());
    blocks.extend_from_slice(&block);
    let total = history + lits.len() + ml_long + ml_short;
    let frame = make_frame(total, None, &blocks);
    let mut out = vec![0u8; total];
    assert_eq!(
        decompress_into(&frame, &mut out, usize::MAX, &mut ZstdScratch::new()),
        Ok(total)
    );
    for (i, rle_block) in out[..history].chunks(MAX_BLOCK).enumerate() {
        assert!(rle_block == [i as u8; MAX_BLOCK]);
    }
    let (mut pos, mut lit_pos) = (history, 0);
    for (ll, offset, ml) in [(ll_long, of_long, ml_long), (ll_short, of_short, ml_short)] {
        assert!(out[pos..pos + ll] == lits[lit_pos..lit_pos + ll]);
        (pos, lit_pos) = (pos + ll, lit_pos + ll);
        // `offset > ml`, so the match source does not overlap it.
        let (head, tail) = out.split_at(pos);
        assert!(tail[..ml] == head[pos - offset..pos - offset + ml]);
        pos += ml;
    }
    assert!(out[pos..] == lits[lit_pos..]);
    drop(out);

    // 16 + 16 + 30 = 62 extra bits in the last (tail-decoded) sequence: the bits are read with
    // a reload in between, and the result is rejected because the offset is out of range.
    let seqs = [(65536, (1 << 30) + 5, 65539)];
    let block = raw_literals_rle_block(&[], &seqs);
    let mut blocks = Vec::new();
    push_block_header(&mut blocks, true, 2, block.len());
    blocks.extend_from_slice(&block);
    let frame = make_frame(1000, None, &blocks);
    let mut out = vec![0u8; 1000];
    assert_eq!(
        decompress_into(&frame, &mut out, 1 << 20, &mut ZstdScratch::new()),
        Err(Error::Malformed)
    );
}

#[test]
fn fse_table_build_matches_reference_with_and_without_low_probability_symbols() {
    fn runtime_table(counts: &[i16], log: u8, kind: SeqKind) -> Vec<SeqFseEntry> {
        let mut table = vec![SeqFseEntry::default(); 1 << log];
        build_fse_table(counts, log, |i, sym, next_state, nb_bits| {
            let (base_value, nb_add_bits) = super::seq_symbol_info(kind, usize::from(sym));
            table[i] = SeqFseEntry {
                base_value,
                next_state,
                nb_add_bits,
                nb_bits,
            };
        })
        .unwrap();
        table
    }
    fn same(a: &[SeqFseEntry], b: &[SeqFseEntry]) -> bool {
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| {
                (x.base_value, x.next_state, x.nb_add_bits, x.nb_bits)
                    == (y.base_value, y.next_state, y.nb_add_bits, y.nb_bits)
            })
    }

    // The predefined distributions all contain `-1` counts.
    for (dist, log, kind, table) in [
        (
            &LL_DEFAULT_DIST[..],
            6,
            SeqKind::Ll,
            &PREDEFINED_LL_TABLE[..],
        ),
        (
            &OF_DEFAULT_DIST[..],
            5,
            SeqKind::Of,
            &PREDEFINED_OF_TABLE[..],
        ),
        (
            &ML_DEFAULT_DIST[..],
            6,
            SeqKind::Ml,
            &PREDEFINED_ML_TABLE[..],
        ),
    ] {
        assert!(dist.contains(&-1));
        assert!(same(&runtime_table(dist, log, kind), table));
    }

    // Random distributions with and without `-1` counts, at every accuracy log.
    let mut next = rng(5);
    for log in 5..=LL_MAX_LOG {
        for with_low_prob in [false, true] {
            for _ in 0..50 {
                let num_syms = 2 + (next() % 34) as usize;
                let mut counts = vec![0i16; num_syms];
                let mut remaining = 1i32 << log;
                for c in &mut counts {
                    if with_low_prob && next().is_multiple_of(4) && remaining > 1 {
                        *c = -1;
                        remaining -= 1;
                    } else if next().is_multiple_of(5) {
                        *c = 0;
                    }
                }
                // Spread the rest over the symbols that are not `-1`/zero (at least one).
                let open: Vec<usize> = (0..num_syms).filter(|&s| counts[s] != -1).collect();
                for &s in &open {
                    counts[s] = 0;
                }
                while remaining > 0 {
                    let s = open[(next() as usize) % open.len()];
                    let take = (1 + (next() % 40) as i32).min(remaining);
                    counts[s] += take as i16;
                    remaining -= take;
                }
                let mut reference = [SeqFseEntry::default(); 1 << LL_MAX_LOG];
                let built = build_const_seq_fse::<{ 1 << LL_MAX_LOG }>(&counts, log, SeqKind::Ll);
                reference[..1 << log].copy_from_slice(&built[..1 << log]);
                assert!(
                    same(
                        &runtime_table(&counts, log, SeqKind::Ll),
                        &reference[..1 << log]
                    ),
                    "log {log} counts {counts:?}"
                );
            }
        }
    }
}

#[test]
fn huffman_1stream_five_symbol_decode_boundaries() {
    // Weights 1..=11 for symbols 0..=10 plus an implicit weight 1 for symbol 11: code lengths
    // 11, 10, ..., 1 and 11 bits, so five 11-bit symbols use the full 55-bit budget.
    let mut tree = vec![127 + 11];
    let weights: Vec<u8> = (1..=11).collect();
    for pair in weights.chunks(2) {
        tree.push(pair[0] << 4 | pair.get(1).copied().unwrap_or(0));
    }
    let mut scratch = ZstdScratch::new();
    assert_eq!(decode_huffman_tree(&tree, &mut scratch), Ok(tree.len()));
    let table = &scratch.huf_table;
    // Canonical codes, read back from the decoding table.
    let code = |sym: u8| {
        let first = table.iter().position(|&e| (e >> 8) as u8 == sym).unwrap();
        let nb = (table[first] & 0xFF) as u8;
        ((first >> (HUF_MAX_LOG - usize::from(nb))) as u32, nb)
    };
    let codes: Vec<(u32, u8)> = (0..12).map(code).collect();
    assert_eq!(codes[0].1, 11);
    assert_eq!(codes[11].1, 11);
    assert_eq!(table.len(), HUF_TABLE_SIZE);

    let mut next = rng(9);
    let mut pad8 = 0;
    for len in 1..=96 {
        for round in 0..24 {
            // Mostly 11-bit symbols (0 and 11), sometimes anything.
            let syms: Vec<u8> = (0..len)
                .map(|_| match next() % 4 {
                    0 => 0,
                    1 => 11,
                    _ if round % 2 == 0 => 11,
                    _ => (next() % 12) as u8,
                })
                .collect();
            let chunks: Vec<(u32, u8)> = syms.iter().map(|&s| codes[usize::from(s)]).collect();
            let stream = build_back_bitstream(&chunks);
            if *stream.last().unwrap() == 1 {
                pad8 += 1;
            }
            let mut out = vec![0u8; len];
            assert_eq!(huf_decode_1stream(&stream, &mut out, table), Ok(()));
            assert_eq!(out, syms, "len {len}");
            // One output byte more or less must not decode cleanly.
            let mut longer = vec![0u8; len + 1];
            assert!(huf_decode_1stream(&stream, &mut longer, table).is_err());
            if len > 1 {
                let mut shorter = vec![0u8; len - 1];
                assert!(huf_decode_1stream(&stream, &mut shorter, table).is_err());
            }
        }
    }
    // Streams whose last byte is only the end marker start with `bits_consumed = 8`.
    assert!(pad8 > 50, "{pad8}");
}

#[test]
fn readme_zstd_example_matches_module_doctest() {
    let readme = include_str!("../../README.md");
    let module = include_str!("../zstd.rs");
    let block = readme
        .split("```rust\n")
        .skip(1)
        .filter_map(|rest| rest.split_once("```").map(|(code, _)| code))
        .find(|code| code.contains("zstd::decompress_into"))
        .unwrap();
    for line in block
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("# "))
    {
        assert!(
            module.contains(&format!("//! {line}\n"))
                || module.contains(&format!("//! # {line}\n")),
            "README line missing from the `zstd` module doctest: {line}"
        );
    }
}

#[test]
fn two_byte_zero_sequence_count_rejects_trailing_bytes() {
    // RFC 8878 Section 3.1.1.3.2.1: Number_of_Sequences == 0 can be encoded in 1 byte (`0x00`)
    // or 2 bytes (`0x80 0x00`), and in both cases the compressed block must end immediately.
    let mut valid_block = Vec::new();
    // RLE literals (16 × 'a', 2 bytes) + 2-byte zero sequence count (`0x80, 0x00`) = 4-byte block.
    valid_block.extend_from_slice(&[(16u8 << 3) | 1, b'a', 0x80, 0x00]);
    let mut blocks = Vec::new();
    push_block_header(&mut blocks, true, 2, valid_block.len());
    blocks.extend_from_slice(&valid_block);
    let valid_frame = make_frame(16, None, &blocks);
    let mut out = [0u8; 16];
    assert_eq!(
        decompress_into(&valid_frame, &mut out, 1 << 20, &mut ZstdScratch::new()),
        Ok(16)
    );
    assert_eq!(out, [b'a'; 16]);
    check_prefixes(&valid_frame, &out);

    // Trailing bytes after `0x80 0x00` (such as a spurious modes byte + junk) must be rejected.
    let mut bad_block = valid_block;
    bad_block.extend_from_slice(&[0x00, 0x4d, 0x2a]);
    let mut bad_blocks = Vec::new();
    push_block_header(&mut bad_blocks, true, 2, bad_block.len());
    bad_blocks.extend_from_slice(&bad_block);
    let bad_frame = make_frame(16, None, &bad_blocks);
    assert_eq!(
        decompress_into(&bad_frame, &mut out, 1 << 20, &mut ZstdScratch::new()),
        Err(Error::Malformed)
    );
}

#[test]
fn canonical_huffman_requires_at_least_two_even_rank1_symbols() {
    // Regression from `zstd_structured` differential fuzzing against C libzstd 1.6.0:
    // FSE-compressed Huffman weights whose resulting canonical tree has 0 weight-1 symbols
    // (rejected by libzstd `HUF_readStats_wksp_internal` as non-canonical).
    let non_canonical: &[u8] = &[
        40, 181, 47, 253, 32, 24, 165, 0, 0, 130, 1, 4, 10, 240, 165, 31, 19, 90, 154, 251, 139,
        226, 5, 251, 195, 43, 230, 31, 0,
    ];
    let mut out = [0u8; 64];
    assert_eq!(
        decompress_into(non_canonical, &mut out, 1 << 20, &mut ZstdScratch::new()),
        Err(Error::Malformed)
    );
}

#[test]
fn adversarial_boundaries_small_raw_literals_and_4x2_huffman() {
    let mut scratch = ZstdScratch::new();

    // 1. `< 16`-byte raw-literal blocks with `num_seq == 0` and every truncated prefix.
    for len in 0..=15usize {
        let lits: Vec<u8> = (0..len)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(5))
            .collect();
        let mut block = Vec::new();
        // Raw literals (type 0), 1-byte header (size_format 0 -> `(len << 3)`).
        block.push((len as u8) << 3);
        block.extend_from_slice(&lits);
        block.push(0x00); // num_seq == 0

        let mut frame = Vec::new();
        frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        frame.push(0x00); // single_segment=0, fcs_flag=0
        frame.push(0x00); // window_descriptor=0 (1 KiB window)
        push_block_header(&mut frame, true, 2, block.len());
        frame.extend_from_slice(&block);

        let mut out = vec![0xAAu8; len];
        assert_eq!(
            decompress_into(&frame, &mut out, 1 << 20, &mut scratch),
            Ok(len)
        );
        assert_eq!(out, lits);

        // Truncated prefixes must error cleanly without panic or OOB read.
        for cut in 0..frame.len() {
            let mut tmp = vec![0u8; len + 16];
            let _ = decompress_into(&frame[..cut], &mut tmp, 1 << 20, &mut scratch);
        }
    }

    // 2. Skewed 8 KiB input that exercises cached 4X2 Huffman decoding (`regen_size >= 4096`)
    //    and every truncated prefix (gated out of Miri since `ruzstd` encoding is slow in Miri).
    #[cfg(not(miri))]
    {
        let mut skewed = Vec::with_capacity(8192);
        let mut rng = 0x1234_5678_9abc_def0u64;
        for i in 0..8192usize {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let b = if i % 4 == 0 {
                0x43u8
            } else if i % 4 == 1 {
                ((rng >> 56) & 0x07) as u8
            } else {
                (rng >> 56) as u8
            };
            skewed.push(b);
        }
        let comp = ruzstd::encoding::compress_to_vec(
            skewed.as_slice(),
            ruzstd::encoding::CompressionLevel::Fastest,
        );
        let mut out = vec![0u8; skewed.len()];
        assert_eq!(
            decompress_into(&comp, &mut out, 1 << 20, &mut scratch),
            Ok(skewed.len())
        );
        assert_eq!(out, skewed);

        for cut in (0..comp.len()).step_by(37) {
            let mut tmp = vec![0u8; skewed.len()];
            assert!(decompress_into(&comp[..cut], &mut tmp, 1 << 20, &mut scratch).is_err());
        }
    }
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
#[test]
fn wasm_four_stream_literals_prepare_double_symbol_table() {
    // Four 1024-symbol streams at the 4X2 threshold. Explicit weights 1, 1
    // imply weight 2 for symbol 2, whose one-bit code is 1.
    let mut scratch = ZstdScratch::new();
    let mut out = [0; 4096];
    let comp_size = 2 + 6 + 4 * 129;
    let header = 2u32 | (2 << 2) | (4096 << 4) | (comp_size << 18);
    let mut block = header.to_le_bytes().to_vec();
    block.extend_from_slice(&[129, 0x11, 129, 0, 129, 0, 129, 0]);
    for _ in 0..4 {
        block.extend_from_slice(&[0xff; 128]);
        block.push(1); // End marker.
    }
    block.push(0); // No sequences.
    super::decode_literals::<false>(&block, out.len(), &mut out, &mut scratch).unwrap();
    assert!(scratch.huf_table2_ready && scratch.huf_x2_good);
    assert_eq!(out, [2; 4096]);
}

#[test]
fn direct_4x2_huffman_table_and_fastloop() {
    // Fast Miri-friendly test exercising `ensure_huf_table2` + `huf_decode_4streams` (both
    // `huf_decode_4streams_x2_avx2` under `simd` and the safe batched loop) on a crafted
    // 3-symbol canonical Huffman tree: sym 0 (len 1, code 1), sym 1 (len 2, code 01),
    // sym 2 (len 2, code 00).
    let mut scratch = ZstdScratch::new();
    // Canonical 11-bit table:
    //   0..512   -> (sym 2, nb 2)  [prefix 00]
    //   512..1024 -> (sym 1, nb 2) [prefix 01]
    //   1024..2048 -> (sym 0, nb 1) [prefix 1]
    for e in &mut scratch.huf_table[0..512] {
        *e = (2u16 << 8) | 2;
    }
    for e in &mut scratch.huf_table[512..1024] {
        *e = (1u16 << 8) | 2;
    }
    for e in &mut scratch.huf_table[1024..2048] {
        *e = 1;
    }
    scratch.huf_min_bits = 1;
    scratch.huf_table2_ready = false;
    scratch.huf_x2_good = false;
    super::ensure_huf_table2(&mut scratch);
    assert!(scratch.huf_x2_good);

    // Encode 4 streams of 128 bytes each (= 512 bytes total; each stream >= 11 bytes and
    // compressed stream >= 8 bytes so the 4X2 batched fastloop executes multiple batches).
    let mut expected = Vec::with_capacity(512);
    let mut streams = Vec::new();
    for s in 0..4usize {
        let mut chunks = Vec::with_capacity(128);
        for i in 0..128usize {
            let sym = ((s * 7 + i * 3) % 3) as u8;
            expected.push(sym);
            let (code, nb) = match sym {
                0 => (0b1u32, 1u8),
                1 => (0b01u32, 2u8),
                _ => (0b00u32, 2u8),
            };
            chunks.push((code, nb));
        }
        streams.push(build_back_bitstream(&chunks));
    }

    let mut payload = Vec::new();
    payload.extend_from_slice(&(streams[0].len() as u16).to_le_bytes());
    payload.extend_from_slice(&(streams[1].len() as u16).to_le_bytes());
    payload.extend_from_slice(&(streams[2].len() as u16).to_le_bytes());
    for st in &streams {
        payload.extend_from_slice(st);
    }

    let mut out = vec![0xFFu8; expected.len()];
    super::huf_decode_4streams(
        &payload,
        &mut out,
        &scratch.huf_table,
        Some(&scratch.huf_table2),
    )
    .expect("4-stream 4X2 decode must succeed");
    assert_eq!(out, expected);
}

#[test]
fn rejects_huf_4stream_unconsumed_trailing_bits() {
    // Regression from zstd_diff CI run 48840160964: single compressed block (regen_size=752,
    // 4-stream Huffman) where stream 3 has 6 unconsumed trailing bits after emitting its 188
    // symbols. RFC 8878 §4.2.2 requires every Huffman bitstream to end at exact bit 0; C libzstd
    // 1.5.7's HUF_decompress4X1_usingDTable_internal_fast omits BIT_endOfDStream(&bit) and
    // accepts it, whereas libzstd's fallback decoder, ruzstd, and blosc-decode all reject it.
    #[rustfmt::skip]
    const FRAME: &[u8] = &[
        0x28, 0xb5, 0x2f, 0xfd, 0x60, 0x00, 0x0b, 0xb5, 0x14, 0x00, 0x06, 0xaf, 0x9c, 0x31, 0x70, 0xa5,
        0x79, 0x3a, 0xe2, 0xc7, 0xff, 0x52, 0x0b, 0x9b, 0xd4, 0x1a, 0xc8, 0xa2, 0xd2, 0x48, 0x8b, 0xe8,
        0x88, 0x52, 0x03, 0x2d, 0x3e, 0x49, 0xda, 0x84, 0x10, 0xfc, 0x2e, 0x7a, 0x53, 0x1a, 0x45, 0x42,
        0x6b, 0x06, 0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xf3, 0x94, 0x0e, 0x8d,
        0x00, 0x8c, 0x00, 0x8f, 0x00, 0x5c, 0xd3, 0x15, 0x35, 0x4d, 0x8b, 0x48, 0x92, 0x24, 0x28, 0x91,
        0x38, 0x30, 0xd9, 0x71, 0x92, 0x25, 0x1b, 0x9a, 0x26, 0x1b, 0x04, 0x14, 0x58, 0x0a, 0xa2, 0x29,
        0xa2, 0x1a, 0xd5, 0x75, 0x59, 0x0c, 0x49, 0x81, 0x40, 0x40, 0x09, 0x29, 0x82, 0x0e, 0xcb, 0x62,
        0x58, 0x9c, 0xc6, 0x39, 0x28, 0x4d, 0xce, 0x04, 0x4a, 0xce, 0x4b, 0xce, 0x07, 0xc8, 0x41, 0x40,
        0x06, 0x54, 0x45, 0x61, 0x3a, 0xd3, 0x7b, 0xcb, 0xb4, 0xde, 0x9a, 0xe3, 0xba, 0xec, 0xda, 0xba,
        0x0c, 0xa3, 0xb4, 0xb6, 0xb4, 0xbe, 0x34, 0x83, 0xd2, 0x1b, 0xdf, 0x34, 0xec, 0x6a, 0x5c, 0x1a,
        0xb7, 0xb9, 0x8f, 0xfc, 0x1f, 0x45, 0x4f, 0xd3, 0x54, 0x55, 0x57, 0x55, 0x3f, 0xe9, 0x6d, 0xde,
        0xc7, 0xb7, 0x7d, 0x69, 0x1c, 0x88, 0x30, 0x8e, 0x3e, 0x04, 0xfb, 0xf7, 0xf1, 0x50, 0x1c, 0x7b,
        0x07, 0x76, 0x50, 0xfc, 0xdf, 0x24, 0xcb, 0x50, 0x24, 0xd1, 0xb5, 0x54, 0xd9, 0x07, 0xdc, 0xaa,
        0x25, 0x1a, 0xcb, 0xa2, 0x18, 0x94, 0x9c, 0x9b, 0xcc, 0x30, 0x8f, 0xe3, 0x3c, 0xd2, 0x01, 0xa3,
        0xb2, 0xf6, 0xce, 0x30, 0x8d, 0xdb, 0x1a, 0xc3, 0x34, 0x8e, 0x73, 0x58, 0xd6, 0x6d, 0xad, 0xa1,
        0xad, 0x8a, 0xb2, 0x38, 0x9e, 0xed, 0xdd, 0x68, 0x54, 0x58, 0x87, 0x69, 0x9d, 0x58, 0x7e, 0xf3,
        0x4c, 0x4d, 0x13, 0x6d, 0xd9, 0x76, 0x45, 0xcd, 0xb0, 0xf7, 0x90, 0x73, 0x1b, 0xc8, 0xb9, 0x4d,
        0x6f, 0x8d, 0x23, 0xfc, 0xd1, 0x8b, 0xbe, 0x7f, 0x5d, 0x07, 0x7a, 0xd2, 0x7f, 0xa1, 0x07, 0x7d,
        0x59, 0x9a, 0xe4, 0x17, 0x43, 0xd1, 0x5c, 0x3f, 0x9a, 0xc6, 0x70, 0x9b, 0x96, 0x26, 0x80, 0x00,
        0xec, 0xaa, 0xfe, 0x5f, 0xaa, 0x6d, 0xcc, 0xb2, 0x29, 0x7a, 0x96, 0xdd, 0xeb, 0xf8, 0xd7, 0x7b,
        0x1f, 0xc7, 0xf2, 0x64, 0xd9, 0x15, 0x8e, 0x1d, 0xef, 0xea, 0xb6, 0xeb, 0xeb, 0x88, 0x23, 0x90,
        0x05, 0xc8, 0xe3, 0x11, 0x59, 0x50, 0x78, 0xc4, 0x6e, 0xdb, 0x9e, 0xe4, 0xe8, 0xc7, 0xa6, 0xf9,
        0x4d, 0x76, 0x85, 0x55, 0x15, 0x45, 0xf0, 0x5e, 0xd8, 0x3b, 0xaf, 0x83, 0x5c, 0xc3, 0x76, 0xc6,
        0xc3, 0xf1, 0x8f, 0xde, 0xf7, 0xf0, 0xfb, 0x3e, 0x71, 0xf4, 0xe1, 0x07, 0xf2, 0x3e, 0x92, 0x27,
        0x69, 0x92, 0x5d, 0xfc, 0x29, 0x7a, 0xae, 0x2f, 0xdc, 0xb2, 0xe7, 0x5f, 0x59, 0xf4, 0x34, 0xc9,
        0xd3, 0x8d, 0xdd, 0x94, 0xfd, 0xea, 0xf7, 0x7d, 0xf3, 0x3a, 0x08, 0x86, 0xa3, 0x2f, 0xcf, 0xf5,
        0x4d, 0xdf, 0x17, 0x7e, 0x5b, 0xd8, 0x5d, 0xe3, 0xf7, 0x7d, 0x44, 0x12, 0x22, 0x09, 0x8e, 0xc7,
        0x01, 0x03, 0x90, 0x47, 0x0c, 0xaf, 0x69, 0xe9, 0xc3, 0x12, 0xe4, 0x32, 0x6d, 0x70, 0x30, 0x4d,
        0xd1, 0x62, 0x52, 0x40, 0x0f, 0xe4, 0x38, 0x4c, 0xc3, 0xe4, 0xac, 0x28, 0x8c, 0xc3, 0x18, 0x08,
        0x0c, 0x50, 0x1e, 0x29, 0x9a, 0x0e, 0x28, 0x86, 0x85, 0x61, 0x54, 0xb4, 0x80, 0x9a, 0xe7, 0x51,
        0x44, 0x90, 0xd3, 0xe4, 0x9c, 0x93, 0x84, 0x80, 0x69, 0x9a, 0x06, 0x91, 0x04, 0x69, 0x9a, 0x96,
        0xe4, 0x6f, 0x5d, 0x97, 0x65, 0xcf, 0xf4, 0x44, 0xf0, 0xba, 0x8f, 0x73, 0xdf, 0xbd, 0x27, 0xcd,
        0xd4, 0x65, 0x5b, 0x07, 0xfc, 0xc2, 0x6e, 0xec, 0xba, 0xec, 0x0b, 0x89, 0x40, 0x16, 0x14, 0x1c,
        0x8f, 0x0b, 0x85, 0x84, 0xc8, 0xc3, 0x5d, 0x59, 0x53, 0xf4, 0xa3, 0xe7, 0xb0, 0xcd, 0x60, 0x2c,
        0x28, 0x29, 0x9a, 0x14, 0x8b, 0x44, 0x01, 0x02, 0xb1, 0x30, 0xcc, 0x41, 0x49, 0x08, 0x94, 0x03,
        0x93, 0x18, 0x06, 0x18, 0x1a, 0x85, 0xb4, 0x90, 0x26, 0xeb, 0xc2, 0x76, 0x65, 0x10, 0x2d, 0x9e,
        0xa7, 0xa0, 0x20, 0x5a, 0x24, 0x39, 0xc9, 0x0a, 0xf3, 0x30, 0x87, 0xbc, 0x2c, 0x89, 0x42, 0x90,
        0x30, 0x8c, 0xc2, 0x64, 0x27, 0x91, 0x80, 0x14, 0x12, 0x65, 0x31, 0xf6, 0x85, 0xe9, 0xcd, 0x6d,
        0x2b, 0xdb, 0xd8, 0xc6, 0x79, 0xb6, 0x3d, 0x4d, 0xbb, 0xaa, 0xea, 0x62, 0x54, 0x55, 0x65, 0x1d,
        0x54, 0x99, 0xc7, 0x6d, 0xed, 0xba, 0xaa, 0xad, 0x65, 0x9a, 0x17, 0x96, 0xe7, 0xf9, 0x03, 0x08,
        0x00, 0xae, 0xbf, 0x01, 0xc0, 0x8a, 0x0d, 0xef, 0xb3, 0x25, 0x51, 0xfd, 0x06, 0xc8, 0x25, 0x13,
        0x6f, 0xd1, 0x1e, 0x7e, 0xa0, 0xca, 0xcc, 0xc7, 0x91, 0xa9, 0x62, 0x5a, 0x8c, 0xb3, 0x26, 0x14,
    ];

    let mut out = vec![0u8; 3072];
    let mut scratch = ZstdScratch::new();
    assert_eq!(
        decompress_into(FRAME, &mut out, 1 << 20, &mut scratch),
        Err(Error::Malformed)
    );
    assert_eq!(
        decompress_frames_into(FRAME, &mut out, 1 << 20, &mut scratch),
        Err(Error::Malformed)
    );

    // Cross-check: ruzstd also rejects this malformed frame.
    let mut dec = ruzstd::decoding::StreamingDecoder::new(FRAME).unwrap();
    let mut ruzstd_out = Vec::new();
    assert!(
        std::io::Read::read_to_end(&mut dec, &mut ruzstd_out).is_err(),
        "expected ruzstd to also reject unconsumed Huffman stream bits"
    );
}

#[test]
fn rejects_single_segment_fcs_exceeding_max_window() {
    // Single-segment frame declaring fcs = 18760 (0x4848 + 256) with max_window = 8192 (wlog = 13).
    // RFC 8878 §3.1.1.1.1.2 defines window_size = fcs for single-segment frames; blosc-decode
    // strictly enforces window_size <= max_window even when dst.len() >= fcs.
    const FRAME: &[u8] = &[
        40, 181, 47, 253, 96, 72, 72, 2, 128, 0, 183, 245, 0, 0, 8, 183, 9, 84, 0, 10, 46, 249, 54,
        159, 72, 196, 245, 4, 57, 254, 87, 156, 127, 43, 255, 79, 90, 59, 86, 77, 156, 21, 9, 20,
    ];
    let mut dst = vec![0u8; 32768];
    let mut scratch = ZstdScratch::new();
    assert_eq!(
        validate_frame_header(FRAME, 8192),
        Err(Error::WindowTooLarge)
    );
    assert_eq!(
        decompress_into(FRAME, &mut dst, 8192, &mut scratch),
        Err(Error::WindowTooLarge)
    );
    assert_eq!(
        decompress_frames_into(FRAME, &mut dst, 8192, &mut scratch),
        Err(Error::WindowTooLarge)
    );
}

#[test]
fn rejects_offset_exceeding_window_size_per_rfc8878() {
    // Regressions from zstd_adversarial (#52):
    // Both frames declare Window_Descriptor = 0x10 (window_size = 4096) and emit a
    // 4096-byte RLE block followed by a compressed block containing a match with
    // `window_size < offset <= match_start`:
    //   1. offset = 5122 (> 4096, <= 5212), total decoded = 6962 B of 0x98.
    //   2. offset = 4097 (> 4096, <= 4098), total decoded = 4142 B of 0xFF.
    // RFC 8878 §3.1.1.4 constrains match offsets to Window_Size (blosc-decode uses the
    // inclusive `offset <= window_size` bound matching libzstd at offset == window_size).
    // Widening only Window_Descriptor (0x10 -> 0x50) decodes both to their exact bytes.
    const CASES: &[(&[u8], usize, u8)] = &[
        (
            &[
                40, 181, 47, 253, 0, 16, 2, 128, 0, 152, 101, 0, 0, 0, 2, 84, 0, 12, 46, 211, 22,
                80, 22, 0, 16,
            ],
            6962,
            0x98,
        ),
        (
            &[
                40, 181, 47, 253, 0, 16, 2, 128, 0, 255, 85, 0, 0, 16, 255, 255, 1, 84, 2, 12, 36,
                17, 64,
            ],
            4142,
            0xFF,
        ),
    ];

    let mut dst = vec![0u8; 8192];
    let mut scratch = ZstdScratch::new();
    for &(frame, widened_len, fill_byte) in CASES {
        assert_eq!(
            decompress_frames_into(frame, &mut dst, 4096, &mut scratch),
            Err(Error::Malformed)
        );
        assert_eq!(
            decompress_into(frame, &mut dst, 4096, &mut scratch),
            Err(Error::Malformed)
        );

        let mut widened = frame.to_vec();
        widened[5] = 0x50; // exponent = 10 -> 1 << (10 + 10) = 1 MiB window
        dst.fill(0);
        assert_eq!(
            decompress_frames_into(&widened, &mut dst, 1 << 20, &mut scratch),
            Ok(widened_len)
        );
        assert!(dst[..widened_len].iter().all(|&b| b == fill_byte));

        dst.fill(0);
        assert_eq!(
            decompress_into(&widened, &mut dst, 1 << 20, &mut scratch),
            Ok(widened_len)
        );
        assert!(dst[..widened_len].iter().all(|&b| b == fill_byte));
    }

    // Valid boundary control: same frame as case 2, but with offset == 4096 (== window_size)
    // instead of 4097 (bitstream [13, 64] instead of [17, 64]). Must decode cleanly at wlog=12.
    const EXACT_WINDOW_CONTROL: &[u8] = &[
        40, 181, 47, 253, 0, 16, 2, 128, 0, 255, 85, 0, 0, 16, 255, 255, 1, 84, 2, 12, 36, 13, 64,
    ];
    dst.fill(0);
    assert_eq!(
        decompress_frames_into(EXACT_WINDOW_CONTROL, &mut dst, 4096, &mut scratch),
        Ok(4142)
    );
    assert!(dst[..4142].iter().all(|&b| b == 0xFF));

    dst.fill(0);
    assert_eq!(
        decompress_into(EXACT_WINDOW_CONTROL, &mut dst, 4096, &mut scratch),
        Ok(4142)
    );
    assert!(dst[..4142].iter().all(|&b| b == 0xFF));
}

#[test]
fn huf_4streams_x1_matches_scalar_on_asymmetric_streams() {
    // Regression for #49: the 4X1 SIMD fastloops store 4 symbols per stream as one `u32`,
    // which must be built with `from_ne_bytes` (not `from_le_bytes`) so byte order survives
    // on big-endian targets. Four 2-bit symbols, no double-symbol table, so `table2 = None`
    // forces the X1 path; every stream gets a distinct, non-palindromic symbol pattern.
    let mut table = [0u16; HUF_TABLE_SIZE];
    for (i, e) in table.iter_mut().enumerate() {
        // Prefix `00` -> 10, `01` -> 11, `10` -> 12, `11` -> 13.
        *e = ((10 + (i >> (HUF_MAX_LOG - 2))) as u16) << 8 | 2;
    }
    let per_stream = 96usize;
    let mut expected = Vec::new();
    let mut streams = Vec::new();
    for s in 0..4usize {
        let syms: Vec<u8> = (0..per_stream)
            .map(|i| 10 + ((i * (s + 1) + i / 3 + s) % 4) as u8)
            .collect();
        streams.push(build_back_bitstream(
            &syms
                .iter()
                .map(|&b| (u32::from(b - 10), 2u8))
                .collect::<Vec<_>>(),
        ));
        expected.extend_from_slice(&syms);
    }
    // Scalar reference, stream by stream.
    for (s, st) in streams.iter().enumerate() {
        let mut out = vec![0u8; per_stream];
        huf_decode_1stream(st, &mut out, &table).unwrap();
        assert_eq!(
            out,
            expected[s * per_stream..(s + 1) * per_stream],
            "stream {s}"
        );
    }
    let mut payload = Vec::new();
    for st in &streams[..3] {
        payload.extend_from_slice(&(st.len() as u16).to_le_bytes());
    }
    for st in &streams {
        payload.extend_from_slice(st);
    }
    let mut out = vec![0xFFu8; expected.len()];
    super::huf_decode_4streams(&payload, &mut out, &table, None).unwrap();
    assert_eq!(out, expected);
}

#[test]
fn literal_overrun_beyond_output_end_is_malformed() {
    // Regression for #44: a sequence that overruns both the literals section and the output
    // buffer (with a nonzero offset) is Malformed, matching `execute_sequence_exact`. With 8
    // sequences the first one is decoded by the SIMD fastloop (when enabled); with 1 it goes
    // straight to the scalar path.
    let prefix = [7u8; 16];
    let out_len = 1000;
    for num_seqs in [1usize, 8] {
        let seqs = vec![(1, 8, 4099); num_seqs];
        let block = raw_literals_rle_block(&[], &seqs);
        let mut blocks = Vec::new();
        push_block_header(&mut blocks, false, 0, prefix.len());
        blocks.extend_from_slice(&prefix);
        push_block_header(&mut blocks, true, 2, block.len());
        blocks.extend_from_slice(&block);
        let frame = make_frame(out_len, None, &blocks);
        let mut out = vec![0u8; out_len];
        let result = decompress_into(&frame, &mut out, usize::MAX, &mut ZstdScratch::new());
        assert_eq!(result, Err(Error::Malformed), "{num_seqs} sequences");
    }
}

/// Calls `execute_sequences` with a 1-sequence bitstream so only the entry preconditions matter.
fn run_execute_sequences<const HAS_LIT_SLACK: bool>(
    lits: &[u8],
    lits_len: usize,
) -> Result<usize, Error> {
    let scratch = ZstdScratch::new();
    let mut dst = vec![0u8; 256];
    let limits = SeqLimits {
        history: &[],
        lits_len,
        block_limit: dst.len(),
        max_offset: dst.len(),
    };
    let mut rep = [1usize, 4, 8];
    // Bitstream content is irrelevant: preconditions are asserted before it is parsed.
    execute_sequences::<HAS_LIT_SLACK, false>(
        &[0x80],
        1,
        lits,
        &mut dst,
        0,
        limits,
        &mut rep,
        &scratch.seq,
    )
}

// The SIMD sequence kernels rely on these preconditions for unchecked literal reads, so they
// are `assert!` (not `debug_assert!`) and must fire in release builds too.
#[test]
#[should_panic(expected = "assertion failed")]
fn execute_sequences_rejects_lits_len_past_slice() {
    let lits = [0u8; 8];
    let _ = run_execute_sequences::<false>(&lits, lits.len() + 1);
}

#[test]
#[should_panic(expected = "assertion failed")]
fn execute_sequences_rejects_missing_literal_slack() {
    let lits = [0u8; 8 + LITERALS_SLACK - 1];
    let _ = run_execute_sequences::<true>(&lits, 8);
}

#[test]
fn execute_sequences_accepts_exact_preconditions() {
    // Boundary cases: `lits_len == lits.len()` without slack, exactly `LITERALS_SLACK` with slack.
    let lits = [0u8; 8];
    let _ = run_execute_sequences::<false>(&lits, lits.len());
    let lits = [0u8; 8 + LITERALS_SLACK];
    let _ = run_execute_sequences::<true>(&lits, 8);
}

#[test]
fn literals_capacity_overflow_is_fallible() {
    assert_eq!(
        ZstdScratch::new().prepare_literals_buf(isize::MAX as usize),
        Err(Error::AllocationFailed)
    );
}

/// The first `n` bytes as `ruzstd`'s block-level decoder yields them from a possibly
/// truncated `src`: whole blocks are decoded until at least `n` bytes exist.
fn ruzstd_prefix(src: &[u8], n: usize) -> Option<Vec<u8>> {
    use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
    let mut cursor = src;
    let mut dec = FrameDecoder::new();
    dec.init(&mut cursor).ok()?;
    if n == 0 {
        return Some(Vec::new());
    }
    let finished = dec
        .decode_blocks(&mut cursor, BlockDecodingStrategy::UptoBytes(n))
        .ok()?;
    if !finished {
        // An empty last raw block ends the frame, so `collect` returns all decoded bytes.
        dec.decode_blocks(&[1u8, 0, 0][..], BlockDecodingStrategy::UptoBlocks(1))
            .ok()?;
    }
    let mut out = dec.collect()?;
    (out.len() >= n).then(|| {
        out.truncate(n);
        out
    })
}

/// Offsets in `frame` where its header and each of its blocks end.
fn block_ends(frame: &[u8]) -> Vec<usize> {
    let mut pos = validate_frame_header(frame, usize::MAX)
        .unwrap()
        .header_len();
    let mut ends = vec![pos];
    loop {
        let bh = u32::from_le_bytes([frame[pos], frame[pos + 1], frame[pos + 2], 0]);
        pos += 3 + if (bh >> 1) & 3 == 1 {
            1
        } else {
            (bh >> 3) as usize
        };
        ends.push(pos);
        if bh & 1 != 0 {
            return ends;
        }
    }
}

/// Frame without `Frame_Content_Size` (1 MiB window) around raw `blocks`.
fn make_unsized_frame(blocks: &[u8]) -> Vec<u8> {
    [&[0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x50][..], blocks].concat()
}

#[test]
fn prefix_decode_matches_ruzstd_block_prefixes() {
    use ruzstd::encoding::CompressionLevel;
    let len = 300_000;
    let mut scratch = ZstdScratch::new();
    for (flavour, level) in [
        (0, CompressionLevel::Fastest),
        (2, CompressionLevel::Fastest),
        (3, CompressionLevel::Fastest),
        (3, CompressionLevel::Uncompressed),
    ] {
        let data = sample_data(len, flavour);
        let mut frame = ruzstd_compress(&data, level);
        if validate_frame_header(&frame, usize::MAX)
            .unwrap()
            .has_checksum()
        {
            // `ruzstd_prefix` cannot end a checksummed frame early.
            frame[4] &= !0x04;
            frame.truncate(frame.len() - 4);
        }
        let ends = block_ends(&frame);
        assert_eq!(*ends.last().unwrap(), frame.len());
        for n in [0, 1, 4095, 131_071, 131_072, 131_073, 200_000, len - 1, len] {
            for &end in &ends {
                for (cut, at_block_end) in [(end, true), (end - 1, false)] {
                    let ctx = (flavour, n, cut, ends.len());
                    let mut dst = vec![0xA5; n];
                    let ours =
                        decompress_prefix_into(&frame[..cut], &mut dst, 1 << 20, &mut scratch);
                    let reference = ruzstd_prefix(&frame[..cut], n);
                    match &ours {
                        Ok(written) => {
                            assert_eq!(*written, n, "{ctx:?}");
                            assert_eq!(dst, data[..n], "{ctx:?}");
                        }
                        Err(e) => assert_eq!(*e, Error::Malformed, "{ctx:?}"),
                    }
                    if let Some(bytes) = &reference {
                        assert_eq!(bytes[..], data[..n], "{ctx:?}");
                        assert!(ours.is_ok(), "{ctx:?}");
                    }
                    // Mid-block cuts may still cover `n` with the start of a raw block.
                    if at_block_end {
                        assert_eq!(ours.is_ok(), reference.is_some(), "{ctx:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn prefix_decode_stops_at_every_length_inside_a_compressed_block() {
    use ruzstd::encoding::CompressionLevel;
    for flavour in [0, 3] {
        let data = sample_data(6000, flavour);
        let frame = ruzstd_compress(&data, CompressionLevel::Fastest);
        let ends = block_ends(&frame);
        assert_eq!(ends.len(), 2, "one block");
        assert_eq!((frame[ends[0]] >> 1) & 3, 2, "compressed");
        check_prefixes(&frame, &data);
        // The block is needed in full, even for one byte.
        assert_eq!(
            decompress_prefix_into(
                &frame[..ends[1] - 1],
                &mut [0],
                1 << 20,
                &mut ZstdScratch::new()
            ),
            Err(Error::Malformed)
        );
    }
}

#[test]
fn prefix_decode_frame_ends_multi_frames_and_headers() {
    let mut scratch = ZstdScratch::new();
    let mut blocks = Vec::new();
    push_block_header(&mut blocks, false, 0, 4);
    blocks.extend_from_slice(b"abcd");
    push_block_header(&mut blocks, true, 1, 6);
    blocks.push(b'e');
    let expected = b"abcdeeeeee";
    let checksum = xxh64(expected, 0) as u32;
    let sized = make_frame(10, Some(checksum), &blocks);
    let no_size = make_unsized_frame(&blocks);
    let mut dst = [0u8; 16];
    for frame in [&sized, &no_size] {
        let header_len = validate_frame_header(frame, usize::MAX)
            .unwrap()
            .header_len();
        // n = 0 needs only the header.
        assert_eq!(
            decompress_prefix_into(&frame[..header_len], &mut [], 1 << 20, &mut scratch),
            Ok(0)
        );
        assert_eq!(
            decompress_prefix_into(&frame[..header_len - 1], &mut [], 1 << 20, &mut scratch),
            Err(Error::Malformed)
        );
        // A raw block is needed only up to `n`; an RLE block only for its byte.
        for n in 1..=4 {
            let cut = header_len + 3 + n;
            assert_eq!(
                decompress_prefix_into(&frame[..cut], &mut dst[..n], 1 << 20, &mut scratch),
                Ok(n)
            );
            assert_eq!(dst[..n], expected[..n]);
        }
        let rle_end = header_len + 3 + 4 + 4;
        assert_eq!(
            decompress_prefix_into(&frame[..rle_end], &mut dst[..9], 1 << 20, &mut scratch),
            Ok(9)
        );
        assert_eq!(
            decompress_prefix_into(&frame[..rle_end - 1], &mut dst[..5], 1 << 20, &mut scratch),
            Err(Error::Malformed)
        );
        // The frame ends at or before `n`: it is decoded and verified whole.
        for n in [10, 11, 16] {
            assert_eq!(
                decompress_prefix_into(frame, &mut dst[..n], 1 << 20, &mut scratch),
                Ok(10)
            );
            assert_eq!(dst[..10], expected[..]);
        }
        // Concatenated frames: only the first is decoded.
        let two = [&frame[..], &frame[..]].concat();
        assert_eq!(
            decompress_prefix_into(&two, &mut dst, 1 << 20, &mut scratch),
            Ok(10)
        );
        assert_eq!(
            decompress_prefix_into(&two, &mut dst[..3], 1 << 20, &mut scratch),
            Ok(3)
        );
    }
    // Checksums are verified only when the frame ends within `dst`.
    let mut bad = sized.clone();
    *bad.last_mut().unwrap() ^= 1;
    assert_eq!(
        decompress_prefix_into(&bad, &mut dst[..9], 1 << 20, &mut scratch),
        Ok(9)
    );
    assert_eq!(
        decompress_prefix_into(&bad, &mut dst[..10], 1 << 20, &mut scratch),
        Err(Error::BadChecksum)
    );
    assert_eq!(
        decompress_prefix_into(&sized[..sized.len() - 1], &mut dst, 1 << 20, &mut scratch),
        Err(Error::Malformed)
    );
    // A declared size beyond `n` that the frame falls short of.
    let short = make_frame(64, None, &blocks);
    assert_eq!(
        decompress_prefix_into(&short, &mut dst, 1 << 20, &mut scratch),
        Err(Error::ContentSizeMismatch)
    );
    assert_eq!(
        decompress_prefix_into(&short, &mut dst[..5], 1 << 20, &mut scratch),
        Ok(5)
    );
    // Even an empty frame's blocks are not read for n = 0.
    let empty_header = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0];
    assert_eq!(
        decompress_prefix_into(&empty_header, &mut [], 1 << 20, &mut scratch),
        Ok(0)
    );
    // `dst` fills at or after the end of a sequence, so what follows is not decoded: a
    // sequence needing a literal that does not exist, or trailing literals with bitstream
    // bits left over.
    for (block, prefix) in [
        (&[1 << 3, b'A', 2, 0x54, 1, 0, 0, 1][..], &b"AAAA"[..]), // 2 x (LL 1, rep0, ML 3)
        (
            &[3 << 3, b'A', b'B', b'C', 1, 0x54, 1, 0, 0, 3][..],
            &b"AAAAB"[..],
        ),
    ] {
        let mut blocks = Vec::new();
        push_block_header(&mut blocks, true, 2, block.len());
        blocks.extend_from_slice(block);
        let frame = make_unsized_frame(&blocks);
        assert_eq!(
            decompress_into(&frame, &mut dst, 1 << 20, &mut scratch),
            Err(Error::Malformed)
        );
        for n in 4..=prefix.len() {
            assert_eq!(
                decompress_prefix_into(&frame, &mut dst[..n], 1 << 20, &mut scratch),
                Ok(n)
            );
            assert_eq!(dst[..n], prefix[..n]);
        }
    }
    // ... but a sequence whose own bits are missing (here its two offset bits) is rejected
    // even when `dst` fills inside it.
    let mut blocks = Vec::new();
    let block = [1 << 3, b'A', 1, 0x54, 1, 2, 0, 1];
    push_block_header(&mut blocks, true, 2, block.len());
    blocks.extend_from_slice(&block);
    let frame = make_unsized_frame(&blocks);
    for n in [16, 1, 2, 3] {
        assert_eq!(
            decompress_prefix_into(&frame, &mut dst[..n], 1 << 20, &mut scratch),
            Err(Error::Malformed),
            "n {n}"
        );
    }

    // Header errors as in `decompress_into`.
    assert_eq!(
        decompress_prefix_into(&no_size, &mut dst, 1 << 19, &mut scratch),
        Err(Error::WindowTooLarge)
    );
    let skippable = [0x50, 0x2A, 0x4D, 0x18, 0, 0, 0, 0];
    assert_eq!(
        decompress_prefix_into(&skippable, &mut dst, 1 << 20, &mut scratch),
        Err(Error::SkippableFrame)
    );
}

#[test]
fn frames_capped_matches_frames_into_and_reports_limits() {
    use ruzstd::encoding::CompressionLevel;
    let a = sample_data(5000, 0);
    let b = sample_data(140_000, 3);
    let skippable = [0x55, 0x2A, 0x4D, 0x18, 2, 0, 0, 0, 7, 7];
    let src = [
        &skippable[..],
        &ruzstd_compress(&a, CompressionLevel::Fastest),
        &skippable,
        &ruzstd_compress(&b, CompressionLevel::Fastest),
    ]
    .concat();
    let expected = [&a[..], &b[..]].concat();
    let mut out = vec![0u8; expected.len()];
    let n = decompress_frames_into(&src, &mut out, 1 << 20, &mut ZstdScratch::new()).unwrap();
    assert_eq!(out[..n], expected[..]);
    for cap in [expected.len(), usize::MAX] {
        let got = decompress_frames_capped(&src, cap).unwrap();
        assert_eq!(got, expected);
        assert!(got.capacity() <= 2 * got.len());
    }
    for cap in [expected.len() - 1, a.len(), a.len() - 1, 0] {
        assert_eq!(
            decompress_frames_capped(&src, cap),
            Err(Error::OutputTooSmall),
            "cap {cap}"
        );
    }
    assert_eq!(decompress_frames_capped(&[], 0), Ok(Vec::new()));
    assert_eq!(decompress_frames_capped(&skippable, 0), Ok(Vec::new()));
    assert_eq!(
        decompress_frames_capped(&src[..src.len() - 1], usize::MAX),
        Err(Error::Malformed)
    );
    assert_eq!(
        decompress_frames_capped(&[&src[..], b"junk"].concat(), usize::MAX),
        Err(Error::BadMagic)
    );

    // A declared size beyond the cap is reported before the 128 MiB window limit, which
    // a single-segment frame's declared size also sets.
    let mut huge = vec![0x28, 0xB5, 0x2F, 0xFD, 0xA0];
    huge.extend_from_slice(&(256u32 << 20).to_le_bytes());
    huge.extend_from_slice(&[1, 0, 0]);
    assert_eq!(decompress_capped(&huge, 1024), Err(Error::OutputTooSmall));
    assert_eq!(
        decompress_frames_capped(&huge, 1024),
        Err(Error::OutputTooSmall)
    );
    assert_eq!(
        decompress_capped(&huge, usize::MAX),
        Err(Error::WindowTooLarge)
    );
    assert_eq!(
        decompress_frames_capped(&huge, usize::MAX),
        Err(Error::WindowTooLarge)
    );
    // Also when the declared size does not fit in a 32-bit `usize`.
    let mut huge = vec![0x28, 0xB5, 0x2F, 0xFD, 0xE0];
    huge.extend_from_slice(&(8u64 << 30).to_le_bytes());
    huge.extend_from_slice(&[1, 0, 0]);
    assert_eq!(decompress_capped(&huge, 1024), Err(Error::OutputTooSmall));
    assert_eq!(
        decompress_frames_capped(&huge, 1024),
        Err(Error::OutputTooSmall)
    );
    let empty = make_unsized_frame(&[1, 0, 0]);
    let both = [&empty[..], &skippable, &empty].concat();
    assert_eq!(decompress_frames_capped(&both, 0), Ok(Vec::new()));
}

mod dictionary {
    use super::super::*;
    use super::make_frame;
    use alloc::vec;

    // zstd 1.5.7 --train --maxdict=1024 --dictID=456789, then --check -D trained.dict.
    // small uses treeless literals and repeat FSE tables; multi spans three blocks.
    const DICT: &[u8] = include_bytes!("../../tests/fixtures/zstd/trained.dict");
    const SMALL: &[u8] = include_bytes!("../../tests/fixtures/zstd/small.zst");
    const MULTI: &[u8] = include_bytes!("../../tests/fixtures/zstd/multi.zst");
    const RECORD: &[u8] =
        b"{\"sensor\":47,\"station\":\"Kansas-3\",\"temperature\":40,\"timestamp\":1700000532}\n";

    #[test]
    fn trained_frames_reuse() {
        let dict = ZstdDictionary::parse(DICT).unwrap();
        assert_eq!(dict.id(), 456789);
        let mut scratch = ZstdScratch::new();
        let mut dst = vec![0; 5000 * RECORD.len()];
        for (src, count) in [(SMALL, 1), (MULTI, 5000), (SMALL, 1)] {
            let expected = RECORD.repeat(count);
            let n = decompress_with_dict_into(src, &dict, &mut dst, 1 << 23, &mut scratch).unwrap();
            assert_eq!(&dst[..n], expected);
            assert_eq!(
                decompress_with_dict_capped(src, &dict, n).unwrap(),
                expected
            );
            assert_eq!(
                decompress_with_dict_capped(src, &dict, n - 1),
                Err(Error::OutputTooSmall)
            );
            let mut no_id = src.to_vec();
            no_id[4] &= !3;
            no_id.drain(6..10);
            assert_eq!(decompress_with_dict(&no_id, &dict).unwrap(), expected);
            assert!(decompress_into(&no_id, &mut dst, 1 << 23, &mut scratch).is_err());
        }
        let mut bad = SMALL.to_vec();
        bad[6] ^= 1;
        assert_eq!(
            decompress_with_dict(&bad, &dict),
            Err(Error::DictionaryMismatch)
        );
        bad[6..10].fill(0);
        assert_eq!(decompress_with_dict(&bad, &dict).unwrap(), RECORD);
        *bad.last_mut().unwrap() ^= 1;
        assert_eq!(decompress_with_dict(&bad, &dict), Err(Error::BadChecksum));
        assert_eq!(
            decompress_with_dict_into(SMALL, &dict, &mut dst, 1024, &mut scratch),
            Err(Error::WindowTooLarge)
        );
        for n in 0..SMALL.len() {
            assert!(decompress_with_dict(&SMALL[..n], &dict).is_err());
        }
    }

    #[test]
    fn formatted_only_and_bounded_repeats() {
        let dict = ZstdDictionary::parse(DICT).unwrap();
        let start = DICT.len() - dict.content.len();
        for n in 0..start + *dict.rep.iter().max().unwrap() {
            assert!(ZstdDictionary::parse(&DICT[..n]).is_err());
        }
        assert!(ZstdDictionary::parse(&dict.content).is_err());
        for i in [0, 4, 8] {
            let mut bad = DICT.to_vec();
            bad[i..i + 4].fill(0);
            assert!(ZstdDictionary::parse(&bad).is_err());
            for offset in [0, dict.content.len() + 1, dict.content.len()] {
                let pos = start - 12 + i;
                let mut changed = DICT.to_vec();
                changed[pos..pos + 4].copy_from_slice(&(offset as u32).to_le_bytes());
                assert_eq!(
                    ZstdDictionary::parse(&changed).is_ok(),
                    offset == dict.content.len()
                );
            }
        }
        for i in 8..start {
            let mut damaged = DICT.to_vec();
            damaged[i] ^= 255;
            if let Ok(d) = ZstdDictionary::parse(&damaged) {
                let _ = decompress_with_dict_capped(SMALL, &d, 128);
            }
        }
    }

    #[test]
    fn repeat_crosses_into_overlapping_output() {
        let mut bytes = DICT.to_vec();
        let start = bytes.len() - ZstdDictionary::parse(DICT).unwrap().content.len();
        bytes[start - 8..start - 4].copy_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(b"abc");
        let dict = ZstdDictionary::parse(&bytes).unwrap();
        // RLE LL=0, OF=0 (rep2 with no literals), ML=12 (15 bytes).
        let src = make_frame(15, None, &[61, 0, 0, 0, 1, 0x54, 0, 0, 12, 1]);
        assert_eq!(
            decompress_with_dict(&src, &dict).unwrap(),
            b"abcabcabcabcabc"
        );
        assert_eq!(decompress_capped(&src, 15), Err(Error::Malformed));
    }

    #[test]
    fn history_window_boundary() {
        let mut dict = ZstdDictionary::parse(DICT).unwrap();
        // Explicit 1024-byte window and an RLE block followed by a rep2 match.
        let mut frame = vec![
            0x28, 0xb5, 0x2f, 0xfd, 0, 0, 2, 32, 0, 42, 61, 0, 0, 0, 1, 0x54, 0, 0, 12, 1,
        ];
        dict.rep[1] = 1027;
        dict.content.resize(1027, 0);
        dict.content[1024..].copy_from_slice(b"end");
        let decoded = decompress_with_dict(&frame, &dict).unwrap();
        assert_eq!(&decoded[1024..1027], b"end");
        assert_eq!(&decoded[1027..], &[42; 12]);
        // Insert one more byte before the match. The history is now inaccessible.
        frame.splice(10..10, [8, 0, 0, 42]);
        assert_eq!(decompress_with_dict(&frame, &dict), Err(Error::Malformed));
    }

    #[test]
    fn oversized_compressed_block_is_malformed() {
        // One literal plus a 15-byte match exceeds the 15-byte single-segment window.
        let frame = make_frame(15, None, &[69, 0, 0, 8, 42, 1, 0x54, 1, 0, 12, 1]);
        let dict = ZstdDictionary::parse(DICT).unwrap();
        assert_eq!(decompress_capped(&frame, usize::MAX), Err(Error::Malformed));
        assert_eq!(decompress_with_dict(&frame, &dict), Err(Error::Malformed));
    }

    #[test]
    fn growing_output_tracks_blocks() {
        let dict = ZstdDictionary::parse(DICT).unwrap();
        let small = decompress_with_dict(SMALL, &dict).unwrap();
        assert_eq!(small, RECORD);
        assert!(small.capacity() <= small.len().saturating_mul(2));

        let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0, 0];
        for _ in 0..100 {
            frame.extend_from_slice(&[8, 0, 0, 42]);
        }
        frame.extend_from_slice(&[1, 0, 0]);
        let decoded = decompress_capped(&frame, 1 << 20).unwrap();
        assert_eq!(decoded, [42; 100]);
        assert!(decoded.capacity() < 256);
        assert_eq!(decompress_capped(&frame, 99), Err(Error::OutputTooSmall));
    }

    #[test]
    fn capped_sizes() {
        let dict = ZstdDictionary::parse(DICT).unwrap();
        let mut forged = vec![0x28, 0xb5, 0x2f, 0xfd, 0xc0, 0];
        forged.extend_from_slice(&u64::MAX.to_le_bytes());
        forged.extend_from_slice(&[9, 0, 0, 42]);
        assert_eq!(decompress_capped(&forged, 1), Err(Error::OutputTooSmall));
        assert_eq!(
            decompress_with_dict_capped(&forged, &dict, 1),
            Err(Error::OutputTooSmall)
        );
        assert_eq!(
            decompress_capped(&forged, usize::MAX),
            Err(Error::ContentSizeMismatch)
        );
        forged[6..14].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(decompress_capped(&forged, 1).unwrap(), [42]);
        forged.push(0);
        assert_eq!(
            decompress_with_dict(&forged, &dict),
            Err(Error::TrailingData)
        );
    }
}
