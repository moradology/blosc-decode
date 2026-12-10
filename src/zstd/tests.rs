use alloc::vec;
use alloc::vec::Vec;

use super::{Error, ZstdScratch, decompress_into, validate_frame_header, xxh64};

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
}

#[test]
fn header_validation_and_malformed_edge_cases() {
    let mut scratch = ZstdScratch::new();
    let mut out = [0u8; 64];

    // Skippable frame rejected.
    let skippable = [0x50u8, 0x2A, 0x4D, 0x18, 0, 0, 0, 0];
    assert_eq!(
        validate_frame_header(&skippable, None, 1024),
        Err(Error::Malformed)
    );

    // Reserved bit (0x08) set in frame header descriptor.
    let reserved_fhd = [0x28u8, 0xB5, 0x2F, 0xFD, 0x28, 4, 0x03, 0x00, 0x00];
    assert_eq!(
        validate_frame_header(&reserved_fhd, None, 1024),
        Err(Error::Malformed)
    );

    // Non-zero dictionary ID rejected, zero dictionary ID accepted.
    let nonzero_dict = [0x28u8, 0xB5, 0x2F, 0xFD, 0x21, 0x01, 4, 0x03, 0x00, 0x00];
    assert_eq!(
        validate_frame_header(&nonzero_dict, None, 1024),
        Err(Error::UnsupportedDictionary)
    );
    let zero_dict = [0x28u8, 0xB5, 0x2F, 0xFD, 0x21, 0x00, 4, 0x23, 0x00, 0x00, 7];
    let n = decompress_into(&zero_dict, &mut out, 1024, &mut scratch).unwrap();
    assert_eq!(n, 4);
    assert_eq!(&out[..4], &[7u8; 4]);

    // Window cap enforced.
    let big_window = [0x28u8, 0xB5, 0x2F, 0xFD, 0x00, 17 << 3, 0x03, 0x02, 0, 9];
    assert_eq!(
        validate_frame_header(&big_window, None, 1024),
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
        Err(Error::Malformed)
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

#[test]
fn differential_against_ruzstd_on_blosc_reference_zstd_frames() {
    let base =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/blosc_reference");
    let mut scratch = ZstdScratch::new();
    let mut frames_checked = 0usize;

    for entry in std::fs::read_dir(&base).unwrap() {
        let path = entry.unwrap().path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !fname.starts_with("zstd_") || !fname.ends_with(".blosc") {
            continue;
        }
        let blosc = std::fs::read(&path).unwrap();
        // Scan for Zstd frame magic inside each blosc block's streams and compare our
        // decoder output byte-for-byte with `ruzstd`.
        let nbytes = u32::from_le_bytes(blosc[4..8].try_into().unwrap()) as usize;
        let blocksize = u32::from_le_bytes(blosc[8..12].try_into().unwrap()) as usize;
        let flags = blosc[2];
        if (flags & 0x02) != 0 {
            continue; // memcpyed chunk, no compressed zstd streams
        }
        let typesize = blosc[3] as usize;
        let split = (flags & 0x10) == 0;
        let nblocks = nbytes.div_ceil(blocksize);
        for b in 0..nblocks {
            let bstart =
                u32::from_le_bytes(blosc[16 + b * 4..20 + b * 4].try_into().unwrap()) as usize;
            let blen = if b + 1 == nblocks {
                nbytes - b * blocksize
            } else {
                blocksize
            };
            let nstreams = if split && blen == blocksize && blen % typesize == 0 {
                typesize
            } else {
                1
            };
            let slen_uncomp = blen / nstreams;
            let mut pos = bstart;
            for _ in 0..nstreams {
                let csize = u32::from_le_bytes(blosc[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                if csize > 0 && csize < slen_uncomp {
                    let frame = &blosc[pos..pos + csize];
                    let ref_out = decode_with_ruzstd(frame).unwrap();
                    assert_eq!(ref_out.len(), slen_uncomp);
                    let mut our_out = vec![0u8; slen_uncomp];
                    let n = decompress_into(frame, &mut our_out, 1 << 20, &mut scratch).unwrap();
                    assert_eq!(n, slen_uncomp);
                    assert_eq!(our_out, ref_out, "mismatch on {fname} block {b}");
                    frames_checked += 1;
                }
                pos += csize;
            }
        }
    }
    assert!(
        frames_checked >= 10,
        "expected >= 10 zstd streams checked, got {frames_checked}"
    );
}
