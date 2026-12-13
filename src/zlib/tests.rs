use alloc::vec;
use alloc::vec::Vec;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use std::io::Write;

use super::{
    Error, ZlibScratch, adler32, adler32_scalar, crc32, decompress_gzip_into, decompress_into,
    decompress_raw_into,
};

fn encode_zlib(data: &[u8], level: Compression) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), level);
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

/// Simple deterministic xorshift64* PRNG for reproducible tests.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
}

/// Minimal bit-writer for crafting exact RFC 1950/1951 edge-case bitstreams.
struct BitWriter {
    out: Vec<u8>,
    bitbuf: u64,
    bits: u32,
}
impl BitWriter {
    fn new_zlib() -> Self {
        Self {
            out: vec![0x78, 0x9C], // CM=8, CINFO=7, FCHECK valid, FDICT=0
            bitbuf: 0,
            bits: 0,
        }
    }
    fn write_bits(&mut self, val: u32, n: u32) {
        self.bitbuf |= (val as u64) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push(self.bitbuf as u8);
            self.bitbuf >>= 8;
            self.bits -= 8;
        }
    }
    fn align_byte(&mut self) {
        if self.bits > 0 {
            self.out.push(self.bitbuf as u8);
            self.bitbuf = 0;
            self.bits = 0;
        }
    }
    fn finish(mut self, payload: &[u8]) -> Vec<u8> {
        self.align_byte();
        let csum = adler32_scalar(payload);
        self.out.extend_from_slice(&csum.to_be_bytes());
        self.out
    }
}

#[test]
fn adler32_matches_scalar_and_known_vectors() {
    assert_eq!(adler32(b""), 1);
    assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);

    // Test lengths around SIMD (32, 64, 5120, 5504) and NMAX (5552) boundaries.
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
    let max_len = 20_000;
    let data: Vec<u8> = (0..max_len).map(|_| rng.next_u8()).collect();

    for &len in &[
        0, 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 5119, 5120, 5121, 5503,
        5504, 5505, 5520, 5551, 5552, 5553, 10240, 11104, 16384, 20000,
    ] {
        assert_eq!(
            adler32(&data[..len]),
            adler32_scalar(&data[..len]),
            "len={len}"
        );
    }

    // All 0xFF worst case for overflow testing (several NMAX chunks).
    let all_ff = vec![0xFFu8; 25_000];
    assert_eq!(adler32(&all_ff), adler32_scalar(&all_ff));
}

#[test]
fn roundtrip_stored_fixed_dynamic_all_levels() {
    let mut scratch = ZlibScratch::new();
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);

    let payloads: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("single_byte", vec![42]),
        ("hello", b"hello, pure-Rust 1-shot zlib!".to_vec()),
        ("zeros_64k", vec![0u8; 65536]),
        ("ones_100k", vec![0xAAu8; 100_000]),
        ("rle_period_2", (0..10_000).map(|i| (i % 2) as u8).collect()),
        ("rle_period_3", (0..10_000).map(|i| (i % 3) as u8).collect()),
        ("rle_period_5", (0..10_000).map(|i| (i % 5) as u8).collect()),
        ("rle_period_7", (0..10_000).map(|i| (i % 7) as u8).collect()),
        (
            "rle_period_13",
            (0..10_000).map(|i| (i % 13) as u8).collect(),
        ),
        (
            "rle_period_16",
            (0..10_000).map(|i| (i % 16) as u8).collect(),
        ),
        (
            "rle_period_17",
            (0..10_000).map(|i| (i % 17) as u8).collect(),
        ),
        ("random_64k", (0..65536).map(|_| rng.next_u8()).collect()),
        (
            "smooth_f32_32k",
            (0..8192u32)
                .flat_map(|i| ((i as f32) * 0.01).sin().to_le_bytes())
                .collect(),
        ),
        ("long_dist_32768", {
            let mut v: Vec<u8> = (0..32768).map(|_| rng.next_u8()).collect();
            let head = v[0..258].to_vec();
            v.extend_from_slice(&head);
            v
        }),
    ];

    let levels = [
        Compression::none(),
        Compression::fast(),
        Compression::new(3),
        Compression::default(),
        Compression::best(),
    ];

    for (name, payload) in &payloads {
        for &level in &levels {
            let enc = encode_zlib(payload, level);
            let mut out = vec![0xCCu8; payload.len()];
            let n = decompress_into(&enc, &mut out, &mut scratch)
                .unwrap_or_else(|e| panic!("{name} level={} failed: {e:?}", level.level()));
            assert_eq!(n, payload.len(), "{name} level={}", level.level());
            assert_eq!(out, *payload, "{name} level={}", level.level());

            // Also test decoding into a larger buffer.
            let mut big_out = vec![0xDDu8; payload.len() + 123];
            let n2 = decompress_into(&enc, &mut big_out, &mut scratch).unwrap();
            assert_eq!(n2, payload.len());
            assert_eq!(&big_out[..n2], payload.as_slice());

            // Output too small (for non-empty payloads).
            if !payload.is_empty() {
                let mut small = vec![0u8; payload.len() - 1];
                assert_eq!(
                    decompress_into(&enc, &mut small, &mut scratch),
                    Err(Error::OutputTooSmall),
                    "{name} level={} output too small",
                    level.level()
                );
            }
        }
    }
}

#[test]
fn force_15_bit_huffman_codes() {
    // Construct a payload with exponentially decaying symbol frequencies (Fibonacci-like)
    // to force a 15-bit canonical Huffman tree exercising litlen subtables.
    let mut payload = Vec::new();
    let mut count = 1usize;
    let mut prev = 1usize;
    for sym in 0..22u8 {
        for _ in 0..count {
            payload.push(sym);
        }
        let next = count + prev;
        prev = count;
        count = next;
    }
    // Mix in some unique pairs to avoid pure RLE collapsing the tree.
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for i in (1..payload.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        payload.swap(i, j);
    }

    let enc = encode_zlib(&payload, Compression::best());
    let mut out = vec![0u8; payload.len()];
    let mut scratch = ZlibScratch::new();
    let n = decompress_into(&enc, &mut out, &mut scratch).unwrap();
    assert_eq!(n, payload.len());
    assert_eq!(out, payload);
}

#[test]
fn crafted_fixed_and_single_symbol_dist_tree() {
    let mut scratch = ZlibScratch::new();

    // 1. Crafted fixed Huffman block: literal A (65 -> 8-bit code 0b01110001 = 48+65=113),
    //    followed by EOB (256 -> 7-bit code 0b0000000).
    let mut bw = BitWriter::new_zlib();
    bw.write_bits(1, 1); // BFINAL = 1
    bw.write_bits(1, 2); // BTYPE = 01 (fixed)
    // Fixed code for 65: 48 + 65 = 113 = 0b0111_0001, reversed 8 bits = 0b1000_1110
    bw.write_bits(113u8.reverse_bits() as u32, 8);
    // Fixed code for 256 (EOB): 0 (7 bits)
    bw.write_bits(0, 7);
    let stream = bw.finish(b"A");
    let mut out = [0u8; 4];
    assert_eq!(decompress_into(&stream, &mut out, &mut scratch), Ok(1));
    assert_eq!(&out[..1], b"A");

    // 2. Crafted dynamic block with a 1-symbol distance tree (RFC 1951 single-symbol edge case):
    //    litlen: sym a (97) len=1, sym 256 (EOB) len=2, sym 257 (len 3) len=2 -> complete!
    //    dist:   sym 0 (dist 1) len=1 -> single-symbol incomplete distance tree!
    //    Data: a, match(len=3, dist=1), EOB -> "aaaa"
    let mut bw = BitWriter::new_zlib();
    bw.write_bits(1, 1); // BFINAL = 1
    bw.write_bits(2, 2); // BTYPE = 10 (dynamic)
    // HLIT = 258 - 257 = 1 (symbols 0..=257)
    bw.write_bits(1, 5);
    // HDIST = 1 - 1 = 0 (symbol 0 only)
    bw.write_bits(0, 5);
    // HCLEN: we need precode symbols 18 (len=2), 17 (len=2), 1 (len=2), 2 (len=2) -> 4 syms of len 2 (complete!)
    // PRECODE_ORDER indices: 16(0), 17(1), 18(2), 0(3), 8(4), 7(5), 9(6), 6(7), 10(8), 5(9), 11(10), 4(11), 12(12), 3(13), 13(14), 2(15), 14(16), 1(17), 15(18)
    // Need up to index 17 -> hclen = 18 -> write 18 - 4 = 14
    bw.write_bits(14, 4);
    let mut pre = [0u32; 19];
    pre[1] = 2; // sym 17 -> code 10 (rev 01)
    pre[2] = 2; // sym 18 -> code 11 (rev 11)
    pre[15] = 2; // sym 2 -> code 01 (rev 10)
    pre[17] = 2; // sym 1 -> code 00 (rev 00)
    // Sorted by (len, sym): sym 1 (code 00, rev 00), sym 2 (code 01, rev 10), sym 17 (code 10, rev 01), sym 18 (code 11, rev 11)
    for &p in &pre[..18] {
        bw.write_bits(p, 3);
    }
    // Encode 258 litlen lengths + 1 dist length = 259 lengths:
    // 0..97: 97 zeros -> sym 18 (11 + 86 = 97)
    bw.write_bits(0b11, 2);
    bw.write_bits(86, 7);
    // 97 (a): len 1 -> sym 1
    bw.write_bits(0b00, 2);
    // 98..256: 158 zeros -> 138 (sym 18, 127) + 20 (sym 18, 9)
    bw.write_bits(0b11, 2);
    bw.write_bits(127, 7);
    bw.write_bits(0b11, 2);
    bw.write_bits(9, 7);
    // 256 (EOB): len 2 -> sym 2
    bw.write_bits(0b10, 2);
    // 257 (len 3): len 2 -> sym 2
    bw.write_bits(0b10, 2);
    // dist 0: len 1 -> sym 1
    bw.write_bits(0b00, 2);

    // Litlen canonical codes:
    // sym 97 (len 1): 0
    // sym 256 (len 2): 10 (rev 01)
    // sym 257 (len 2): 11 (rev 11)
    // Dist canonical code:
    // sym 0 (len 1): 0
    bw.write_bits(0b0, 1); // a
    bw.write_bits(0b11, 2); // len 3
    bw.write_bits(0b0, 1); // dist 1
    bw.write_bits(0b01, 2); // EOB
    let stream = bw.finish(b"aaaa");

    let mut out = [0u8; 4];
    assert_eq!(decompress_into(&stream, &mut out, &mut scratch), Ok(4));
    assert_eq!(&out, b"aaaa");
}

#[test]
fn rejects_malformed_and_edge_errors() {
    let mut scratch = ZlibScratch::new();
    let valid = encode_zlib(b"hello world hello world", Compression::default());
    let mut out = [0u8; 64];

    // Sanity check valid stream passes.
    assert_eq!(decompress_into(&valid, &mut out, &mut scratch), Ok(23));

    // Too short (< 6 bytes).
    for len in 0..6 {
        assert_eq!(
            decompress_into(&valid[..len], &mut out, &mut scratch),
            Err(Error::Malformed)
        );
    }

    // Bad CM (!= 8).
    let mut bad_cm = valid.clone();
    bad_cm[0] = 0x79;
    bad_cm[1] = (31 - ((bad_cm[0] as u16 * 256) % 31)) as u8;
    assert_eq!(
        decompress_into(&bad_cm, &mut out, &mut scratch),
        Err(Error::Malformed)
    );

    // Bad CINFO (> 7).
    let mut bad_cinfo = valid.clone();
    bad_cinfo[0] = 0x88;
    bad_cinfo[1] = (31 - ((bad_cinfo[0] as u16 * 256) % 31)) as u8;
    assert_eq!(
        decompress_into(&bad_cinfo, &mut out, &mut scratch),
        Err(Error::Malformed)
    );

    // Bad FCHECK.
    let mut bad_fcheck = valid.clone();
    bad_fcheck[1] ^= 1;
    assert_eq!(
        decompress_into(&bad_fcheck, &mut out, &mut scratch),
        Err(Error::Malformed)
    );

    // FDICT = 1 (preset dictionary unsupported).
    let mut fdict = valid.clone();
    fdict[0] = 0x78;
    fdict[1] = 0xBB; // 0x78BB % 31 == 0, bit 5 (FDICT) = 1
    assert_eq!(
        decompress_into(&fdict, &mut out, &mut scratch),
        Err(Error::UnsupportedDictionary)
    );

    // Bad Adler-32 checksum.
    let mut bad_adler = valid.clone();
    let last = bad_adler.len() - 1;
    bad_adler[last] ^= 0x01;
    assert_eq!(
        decompress_into(&bad_adler, &mut out, &mut scratch),
        Err(Error::BadChecksum)
    );

    // Trailing bytes after Adler-32.
    let mut trailing = valid.clone();
    trailing.push(0x00);
    assert_eq!(
        decompress_into(&trailing, &mut out, &mut scratch),
        Err(Error::Malformed)
    );

    // Truncated DEFLATE stream (missing bytes before trailer).
    let mut truncated = valid.clone();
    truncated.remove(valid.len() - 5);
    assert!(decompress_into(&truncated, &mut out, &mut scratch).is_err());

    // Reserved BTYPE = 11.
    let mut bw = BitWriter::new_zlib();
    bw.write_bits(1, 1); // BFINAL = 1
    bw.write_bits(3, 2); // BTYPE = 11 (invalid)
    let bad_btype = bw.finish(b"");
    assert_eq!(
        decompress_into(&bad_btype, &mut out, &mut scratch),
        Err(Error::Malformed)
    );

    // Stored block with LEN != !NLEN.
    let mut bad_stored = vec![0x78, 0x01, 0x01, 0x04, 0x00, 0x00, 0x00, 1, 2, 3, 4];
    bad_stored.extend_from_slice(&adler32_scalar(&[1, 2, 3, 4]).to_be_bytes());
    assert_eq!(
        decompress_into(&bad_stored, &mut out, &mut scratch),
        Err(Error::Malformed)
    );
}

#[test]
fn rejects_match_distance_outside_declared_cinfo_window() {
    /// Craft a valid RFC 1950/1951 fixed-Huffman zlib stream with the given `cinfo` (`0..=7`),
    /// emitting `prefix_len` distinct literals, then one length-3 match at `dist`, then
    /// `suffix_len` trailing literals, followed by EOB and a valid Adler-32 trailer.
    fn craft_fixed_window_stream(
        cinfo: u8,
        prefix_len: usize,
        dist: usize,
        suffix_len: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        let cmf = (cinfo << 4) | 8;
        let flg = ((31 - ((cmf as u16 * 256) % 31)) % 31) as u8;
        let mut bw = BitWriter {
            out: vec![cmf, flg],
            bitbuf: 0,
            bits: 0,
        };
        bw.write_bits(1, 1); // BFINAL = 1
        bw.write_bits(1, 2); // BTYPE = 01 (fixed Huffman)

        let mut expected = Vec::with_capacity(prefix_len + 3 + suffix_len);
        // Literals in 0..=143 use 8-bit fixed codes `48 + sym` (MSB-first).
        for i in 0..prefix_len {
            let b = (i % 100) as u8 + 1;
            bw.write_bits((48u8 + b).reverse_bits() as u32, 8);
            expected.push(b);
        }

        // Length 3 is fixed symbol 257: 7-bit code 0b0000001 -> reversed 0b1000000 (64).
        bw.write_bits(0b100_0000, 7);

        // Encode distance using RFC 1951 fixed 5-bit distance code + extra bits.
        let (dsym, extra_bits, extra_val): (u8, u32, u32) = match dist {
            193..=256 => (15, 6, (dist - 193) as u32),
            257..=384 => (16, 7, (dist - 257) as u32),
            385..=512 => (17, 7, (dist - 385) as u32),
            513..=768 => (18, 8, (dist - 513) as u32),
            _ => unreachable!("test distance {dist} not covered"),
        };
        bw.write_bits((dsym.reverse_bits() >> 3) as u32, 5);
        bw.write_bits(extra_val, extra_bits);
        for _ in 0..3 {
            let b = expected[expected.len() - dist];
            expected.push(b);
        }

        for i in 0..suffix_len {
            let b = ((i + 7) % 100) as u8 + 1;
            bw.write_bits((48u8 + b).reverse_bits() as u32, 8);
            expected.push(b);
        }

        // EOB (symbol 256): 7-bit code 0.
        bw.write_bits(0, 7);
        let stream = bw.finish(&expected);
        (stream, expected)
    }

    let mut scratch = ZlibScratch::new();

    // Tail path (`dst.len() <= FASTLOOP_OUT_MARGIN`): CINFO=0 declares a 256-byte window.
    {
        let (ok_stream, expected) = craft_fixed_window_stream(0, 257, 256, 0);
        let mut out = vec![0u8; expected.len()];
        assert_eq!(
            decompress_into(&ok_stream, &mut out, &mut scratch),
            Ok(expected.len())
        );
        assert_eq!(out, expected);

        let (bad_stream, expected) = craft_fixed_window_stream(0, 257, 257, 0);
        let mut out = vec![0u8; expected.len()];
        assert_eq!(
            decompress_into(&bad_stream, &mut out, &mut scratch),
            Err(Error::Malformed)
        );
    }

    // Fastloop path (both AVX2+BMI2 when `simd` is enabled and safe fastloop otherwise):
    // suffix of 400 bytes keeps the match well inside the fastloop margins.
    for (cinfo, window) in [(0u8, 256usize), (1u8, 512usize)] {
        let prefix_len = window + 1;

        let (ok_stream, expected) = craft_fixed_window_stream(cinfo, prefix_len, window, 400);
        let mut out = vec![0u8; expected.len()];
        assert_eq!(
            decompress_into(&ok_stream, &mut out, &mut scratch),
            Ok(expected.len())
        );
        assert_eq!(out, expected);

        let (bad_stream, expected) = craft_fixed_window_stream(cinfo, prefix_len, window + 1, 400);
        let mut out = vec![0u8; expected.len()];
        assert_eq!(
            decompress_into(&bad_stream, &mut out, &mut scratch),
            Err(Error::Malformed)
        );
    }
}

#[test]
fn public_error_and_scratch_traits() {
    for e in [
        Error::OutputTooSmall,
        Error::Malformed,
        Error::UnsupportedDictionary,
        Error::BadChecksum,
    ] {
        let as_error: &dyn core::error::Error = &e;
        assert!(as_error.to_string().contains("zlib"));
    }
    let scratch = ZlibScratch::default();
    assert!(format!("{scratch:?}").starts_with("ZlibScratch"));
    let mut cloned = scratch.clone();
    let mut stream = vec![0x78, 0x01, 0x01, 0x03, 0x00, 0xFC, 0xFF, b'a', b'b', b'c'];
    stream.extend_from_slice(&adler32(b"abc").to_be_bytes());
    let mut out = [0u8; 3];
    assert_eq!(decompress_into(&stream, &mut out, &mut cloned), Ok(3));
    assert_eq!(&out, b"abc");
}

#[test]
fn crc32_matches_known_vectors() {
    assert_eq!(crc32(b""), 0x0000_0000);
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    let data: Vec<u8> = (0..1027).map(|i| (i * 31 + 7) as u8).collect();
    // Reference bitwise IEEE 802.3 CRC-32.
    let mut c = !0u32;
    for &b in &data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    assert_eq!(crc32(&data), !c);
}

#[test]
fn gzip_single_multi_member_and_optional_headers() {
    use flate2::{Compression, GzBuilder, write::GzEncoder};
    use std::io::Write;

    let mut scratch = ZlibScratch::new();
    let payload1: Vec<u8> = (0..4096).map(|i| ((i / 11) ^ (i * 3)) as u8).collect();
    let payload2 = b"second concatenated gzip member!".to_vec();

    // Member 1 with FEXTRA, FNAME, FCOMMENT, and FHCRC.
    let mut m1 = Vec::new();
    {
        let mut enc = GzBuilder::new()
            .filename("test.bin")
            .comment("rfc1952 test")
            .extra(b"XY\x02\x00ab".to_vec())
            .write(&mut m1, Compression::default());
        enc.write_all(&payload1).unwrap();
        enc.finish().unwrap();
    }
    // Also inject FHCRC into m1 (bit 1 of FLG, CRC16 right before deflate stream).
    let mut m1_hcrc = m1.clone();
    m1_hcrc[3] |= 0x02;
    // Header ends after: 10 + (2+6 FEXTRA) + (9 FNAME) + (13 FCOMMENT) = 40.
    let hdr_end = 10 + 2 + 6 + "test.bin\0".len() + "rfc1952 test\0".len();
    let hcrc = (crc32(&m1_hcrc[..hdr_end]) & 0xFFFF) as u16;
    m1_hcrc.splice(hdr_end..hdr_end, hcrc.to_le_bytes());

    let mut m2 = Vec::new();
    {
        let mut enc = GzEncoder::new(&mut m2, Compression::fast());
        enc.write_all(&payload2).unwrap();
        enc.finish().unwrap();
    }

    // Concatenated multi-member stream.
    let mut multi = m1_hcrc.clone();
    multi.extend_from_slice(&m2);
    let mut expected = payload1.clone();
    expected.extend_from_slice(&payload2);

    let mut out = vec![0u8; expected.len()];
    let n = decompress_gzip_into(&multi, &mut out, &mut scratch).unwrap();
    assert_eq!(n, expected.len());
    assert_eq!(out, expected);

    // OutputTooSmall
    let mut small = vec![0u8; expected.len() - 1];
    assert_eq!(
        decompress_gzip_into(&multi, &mut small, &mut scratch),
        Err(Error::OutputTooSmall)
    );

    // Corrupt FHCRC -> BadChecksum
    let mut bad_hcrc = m1_hcrc.clone();
    bad_hcrc[hdr_end] ^= 1;
    assert_eq!(
        decompress_gzip_into(&bad_hcrc, &mut out, &mut scratch),
        Err(Error::BadChecksum)
    );

    // Corrupt CRC32 -> BadChecksum
    let mut bad_crc = m2.clone();
    let len = bad_crc.len();
    bad_crc[len - 8] ^= 1;
    assert_eq!(
        decompress_gzip_into(&bad_crc, &mut out, &mut scratch),
        Err(Error::BadChecksum)
    );

    // Corrupt ISIZE -> BadChecksum
    let mut bad_isize = m2.clone();
    bad_isize[len - 1] ^= 1;
    assert_eq!(
        decompress_gzip_into(&bad_isize, &mut out, &mut scratch),
        Err(Error::BadChecksum)
    );

    // Reserved FLG bits -> Malformed
    let mut bad_flg = m2.clone();
    bad_flg[3] |= 0x20;
    assert_eq!(
        decompress_gzip_into(&bad_flg, &mut out, &mut scratch),
        Err(Error::Malformed)
    );

    // Trailing garbage -> Malformed
    let mut trailing = m2.clone();
    trailing.push(0x99);
    assert_eq!(
        decompress_gzip_into(&trailing, &mut out, &mut scratch),
        Err(Error::Malformed)
    );
}

#[test]
fn raw_deflate_roundtrip() {
    use flate2::{Compression, write::DeflateEncoder};
    use std::io::Write;

    let payload = b"raw deflate payload repeated repeated repeated 1234567890".repeat(20);
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&payload).unwrap();
    let mut comp = enc.finish().unwrap();
    let raw_len = comp.len();
    comp.extend_from_slice(b"TRAILING");

    let mut scratch = ZlibScratch::new();
    let mut out = vec![0u8; payload.len()];
    let (consumed, written) = decompress_raw_into(&comp, &mut out, &mut scratch).unwrap();
    assert_eq!(consumed, raw_len);
    assert_eq!(written, payload.len());
    assert_eq!(out, payload);
}

#[test]
fn dynamic_block_accepts_hdist_31_and_32_and_rejects_reserved_distance_codes() {
    // Minimal LSB bit writer for crafting RFC 1951 dynamic Huffman blocks.
    struct BitWriter {
        buf: Vec<u8>,
        acc: u64,
        bits: u32,
    }
    impl BitWriter {
        fn new() -> Self {
            Self {
                buf: Vec::new(),
                acc: 0,
                bits: 0,
            }
        }
        fn push(&mut self, val: u64, n: u32) {
            self.acc |= (val & ((1u64 << n) - 1)) << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.buf.push((self.acc & 0xFF) as u8);
                self.acc >>= 8;
                self.bits -= 8;
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.buf.push((self.acc & 0xFF) as u8);
            }
            self.buf
        }
    }

    // 1. Exact issue #48 reproducer (HDIST = 32, decodes to "A").
    let repro: [u8; 46] = [
        0x05, 0xdf, 0x01, 0x04, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x03, 0x00, 0x00, 0x00,
        0x02,
    ];
    let mut scratch = ZlibScratch::new();
    let mut out = [0u8; 4];
    let (_, written) = decompress_raw_into(&repro, &mut out, &mut scratch).unwrap();
    assert_eq!(&out[..written], b"A");

    // Helper: build a dynamic block with custom `hdist` (31 or 32), optional dummy code on
    // reserved distance symbol `hdist - 1`, and optional match emitting distance symbol 0 or 31.
    // Precode alphabet: symbols {0, 1, 2} with lengths {1, 2, 2} -> codes 0 -> 0, 1 -> 01 (rev 10),
    // 2 -> 11 (rev 11). PRECODE_ORDER indices: 0 is at pos 3, 1 at pos 17, 2 at pos 15 -> HCLEN = 18.
    let build_block = |hdist: usize, reserved_len: u8, emit_reserved_dist: bool| -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.push(1, 1); // BFINAL = 1
        bw.push(2, 2); // BTYPE = 10 (dynamic)
        let hlit = 258usize; // symbols 0..=257 (includes lit 'A'=65, EOB=256, len3=257)
        bw.push((hlit - 257) as u64, 5);
        bw.push((hdist - 1) as u64, 5);
        let hclen = 18usize;
        bw.push((hclen - 4) as u64, 4);
        let mut pre_lens = [0u8; 19];
        pre_lens[0] = 1;
        pre_lens[1] = 2;
        pre_lens[2] = 2;
        for &sym in &super::PRECODE_ORDER[..hclen] {
            bw.push(u64::from(pre_lens[sym]), 3);
        }
        let emit_len = |bw: &mut BitWriter, l: u8| match l {
            0 => bw.push(0b0, 1),
            1 => bw.push(0b01, 2), // canonical 10 -> LSB 01
            2 => bw.push(0b11, 2), // canonical 11 -> LSB 11
            _ => unreachable!(),
        };
        // Lit/len tree: 'A'(65) -> len 1 (code 0), EOB(256) -> len 2 (code 10 -> LSB 01),
        // len3(257) -> len 2 (code 11 -> LSB 11).
        for sym in 0..hlit {
            let l = match sym {
                65 => 1,
                256 | 257 => 2,
                _ => 0,
            };
            emit_len(&mut bw, l);
        }
        // Distance tree: sym 0 -> len 1 (code 0); sym (hdist - 1) -> reserved_len (0 or 1 -> code 1).
        for sym in 0..hdist {
            let l = if sym == 0 {
                1
            } else if sym == hdist - 1 {
                reserved_len
            } else {
                0
            };
            emit_len(&mut bw, l);
        }
        // Data: literal 'A' (0), then length-3 match (11) with distance code 0 or 1, then EOB (01).
        bw.push(0b0, 1); // 'A'
        bw.push(0b11, 2); // len = 3 (sym 257)
        bw.push(u64::from(emit_reserved_dist), 1); // dist sym 0 (dist=1) or reserved sym (hdist-1)
        bw.push(0b01, 2); // EOB (sym 256)
        bw.finish()
    };

    // 2. HDIST = 31 and HDIST = 32 with zero-length or unused reserved distance symbols decode "AAAA".
    for (hdist, reserved_len) in [(31, 0), (32, 0), (31, 1), (32, 1)] {
        let stream = build_block(hdist, reserved_len, false);
        let (_, n) = decompress_raw_into(&stream, &mut out, &mut scratch).unwrap();
        assert_eq!(
            &out[..n],
            b"AAAA",
            "hdist={hdist}, reserved_len={reserved_len}"
        );
    }

    // 3. Emitting reserved distance symbol 30 or 31 in the bitstream is rejected as Malformed.
    for hdist in [31, 32] {
        let bad = build_block(hdist, 1, true);
        assert_eq!(
            decompress_raw_into(&bad, &mut out, &mut scratch),
            Err(Error::Malformed),
            "expected Malformed when reserved distance symbol {} is emitted",
            hdist - 1
        );
    }
}
