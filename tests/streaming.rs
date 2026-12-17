//! Differential checks against the whole decoder and c-blosc's original bytes.
use blosc_decode::{
    CodecProvider, Compressor, DecodeLimits, Error, Header, StreamingBloscDecoder, decompress,
};

const LZ4: &[u8] = include_bytes!("fixtures/blosc_reference/lz4_bitshuffle_i4_19387_bs65536.blosc");

fn compare(encoded: &[u8], raw: &[u8]) {
    let expected = decompress(encoded).unwrap();
    assert_eq!(expected, raw);
    let h = Header::parse(encoded).unwrap();
    let mut d = StreamingBloscDecoder::new(DecodeLimits::default());
    let mut output = vec![0; raw.len() + 1];
    for step in [1, 7, 257, encoded.len()] {
        d.reset();
        let mut seen = vec![false; h.nblocks()];
        for part in encoded.chunks(step) {
            let n = d
                .push(part, |range, b| {
                    let j = range.start / h.blocksize();
                    assert!(!std::mem::replace(&mut seen[j], true));
                    assert_eq!(Some(range.clone()), h.block_range(j));
                    assert_eq!(b, &expected[range]);
                    Ok(())
                })
                .unwrap();
            assert_eq!(n, part.len());
        }
        assert_eq!(d.header(), Some(&h));
        assert_eq!(d.finish(), Ok(raw.len()));
        assert!(seen.iter().all(|&v| v));
        d.reset();
        output.fill(0xab);
        for part in encoded.chunks(step) {
            assert_eq!(d.push_into(part, &mut output), Ok(part.len()));
        }
        assert_eq!(d.finish(), Ok(raw.len()));
        assert_eq!(&output[..raw.len()], raw);
        assert_eq!(output[raw.len()], 0xab);
    }
}

#[test]
fn reference_and_split_matrix() {
    let mut count = 0;
    for dir in ["blosc_reference", "blosc_split"] {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(dir);
        for file in std::fs::read_dir(&root).unwrap() {
            let path = file.unwrap().path();
            if path.extension().is_none_or(|s| s != "blosc") {
                continue;
            }
            let encoded = std::fs::read(&path).unwrap();
            if matches!(
                Header::parse(&encoded),
                Err(Error::Unsupported(
                    blosc_decode::Unsupported::CodecDisabled(_)
                ))
            ) {
                continue;
            }
            let raw = if dir == "blosc_split" {
                root.join(format!(
                    "{}.raw.bin",
                    path.file_name()
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .split('.')
                        .next()
                        .unwrap()
                ))
            } else {
                path.with_extension("raw")
            };
            compare(&encoded, &std::fs::read(raw).unwrap());
            count += 1;
        }
    }
    assert!(count >= 18);
    #[cfg(all(feature = "zstd", feature = "zlib"))]
    assert!(count >= 60);
}

fn frame(flags: u8, n: u32, block: u32, words: &[u32]) -> Vec<u8> {
    let mut b = vec![2, 1, flags, 1];
    for v in [n, block, 16 + 4 * words.len() as u32].iter().chain(words) {
        b.extend(v.to_le_bytes());
    }
    b
}

#[test]
fn physical_order_partial_delivery_and_trailing_bytes() {
    compare(&frame(0, 0, 0, &[]), &[]);
    compare(&frame(2, 8, 3, &[1, 2]), &[1, 0, 0, 0, 2, 0, 0, 0]);
    let mut b = frame(0, 8, 4, &[32, 24, 4, 2, 4, 1]);
    compare(&b, &[1, 0, 0, 0, 2, 0, 0, 0]);
    let mut d = StreamingBloscDecoder::new(DecodeLimits::default());
    for end in 0..b.len() {
        d.reset();
        d.push(&b[..end], |_, _| Ok(())).unwrap();
        assert!(d.finish().is_err());
    }
    d.reset();
    b.extend(b"extra");
    let mut starts = Vec::new();
    d.push(&b[..32], |r, _| {
        starts.push(r.start);
        Ok(())
    })
    .unwrap();
    assert_eq!(starts, [4]);
    assert_eq!(
        d.push(&b[32..], |r, _| {
            starts.push(r.start);
            Ok(())
        }),
        Ok(8)
    );
    assert_eq!(starts, [4, 0]);
    assert_eq!(d.finish(), Ok(8));
}

#[test]
fn malformed_and_limits() {
    compare(&frame(0, 8, 4, &[24, 24, 0, 0]), &[0; 8]);
    for b in [
        frame(0, 8, 4, &[24, 25, 0, 0]),
        frame(0, 8, 4, &[20, 28, 0, 0]),
        frame(0, 8, 4, &[24, 28, 4, 0]),
        frame(0, 4, 4, &[20, u32::MAX]),
        frame(0, 4, 4, &[20, 1, 0xff]),
    ] {
        assert!(decompress(&b).is_err());
        let mut d = StreamingBloscDecoder::new(DecodeLimits::default());
        assert!(d.push(&b, |_, _| Ok(())).is_err());
        assert!(d.finish().is_err());
    }
    let mut d = StreamingBloscDecoder::new(DecodeLimits::new(8).with_max_working_bytes(19));
    let b = frame(0, 8, 4, &[24, 28, 0, 0]);
    assert!(matches!(
        d.push(&b, |_, _| Ok(())),
        Err(Error::WorkingLimitExceeded { .. })
    ));
    assert_eq!(d.allocated_bytes(), 0);
    d.reset();
    assert!(matches!(
        d.push(LZ4, |_, _| Ok(())),
        Err(Error::DecodedLimitExceeded { .. })
    ));
    d.reset();
    assert_eq!(
        d.push_into(&b, &mut [0; 7]),
        Err(Error::OutputTooSmall { needed: 8, got: 7 })
    );
    d.reset();
    let stop = Error::InvalidArgument("stop");
    assert_eq!(
        d.push(&frame(2, 8, 4, &[1, 2]), |_, _| Err(stop)),
        Err(stop)
    );
    assert!(d.push(&[], |_, _| Ok(())).is_err());
}

struct External(usize);
impl CodecProvider for External {
    fn decode(
        &mut self,
        c: Compressor,
        src: &[u8],
        dst: &mut [u8],
    ) -> Option<Result<usize, &'static str>> {
        self.0 += 1;
        match c {
            Compressor::Lz4 if self.0 % 2 == 1 => {
                Some(lz4_flex::block::decompress_into(src, dst).map_err(|_| "external lz4"))
            }
            Compressor::Zlib => {
                use std::io::Read;
                Some(
                    flate2::read::ZlibDecoder::new(src)
                        .read_exact(dst)
                        .map(|_| dst.len())
                        .map_err(|_| "external zlib"),
                )
            }
            _ => None,
        }
    }
}

#[test]
fn external_split_fallback_and_disabled_feature() {
    let mut d = StreamingBloscDecoder::new(DecodeLimits::default());
    for (b, raw) in [
        (
            LZ4,
            include_bytes!("fixtures/blosc_reference/lz4_bitshuffle_i4_19387_bs65536.raw")
                .as_slice(),
        ),
        (
            include_bytes!("fixtures/blosc_reference/zlib_shuffle_f4_4096.blosc").as_slice(),
            include_bytes!("fixtures/blosc_reference/zlib_shuffle_f4_4096.raw").as_slice(),
        ),
    ] {
        d.reset();
        let mut codec = External(0);
        let mut result = vec![0; raw.len()];
        for part in b.chunks(17) {
            d.push_with_codec(part, &mut codec, |r, bytes| {
                result[r].copy_from_slice(bytes);
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(d.finish(), Ok(raw.len()));
        assert_eq!(result, raw);
        assert!(codec.0 > 0);
        if b == LZ4 {
            assert!(codec.0 >= 2);
        } else if !cfg!(feature = "zlib") {
            assert!(Header::parse(b).is_err());
        }
    }
}

#[test]
fn external_zstd_direct_and_disjoint() {
    use blosc_decode::Scratch;
    use std::io::Read;
    struct Zstd;
    impl CodecProvider for Zstd {
        fn decode(
            &mut self,
            c: Compressor,
            src: &[u8],
            dst: &mut [u8],
        ) -> Option<Result<usize, &'static str>> {
            assert_eq!(c, Compressor::Zstd);
            let mut decoder = ruzstd::decoding::StreamingDecoder::new(src).unwrap();
            decoder.read_exact(dst).unwrap();
            assert_eq!(decoder.read(&mut [0]).unwrap(), 0);
            Some(Ok(dst.len()))
        }
    }
    let b = include_bytes!("fixtures/blosc_reference/zstd_bitshuffle_i4_3003_bs4096.blosc");
    let raw = include_bytes!("fixtures/blosc_reference/zstd_bitshuffle_i4_3003_bs4096.raw");
    let mut d = StreamingBloscDecoder::new(DecodeLimits::default());
    let mut out = vec![0; raw.len()];
    for part in b.chunks(113) {
        d.push_into_with_codec(part, &mut out, &mut Zstd).unwrap();
    }
    assert_eq!(d.finish(), Ok(raw.len()));
    assert_eq!(out, raw);
    let h = Header::parse_for_external_codec(b).unwrap();
    let table = &b[h.block_table_range().unwrap()];
    let mut scratch = Scratch::new();
    let mut block = vec![0; h.max_block_len()];
    for j in (0..h.nblocks()).rev() {
        let bytes = &b[h.block_compressed_range(table, j).unwrap()];
        let (n, used) = h
            .decode_block_slice_into_with_codec(j, bytes, &mut block, &mut scratch, Some(&mut Zstd))
            .unwrap();
        assert_eq!(used, bytes.len());
        assert_eq!(&block[..n], &raw[h.block_range(j).unwrap()]);
        assert!(scratch.allocated_bytes() <= h.max_block_len());
    }
}

#[test]
fn version_policy_and_outer_crc32c_trailer() {
    // A Zarr checksum following the Blosc payload belongs to the caller.
    fn crc32c(bytes: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0x82f63b78 & 0u32.wrapping_sub(crc & 1));
            }
        }
        !crc
    }
    assert_eq!(crc32c(b"123456789"), 0xe3069283);
    let mut bytes = LZ4.to_vec();
    bytes.extend(crc32c(LZ4).to_le_bytes());
    let expected = decompress(&bytes).unwrap();
    let mut out = vec![0; expected.len()];
    let mut decoder = StreamingBloscDecoder::new(DecodeLimits::default());
    let used = decoder.push_into(&bytes, &mut out).unwrap();
    assert_eq!(decoder.finish(), Ok(expected.len()));
    assert_eq!(out, expected);
    assert_eq!(bytes[used..], crc32c(&bytes[..used]).to_le_bytes());
    for version in [1, 3, 5] {
        decoder.reset();
        bytes[0] = version;
        assert_eq!(
            decoder.push_into(&bytes, &mut out).unwrap_err(),
            decompress(&bytes).unwrap_err()
        );
    }
}
