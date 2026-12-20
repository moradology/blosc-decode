//! Differential test comparing `blosc_decode::zstd` against `ruzstd` on committed
//! `tests/fixtures/blosc_reference/zstd_*.blosc` streams (runs with `zstd` alone, without `zlib`).

#![cfg(feature = "zstd")]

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
    Ok(out)
}

#[test]
fn differential_against_ruzstd_on_blosc_reference_zstd_frames() {
    let base =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/blosc_reference");
    let mut scratch = blosc_decode::zstd::ZstdScratch::new();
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
                    let n = blosc_decode::zstd::decompress_into(
                        frame,
                        &mut our_out,
                        1 << 20,
                        &mut scratch,
                    )
                    .unwrap();
                    assert_eq!(n, slen_uncomp);
                    assert_eq!(our_out, ref_out, "mismatch on {fname} block {b}");
                    // Prefixes of these libzstd-encoded blocks stop inside literals and matches.
                    for len in (0..slen_uncomp).step_by(7) {
                        let mut prefix = vec![0u8; len];
                        let got = blosc_decode::zstd::decompress_prefix_into(
                            frame,
                            &mut prefix,
                            1 << 20,
                            &mut scratch,
                        );
                        assert_eq!(got, Ok(len), "{fname} block {b} prefix {len}");
                        assert_eq!(prefix, ref_out[..len], "{fname} block {b} prefix {len}");
                    }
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
