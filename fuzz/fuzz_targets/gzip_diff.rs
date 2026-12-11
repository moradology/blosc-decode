//! Differential fuzzer for `blosc_decode::zlib::decompress_gzip_into` against
//! `flate2::read::MultiGzDecoder` (`zlib-rs`).
//!
//! Mode 0: arbitrary raw bytes + capacity.
//! Mode 1: multi-member GZIP streams built via `flate2::GzBuilder` (with optional FEXTRA, FNAME,
//! FCOMMENT, FHCRC) plus single-byte mutations / truncation / trailing bytes.
#![no_main]

use std::cell::RefCell;
use std::io::{Read, Write};

use arbitrary::{Arbitrary, Unstructured};
use blosc_decode::zlib::{self, Error, ZlibScratch};
use libfuzzer_sys::fuzz_target;

const GUARD: usize = 32;
const GUARD_BYTE: u8 = 0xA5;
const MAX_CAP: usize = 65_536;

thread_local! {
    static SCRATCH: RefCell<ZlibScratch> = RefCell::new(ZlibScratch::new());
}

fn ref_gzip(src: &[u8], cap: usize) -> Option<Vec<u8>> {
    let mut dec = flate2::read::MultiGzDecoder::new(src);
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match dec.read(&mut buf) {
            Ok(0) => return Some(out),
            Ok(n) => {
                if out.len() + n > cap {
                    return None;
                }
                out.extend_from_slice(&buf[..n]);
            }
            Err(_) => return None,
        }
    }
}

#[derive(Arbitrary, Debug)]
struct MemberSpec {
    payload: Vec<u8>,
    extra: Option<Vec<u8>>,
    fname: Option<Vec<u8>>,
    comment: Option<Vec<u8>>,
    add_hcrc: bool,
    level: u8,
}

#[derive(Arbitrary, Debug)]
struct StructuredInput {
    members: Vec<MemberSpec>,
    corrupt: Option<(u16, u8)>,
    truncate: u8,
    trailing: Vec<u8>,
    cap_delta: i8,
}

fn check_diff(src: &[u8], cap: usize, expect_clean: Option<&[u8]>) {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let mut ours = vec![GUARD_BYTE; 2 * GUARD + cap];
        let got = zlib::decompress_gzip_into(src, &mut ours[GUARD..GUARD + cap], &mut scratch);
        assert!(
            ours[..GUARD].iter().all(|&b| b == GUARD_BYTE)
                && ours[GUARD + cap..].iter().all(|&b| b == GUARD_BYTE),
            "guard bytes corrupted"
        );

        if let Some(exp) = expect_clean {
            let n = got.expect("clean gzip must decode");
            assert_eq!(n, exp.len());
            assert_eq!(&ours[GUARD..GUARD + n], exp);
            return;
        }

        let want = ref_gzip(src, cap);
        match (got, want) {
            (Ok(n), Some(ref_out)) => {
                assert_eq!(n, ref_out.len(), "gzip len mismatch vs MultiGzDecoder");
                assert_eq!(
                    &ours[GUARD..GUARD + n],
                    ref_out.as_slice(),
                    "gzip bytes mismatch vs MultiGzDecoder"
                );
            }
            (Ok(n), None) => {
                panic!("blosc-decode accepted ({n} B) gzip that MultiGzDecoder rejected: src={src:?}");
            }
            (Err(Error::OutputTooSmall), _) => {}
            (Err(_), None) => {}
            (Err(e), Some(ref_out)) => {
                // MultiGzDecoder accepts empty input as 0 bytes and ignores FHCRC/reserved flags in some paths;
                // blosc-decode strictly requires >= 1 member and validates FHCRC & reserved FLG bits.
                if !src.is_empty() && (src.len() >= 18 && (src[3] & 0xE0) == 0 && (src[3] & 0x02) == 0) {
                    // Check if MultiGzDecoder accepted trailing non-gzip garbage (which MultiGzDecoder
                    // may ignore in some versions); only flag if the stream has exact framing.
                    let mut single_ok = false;
                    let mut d = flate2::read::GzDecoder::new(src);
                    let mut s_out = Vec::new();
                    if d.read_to_end(&mut s_out).is_ok() && s_out == ref_out {
                        single_ok = true;
                    }
                    if single_ok && src.len() >= 18 {
                        // Still allow if trailing bytes exist after single member (GzDecoder ignores trailing).
                        if let Ok((consumed, _)) = zlib::decompress_raw_into(&src[10..], &mut vec![0u8; ref_out.len()], &mut scratch) {
                            if 10 + consumed + 8 == src.len() {
                                panic!("blosc-decode rejected ({e:?}) valid single-member gzip ({} B): src={src:?}", ref_out.len());
                            }
                        }
                    }
                }
            }
        }
    });
}

fuzz_target!(|data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };
    if mode & 1 == 0 {
        if rest.len() < 2 {
            return;
        }
        let cap = u16::from_le_bytes([rest[0], rest[1]]) as usize % (MAX_CAP + 1);
        check_diff(&rest[2..], cap, None);
    } else {
        let Ok(inp) = StructuredInput::arbitrary(&mut Unstructured::new(rest)) else {
            return;
        };
        let mut expected = Vec::new();
        let mut stream = Vec::new();
        for m in inp.members.iter().take(3) {
            let pay = &m.payload[..m.payload.len().min(2048)];
            if expected.len() + pay.len() > MAX_CAP {
                break;
            }
            let mut b = flate2::GzBuilder::new();
            let mut hdr_len = 10usize;
            if let Some(ex) = &m.extra {
                let ex = &ex[..ex.len().min(32)];
                b = b.extra(ex.to_vec());
                hdr_len += 2 + ex.len();
            }
            if let Some(fnm) = &m.fname {
                let clean: Vec<u8> = fnm.iter().copied().filter(|&c| c != 0).take(16).collect();
                hdr_len += clean.len() + 1;
                b = b.filename(clean);
            }
            if let Some(cmt) = &m.comment {
                let clean: Vec<u8> = cmt.iter().copied().filter(|&c| c != 0).take(16).collect();
                hdr_len += clean.len() + 1;
                b = b.comment(clean);
            }
            let mut member = Vec::new();
            let lvl = flate2::Compression::new(u32::from(m.level % 10));
            {
                let mut w = b.write(&mut member, lvl);
                w.write_all(pay).unwrap();
                w.finish().unwrap();
            }
            if m.add_hcrc && hdr_len <= member.len() {
                member[3] |= 0x02;
                let hcrc = (zlib::crc32(&member[..hdr_len]) & 0xFFFF) as u16;
                member.splice(hdr_len..hdr_len, hcrc.to_le_bytes());
            }
            stream.extend_from_slice(&member);
            expected.extend_from_slice(pay);
        }
        if stream.is_empty() {
            return;
        }
        check_diff(&stream, expected.len(), Some(&expected));

        // Now mutate and check differential parity.
        let mut mutated = stream;
        if let Some((at, xor)) = inp.corrupt {
            if !mutated.is_empty() && xor != 0 {
                let idx = usize::from(at) % mutated.len();
                mutated[idx] ^= xor;
            }
        }
        if inp.truncate > 0 {
            let nl = mutated.len().saturating_sub(usize::from(inp.truncate));
            mutated.truncate(nl);
        }
        if !inp.trailing.is_empty() {
            mutated.extend_from_slice(&inp.trailing[..inp.trailing.len().min(8)]);
        }
        let cap = (expected.len() as isize + isize::from(inp.cap_delta)).clamp(0, MAX_CAP as isize)
            as usize;
        check_diff(&mutated, cap, None);
    }
});
