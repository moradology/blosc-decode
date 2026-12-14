//! `zlib_diff`: differential fuzz target comparing `blosc_decode::zlib::decompress_into`
//! against `flate2::read::ZlibDecoder` (`zlib-rs`).
#![no_main]

use std::cell::RefCell;
use std::io::Read;

use arbitrary::{Arbitrary, Unstructured};
use blosc_decode::zlib::{self, Error, ZlibScratch};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use libfuzzer_sys::fuzz_target;
use std::io::Write;

const GUARD: usize = 32;
const GUARD_BYTE: u8 = 0xA5;
const MAX_CAPACITY: u32 = 256 * 1024;
const PARAMS_LEN: usize = 4;
const CANARY_RAW: &[u8] = b"zlib-canary-0123456789abcdef";

#[derive(Arbitrary, Debug)]
struct Params {
    dst_capacity: u32,
}

struct Ctx {
    scratch: ZlibScratch,
    canary_zlib: Vec<u8>,
}

thread_local! {
    static CTX: RefCell<Ctx> = RefCell::new({
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(CANARY_RAW).unwrap();
        let canary_zlib = enc.finish().unwrap();
        Ctx {
            scratch: ZlibScratch::new(),
            canary_zlib,
        }
    });
}

fn ref_zlib_decompress(src: &[u8], cap: usize) -> Option<(Vec<u8>, usize)> {
    let mut dec = flate2::read::ZlibDecoder::new(src);
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match dec.read(&mut buf) {
            Ok(0) => {
                let consumed = dec.total_in() as usize;
                return Some((out, consumed));
            }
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

fuzz_target!(|data: &[u8]| {
    let (head, src) = data.split_at(data.len().min(PARAMS_LEN));
    let Ok(params) = Params::arbitrary(&mut Unstructured::new(head)) else {
        return;
    };
    let cap = (params.dst_capacity % (MAX_CAPACITY + 1)) as usize;

    CTX.with(|cell| {
        let mut ctx = cell.borrow_mut();
        let mut ours = vec![GUARD_BYTE; 2 * GUARD + cap];
        let got = zlib::decompress_into(src, &mut ours[GUARD..GUARD + cap], &mut ctx.scratch);
        let want = ref_zlib_decompress(src, cap);

        assert!(
            ours[..GUARD].iter().all(|&b| b == GUARD_BYTE)
                && ours[GUARD + cap..].iter().all(|&b| b == GUARD_BYTE),
            "blosc-decode::zlib wrote outside destination bounds"
        );

        match (got, want) {
            (Ok(n), Some((ref_bytes, consumed))) => {
                assert_eq!(
                    consumed,
                    src.len(),
                    "blosc-decode::zlib accepted trailing data (consumed {consumed} of {})",
                    src.len()
                );
                assert_eq!(n, ref_bytes.len(), "zlib decoded length mismatch");
                assert_eq!(
                    &ours[GUARD..GUARD + n],
                    ref_bytes.as_slice(),
                    "zlib decoded bytes differ from zlib-rs"
                );
            }
            (Err(_), None) => {}
            (Err(Error::Malformed), Some((_, consumed))) if consumed < src.len() => {
                // Intentional: blosc-decode::zlib rejects trailing bytes after the zlib trailer.
            }
            (Ok(n), None) => {
                // Intentional RFC 1951 divergence (PR #50): blosc-decode accepts valid dynamic
                // DEFLATE blocks with HDIST 31 or 32 (`hdist_code >= 30`), which zlib-rs rejects.
                let is_hdist_31_32 = src.len() >= 4 && {
                    let bits = u16::from_le_bytes([src[2], src[3]]);
                    let btype = (bits >> 1) & 0b11;
                    let hdist_code = (bits >> 8) & 0x1f;
                    btype == 2 && hdist_code >= 30
                };
                if !is_hdist_31_32 {
                    panic!(
                        "cap={cap}: blosc-decode::zlib ACCEPTED ({n} B) input that zlib-rs REJECTS! src_len={}",
                        src.len()
                    );
                }
            }
            (Err(e), Some((ref_bytes, consumed))) => {
                panic!(
                    "cap={cap} consumed={consumed}/{}: blosc-decode::zlib REJECTED ({e:?}) input that zlib-rs decoded to {} B!",
                    src.len(),
                    ref_bytes.len()
                );
            }
        }

        let Ctx {
            canary_zlib,
            scratch,
        } = &mut *ctx;
        let mut canary_out = [0u8; 64];
        let cn = zlib::decompress_into(canary_zlib, &mut canary_out, scratch)
            .expect("ZlibScratch poisoned");
        assert_eq!(&canary_out[..cn], CANARY_RAW);
    });
});
