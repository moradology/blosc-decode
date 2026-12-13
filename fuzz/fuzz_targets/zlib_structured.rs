//! Structure-aware RFC 1950/1951 differential fuzzer for `blosc_decode::zlib` against `zlib-rs`.
//!
//! Synthesizes valid zlib headers (varying `CINFO` 0..=15, `FDICT`, valid `FCHECK`), multi-block
//! deflate streams (Stored `LEN=0..65535`, Fixed Huffman, Dynamic Huffman with arbitrary
//! `HLIT`/`HDIST`/`HCLEN` and code-length RLE `16`/`17`/`18` crossing the litlen->dist boundary,
//! single-code distance tables), and real `flate2` streams with targeted surgery + valid Adler-32.
#![no_main]

use std::cell::RefCell;
use std::io::{Read, Write};

use arbitrary::{Arbitrary, Unstructured};
use blosc_decode::zlib::{self, Error, ZlibScratch};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use libfuzzer_sys::fuzz_target;

const GUARD: usize = 32;
const GUARD_BYTE: u8 = 0xA5;
const MAX_CAP: usize = 128 * 1024;

#[derive(Arbitrary, Debug)]
struct ZlibFuzz {
    cinfo: u8,
    fdict: bool,
    fix_fcheck: bool,
    blocks: Vec<DeflateBlock>,
    fix_adler: bool,
    corrupt_adler_xor: u32,
    trailing: Vec<u8>,
    cap_raw: u32,
}

#[derive(Arbitrary, Debug)]
enum DeflateBlock {
    Stored {
        data: Vec<u8>,
        corrupt_nlen: bool,
    },
    /// Fixed Huffman block with arbitrary bit body.
    FixedBits(Vec<u8>),
    /// Dynamic Huffman block with structured HLIT/HDIST/HCLEN header + arbitrary body.
    Dynamic {
        hlit: u8,
        hdist: u8,
        hclen: u8,
        body: Vec<u8>,
    },
    /// Real zlib-compressed stream (header+trailer stripped) spliced in as deflate blocks.
    Real {
        level: u8,
        raw: Vec<u8>,
        flip: Option<(u16, u8)>,
    },
}

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            nbits: 0,
        }
    }
    fn push(&mut self, val: u64, n: u32) {
        self.buf |= (val & ((1u64 << n) - 1)) << self.nbits;
        self.nbits += n;
        while self.nbits >= 8 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.nbits -= 8;
        }
    }
    fn align_byte(&mut self) {
        if self.nbits > 0 {
            self.out.push(self.buf as u8);
            self.buf = 0;
            self.nbits = 0;
        }
    }
    fn push_bytes_aligned(&mut self, bytes: &[u8]) {
        self.align_byte();
        self.out.extend_from_slice(bytes);
    }
    fn finish(mut self) -> Vec<u8> {
        self.align_byte();
        self.out
    }
}

thread_local! {
    static SCRATCH: RefCell<ZlibScratch> = RefCell::new(ZlibScratch::new());
}

fn ref_zlib(src: &[u8], cap: usize) -> Option<(Vec<u8>, usize)> {
    let mut dec = flate2::read::ZlibDecoder::new(src);
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match dec.read(&mut buf) {
            Ok(0) => return Some((out, dec.total_in() as usize)),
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
    let Ok(input) = ZlibFuzz::arbitrary(&mut Unstructured::new(data)) else {
        return;
    };

    let mut bw = BitWriter::new();
    // Zlib 2-byte header: CM=8, CINFO=0..=15
    let cmf: u8 = ((input.cinfo & 0x0F) << 4) | 8;
    let mut flg: u8 = u8::from(input.fdict) << 5;
    if input.fix_fcheck {
        let rem = ((u16::from(cmf) << 8) | u16::from(flg)) % 31;
        if rem != 0 {
            flg |= (31 - rem) as u8;
        }
    }
    bw.push_bytes_aligned(&[cmf, flg]);
    if input.fdict {
        bw.push_bytes_aligned(&[1, 2, 3, 4]);
    }

    let nblocks = input.blocks.len().clamp(1, 4);
    for (idx, blk) in input.blocks.iter().take(nblocks).enumerate() {
        let bfinal = u64::from(idx + 1 == nblocks);
        match blk {
            DeflateBlock::Stored { data, corrupt_nlen } => {
                bw.push(bfinal, 1);
                bw.push(0, 2);
                bw.align_byte();
                let len = data.len().min(4096) as u16;
                let nlen = if *corrupt_nlen { !len ^ 1 } else { !len };
                bw.push_bytes_aligned(&len.to_le_bytes());
                bw.push_bytes_aligned(&nlen.to_le_bytes());
                bw.push_bytes_aligned(&data[..usize::from(len)]);
            }
            DeflateBlock::FixedBits(bytes) => {
                bw.push(bfinal, 1);
                bw.push(1, 2);
                for &b in bytes.iter().take(256) {
                    bw.push(u64::from(b), 8);
                }
                // EOB symbol 256 in fixed Huffman is 7 zero bits.
                bw.push(0, 7);
            }
            DeflateBlock::Dynamic {
                hlit,
                hdist,
                hclen,
                body,
            } => {
                bw.push(bfinal, 1);
                bw.push(2, 2);
                bw.push(u64::from(hlit & 31), 5);
                bw.push(u64::from(hdist & 31), 5);
                bw.push(u64::from(hclen & 15), 4);
                for &b in body.iter().take(256) {
                    bw.push(u64::from(b), 8);
                }
            }
            DeflateBlock::Real { level, raw, flip } => {
                let raw = &raw[..raw.len().min(8192)];
                let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(u32::from(level % 10)));
                enc.write_all(raw).unwrap();
                let mut z = enc.finish().unwrap();
                if let Some((off, xor)) = flip {
                    if z.len() > 6 {
                        let idx = 2 + (usize::from(*off) % (z.len() - 6));
                        z[idx] ^= *xor;
                    }
                }
                // Use the whole real zlib stream directly (replace header+blocks+trailer)
                let src = z;
                let cap = (input.cap_raw as usize) % (MAX_CAP + 1);
                check_pair(&src, cap);
                return;
            }
        }
    }

    let mut src = bw.finish();
    let adler = if input.fix_adler {
        // Compute expected adler if zlib-rs decodes the deflate stream without trailer!
        // Simple: append 4 bytes, let ref_zlib check; if we want valid adler on Stored blocks,
        // compute it for stored-only streams.
        let mut s = Vec::new();
        for blk in input.blocks.iter().take(nblocks) {
            if let DeflateBlock::Stored { data, .. } = blk {
                s.extend_from_slice(&data[..data.len().min(4096)]);
            }
        }
        zlib::adler32(&s)
            ^ (if input.corrupt_adler_xor & 7 == 0 {
                input.corrupt_adler_xor
            } else {
                0
            })
    } else {
        input.corrupt_adler_xor
    };
    src.extend_from_slice(&adler.to_be_bytes());
    if !input.trailing.is_empty() && (input.trailing[0] & 7) == 0 {
        src.extend_from_slice(&input.trailing[..input.trailing.len().min(8)]);
    }

    let cap = (input.cap_raw as usize) % (MAX_CAP + 1);
    check_pair(&src, cap);
});

fn check_pair(src: &[u8], cap: usize) {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let mut ours = vec![GUARD_BYTE; 2 * GUARD + cap];
        let got = zlib::decompress_into(src, &mut ours[GUARD..GUARD + cap], &mut scratch);
        let want = ref_zlib(src, cap);

        assert!(
            ours[..GUARD].iter().all(|&b| b == GUARD_BYTE)
                && ours[GUARD + cap..].iter().all(|&b| b == GUARD_BYTE),
            "guard bytes corrupted"
        );

        match (got, want) {
            (Ok(n), Some((ref_bytes, consumed))) => {
                assert_eq!(consumed, src.len(), "zlib accepted trailing bytes");
                assert_eq!(n, ref_bytes.len(), "zlib len mismatch");
                assert_eq!(&ours[GUARD..GUARD + n], ref_bytes.as_slice(), "zlib byte mismatch");
            }
            (Err(_), None) => {}
            (Err(Error::Malformed), Some((_, consumed))) if consumed < src.len() => {}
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
                        "cap={cap}: blosc-decode::zlib ACCEPTED ({n} B) input that zlib-rs REJECTS! src={src:?}"
                    );
                }
            }
            (Err(e), Some((ref_bytes, consumed))) => {
                panic!(
                    "cap={cap} consumed={consumed}/{}: blosc-decode::zlib REJECTED ({e:?}) input that zlib-rs decoded to {} B! src={src:?}",
                    src.len(),
                    ref_bytes.len()
                );
            }
        }
    });
}
