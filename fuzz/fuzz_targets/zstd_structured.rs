//! Structure-aware differential fuzz target for `blosc_decode::zstd` against C `libzstd 1.6.0`.
//!
//! Generates syntactically valid multi-block ZSTD frames (Raw, RLE, Compressed with Raw/RLE/
//! Huffman/Treeless literals, all 64 LL/OF/ML mode combinations including Predefined/RLE/FSE/Repeat,
//! cross-block repeat tables and repeat offsets, optional checksums, and concatenated/skippable
//! frames) so libFuzzer hammers deep decoder state machines instead of failing on frame headers.
#![no_main]

use std::cell::RefCell;
use std::ffi::c_void;

use arbitrary::{Arbitrary, Unstructured};
use blosc_decode::zstd::{self, Error, ZstdScratch};
use libfuzzer_sys::fuzz_target;

const GUARD: usize = 32;
const GUARD_BYTE: u8 = 0xA5;
const MAX_CAP: usize = 256 * 1024;
const CANARY_RAW: &[u8] = b"structured-canary-0123456789abcdef";

#[derive(Arbitrary, Debug)]
struct FuzzInput {
    cap_raw: u32,
    wlog_raw: u8,
    use_multi_frame: bool,
    shrink_before: bool,
    frames: Vec<FrameItem>,
}

#[derive(Arbitrary, Debug)]
enum FrameItem {
    Skippable {
        magic_low: u8,
        payload: Vec<u8>,
    },
    Zstd(FrameSpec),
    /// A real libzstd-compressed (possibly multi-block!) frame with optional byte-level surgery.
    RealCompressed {
        level: u8,
        checksum: bool,
        content_size_flag: bool,
        target_block_size: u16,
        payload: Vec<u8>,
        flip1: Option<(u16, u8)>,
        flip2: Option<(u16, u8)>,
        truncate_by: u8,
    },
}

#[derive(Arbitrary, Debug)]
struct FrameSpec {
    single_segment: bool,
    has_checksum: bool,
    window_desc: u8,
    fcs_override: Option<u32>,
    blocks: Vec<BlockSpec>,
    checksum_xor: u32,
}

#[derive(Arbitrary, Debug)]
enum BlockSpec {
    Raw(Vec<u8>),
    Rle { byte: u8, len: u16 },
    Compressed { lits: LitSpec, seqs: SeqSpec },
}

#[derive(Arbitrary, Debug)]
enum LitSpec {
    Raw {
        size_fmt: u8,
        data: Vec<u8>,
    },
    Rle {
        size_fmt: u8,
        byte: u8,
        len: u16,
    },
    /// Compressed (type 2) or Treeless (type 3) literals with structured header + arbitrary body.
    Huf {
        treeless: bool,
        size_fmt: u8,
        regen_size: u16,
        body: Vec<u8>,
    },
}

#[derive(Arbitrary, Debug)]
enum SeqSpec {
    Zero1,
    Zero2 {
        trailing: Vec<u8>,
    },
    Custom {
        num_seq_mode: u8,
        num_seq_val: u16,
        ll_mode: u8,
        of_mode: u8,
        ml_mode: u8,
        reserved_bits: u8,
        ll_extra: Vec<u8>,
        of_extra: Vec<u8>,
        ml_extra: Vec<u8>,
        bitstream: Vec<u8>,
    },
}

fn push_block_header(out: &mut Vec<u8>, last: bool, btype: u32, size: usize) {
    let hdr: u32 = (u32::from(last)) | ((btype & 3) << 1) | ((size as u32) << 3);
    out.extend_from_slice(&hdr.to_le_bytes()[..3]);
}

fn encode_lit_section(out: &mut Vec<u8>, lits: &LitSpec) {
    match lits {
        LitSpec::Raw { size_fmt, data } => {
            let len = data.len().min(4095);
            match size_fmt % 3 {
                0 if len < 32 => {
                    out.push((len as u8) << 3);
                }
                1 => {
                    let h = ((len as u16) << 4) | 0b0100;
                    out.extend_from_slice(&h.to_le_bytes());
                }
                _ => {
                    let h = ((len as u32) << 4) | 0b1100;
                    out.extend_from_slice(&h.to_le_bytes()[..3]);
                }
            }
            out.extend_from_slice(&data[..len]);
        }
        LitSpec::Rle {
            size_fmt,
            byte,
            len,
        } => {
            let len = usize::from(*len).min(8192);
            match size_fmt % 3 {
                0 if len < 32 => {
                    out.push(((len as u8) << 3) | 1);
                }
                1 if len < 4096 => {
                    let h = ((len as u16) << 4) | 0b0101;
                    out.extend_from_slice(&h.to_le_bytes());
                }
                _ => {
                    let h = ((len as u32) << 4) | 0b1101;
                    out.extend_from_slice(&h.to_le_bytes()[..3]);
                }
            }
            out.push(*byte);
        }
        LitSpec::Huf {
            treeless,
            size_fmt,
            regen_size,
            body,
        } => {
            let btype: u32 = if *treeless { 3 } else { 2 };
            let sf = u32::from(*size_fmt & 3);
            let comp = body.len().min(4095) as u32;
            let regen = u32::from(*regen_size).min(4095);
            match sf {
                0 | 1 => {
                    let r = regen & 0x3FF;
                    let c = comp & 0x3FF;
                    let v = btype | (sf << 2) | (r << 4) | (c << 14);
                    out.extend_from_slice(&v.to_le_bytes()[..3]);
                    out.extend_from_slice(&body[..(c as usize).min(body.len())]);
                }
                2 => {
                    let r = regen & 0x3FFF;
                    let c = comp & 0x3FFF;
                    let v = btype | (sf << 2) | (r << 4) | (c << 18);
                    out.extend_from_slice(&v.to_le_bytes());
                    out.extend_from_slice(&body[..(c as usize).min(body.len())]);
                }
                _ => {
                    let r = regen & 0x3FFFF;
                    let c = comp & 0x3FFFF;
                    let v: u64 = u64::from(btype)
                        | (u64::from(sf) << 2)
                        | (u64::from(r) << 4)
                        | (u64::from(c) << 22);
                    out.extend_from_slice(&v.to_le_bytes()[..5]);
                    out.extend_from_slice(&body[..(c as usize).min(body.len())]);
                }
            }
        }
    }
}

fn encode_seq_section(out: &mut Vec<u8>, seqs: &SeqSpec) {
    match seqs {
        SeqSpec::Zero1 => out.push(0),
        SeqSpec::Zero2 { trailing } => {
            out.extend_from_slice(&[0x80, 0x00]);
            out.extend_from_slice(&trailing[..trailing.len().min(16)]);
        }
        SeqSpec::Custom {
            num_seq_mode,
            num_seq_val,
            ll_mode,
            of_mode,
            ml_mode,
            reserved_bits,
            ll_extra,
            of_extra,
            ml_extra,
            bitstream,
        } => {
            let n = usize::from(*num_seq_val).min(512).max(1);
            match num_seq_mode % 3 {
                0 if n < 128 => out.push(n as u8),
                1 => {
                    out.push(128 + ((n >> 8) as u8));
                    out.push((n & 0xFF) as u8);
                }
                _ => {
                    out.push(n.min(127) as u8);
                }
            }
            let ll = ll_mode & 3;
            let of = of_mode & 3;
            let ml = ml_mode & 3;
            // Bias reserved_bits heavily toward 0 so most inputs pass the header check.
            let res = if (*reserved_bits & 7) == 0 {
                reserved_bits & 3
            } else {
                0
            };
            out.push((ll << 6) | (of << 4) | (ml << 2) | res);
            for (mode, extra) in [(ll, ll_extra), (of, of_extra), (ml, ml_extra)] {
                match mode {
                    0 | 3 => {}                                                // Predefined or Repeat
                    1 => out.push(extra.first().copied().unwrap_or(0)),        // RLE symbol
                    2 => out.extend_from_slice(&extra[..extra.len().min(48)]), // FSE table
                    _ => unreachable!(),
                }
            }
            out.extend_from_slice(&bitstream[..bitstream.len().min(256)]);
        }
    }
}

fn build_frame(spec: &FrameSpec, out: &mut Vec<u8>) {
    out.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    let fcs_flag: u8 = if spec.fcs_override.is_some() {
        2 // 4-byte FCS
    } else if spec.single_segment {
        0 // 1-byte FCS when single_segment=1
    } else {
        0 // no FCS
    };
    let fhd =
        (fcs_flag << 6) | (u8::from(spec.single_segment) << 5) | (u8::from(spec.has_checksum) << 2);
    out.push(fhd);
    if !spec.single_segment {
        // Keep window descriptor mostly in 1 KiB..1 MiB range so frames pass window_cap.
        out.push(spec.window_desc & 0x57);
    }
    if let Some(fcs) = spec.fcs_override {
        out.extend_from_slice(&(fcs % (MAX_CAP as u32 + 1)).to_le_bytes());
    } else if spec.single_segment {
        out.push(32);
    }

    let nblocks = spec.blocks.len().clamp(1, 6);
    for (idx, blk) in spec.blocks.iter().take(nblocks).enumerate() {
        let last = idx + 1 == nblocks;
        match blk {
            BlockSpec::Raw(data) => {
                let len = data.len().min(4096);
                push_block_header(out, last, 0, len);
                out.extend_from_slice(&data[..len]);
            }
            BlockSpec::Rle { byte, len } => {
                let len = usize::from(*len).min(16384);
                push_block_header(out, last, 1, len);
                out.push(*byte);
            }
            BlockSpec::Compressed { lits, seqs } => {
                let mut body = Vec::new();
                encode_lit_section(&mut body, lits);
                encode_seq_section(&mut body, seqs);
                let len = body.len().min(16384);
                push_block_header(out, last, 2, len);
                out.extend_from_slice(&body[..len]);
            }
        }
    }
    if spec.blocks.is_empty() {
        push_block_header(out, true, 0, 0);
    }
    if spec.has_checksum {
        out.extend_from_slice(&spec.checksum_xor.to_le_bytes());
    }
}

struct Ctx {
    cctx: *mut zstd_sys::ZSTD_CCtx,
    dctx: *mut zstd_sys::ZSTD_DCtx,
    scratch: ZstdScratch,
    canary_zst: Vec<u8>,
}

impl Drop for Ctx {
    fn drop(&mut self) {
        unsafe {
            zstd_sys::ZSTD_freeCCtx(self.cctx);
            zstd_sys::ZSTD_freeDCtx(self.dctx);
        }
    }
}

thread_local! {
    static CTX: RefCell<Ctx> = RefCell::new({
        let cctx = unsafe { zstd_sys::ZSTD_createCCtx() };
        let dctx = unsafe { zstd_sys::ZSTD_createDCtx() };
        assert!(!cctx.is_null() && !dctx.is_null());
        let mut canary_zst = vec![0u8; 128];
        let n = unsafe {
            zstd_sys::ZSTD_compress(
                canary_zst.as_mut_ptr().cast::<c_void>(),
                canary_zst.len(),
                CANARY_RAW.as_ptr().cast::<c_void>(),
                CANARY_RAW.len(),
                3,
            )
        };
        assert_eq!(unsafe { zstd_sys::ZSTD_isError(n) }, 0);
        canary_zst.truncate(n);
        Ctx { cctx, dctx, scratch: ZstdScratch::new(), canary_zst }
    });
}

fn c_zstd_decompress(dctx: *mut zstd_sys::ZSTD_DCtx, src: &[u8], dst: &mut [u8]) -> Option<usize> {
    unsafe {
        zstd_sys::ZSTD_DCtx_reset(
            dctx,
            zstd_sys::ZSTD_ResetDirective::ZSTD_reset_session_and_parameters,
        );
        let n = zstd_sys::ZSTD_decompressDCtx(
            dctx,
            dst.as_mut_ptr().cast::<c_void>(),
            dst.len(),
            src.as_ptr().cast::<c_void>(),
            src.len(),
        );
        if zstd_sys::ZSTD_isError(n) != 0 {
            None
        } else {
            Some(n)
        }
    }
}

/// Independent RFC 8878 oracle used only when C `libzstd` accepts an input that `blosc-decode`
/// rejects with `Error::Malformed`. C `libzstd` 1.5.7 has two known permissive fast-path bugs
/// (`HUF_decompress4X{1,2}_usingDTable_internal_fast` omits `BIT_endOfDStream(&bit)` at
/// `huf_decompress.c:883,1709`; `FSE_readNCount_body` masks `bitCount &= 31` at
/// `entropy_common.c:125`). If `ruzstd` also rejects `src`, the input is genuinely malformed;
/// if `ruzstd` accepts it with matching bytes, `blosc-decode` has a real bug.
fn ruzstd_accepts(mut src: &[u8], expected: &[u8]) -> bool {
    let mut out = Vec::with_capacity(expected.len());
    let mut fd = ruzstd::decoding::FrameDecoder::new();
    while !src.is_empty() {
        if src.len() >= 8 {
            let magic = u32::from_le_bytes(src[..4].try_into().unwrap());
            if (0x184D_2A50..=0x184D_2A5F).contains(&magic) {
                let skip = u32::from_le_bytes(src[4..8].try_into().unwrap()) as usize;
                let Some(rest) = src.get(8..).and_then(|s| s.get(skip..)) else {
                    return false;
                };
                src = rest;
                continue;
            }
        }
        if fd.reset(&mut src).is_err() {
            return false;
        }
        if fd
            .decode_blocks(&mut src, ruzstd::decoding::BlockDecodingStrategy::All)
            .is_err()
        {
            return false;
        }
        if let Some(chunk) = fd.collect() {
            if out.len() + chunk.len() > expected.len() {
                return false;
            }
            out.extend_from_slice(&chunk);
        }
    }
    out == expected
}

fuzz_target!(|data: &[u8]| {
    let Ok(input) = FuzzInput::arbitrary(&mut Unstructured::new(data)) else {
        return;
    };
    let cap = (input.cap_raw as usize) % (MAX_CAP + 1);
    let wlog = 10 + (input.wlog_raw % 11) as u32;
    let max_window = 1usize << wlog;

    CTX.with(|cell| {
        let mut ctx = cell.borrow_mut();
        let mut src = Vec::new();
        for item in input.frames.iter().take(4) {
            match item {
                FrameItem::Skippable { magic_low, payload } => {
                    let magic = 0x184D_2A50u32 | u32::from(magic_low & 0x0F);
                    let len = payload.len().min(64);
                    src.extend_from_slice(&magic.to_le_bytes());
                    src.extend_from_slice(&(len as u32).to_le_bytes());
                    src.extend_from_slice(&payload[..len]);
                }
                FrameItem::Zstd(spec) => build_frame(spec, &mut src),
                FrameItem::RealCompressed {
                    level,
                    checksum,
                    content_size_flag,
                    target_block_size,
                    payload,
                    flip1,
                    flip2,
                    truncate_by,
                } => {
                    let raw = &payload[..payload.len().min(16384)];
                    let bound = unsafe { zstd_sys::ZSTD_compressBound(raw.len()) } + 256;
                    let mut z = vec![0u8; bound];
                    let lvl = 1 + (i32::from(*level) % 19);
                    let tbs = if (*target_block_size & 1) == 0 {
                        0
                    } else {
                        1340 + i32::from(*target_block_size % 4096)
                    };
                    let n = unsafe {
                        zstd_sys::ZSTD_CCtx_reset(
                            ctx.cctx,
                            zstd_sys::ZSTD_ResetDirective::ZSTD_reset_session_and_parameters,
                        );
                        zstd_sys::ZSTD_CCtx_setParameter(
                            ctx.cctx,
                            zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel,
                            lvl,
                        );
                        zstd_sys::ZSTD_CCtx_setParameter(
                            ctx.cctx,
                            zstd_sys::ZSTD_cParameter::ZSTD_c_checksumFlag,
                            i32::from(*checksum),
                        );
                        zstd_sys::ZSTD_CCtx_setParameter(
                            ctx.cctx,
                            zstd_sys::ZSTD_cParameter::ZSTD_c_contentSizeFlag,
                            i32::from(*content_size_flag),
                        );
                        if tbs > 0 {
                            zstd_sys::ZSTD_CCtx_setParameter(
                                ctx.cctx,
                                zstd_sys::ZSTD_cParameter::ZSTD_c_targetCBlockSize,
                                tbs,
                            );
                        }
                        zstd_sys::ZSTD_compress2(
                            ctx.cctx,
                            z.as_mut_ptr().cast::<c_void>(),
                            z.len(),
                            raw.as_ptr().cast::<c_void>(),
                            raw.len(),
                        )
                    };
                    if unsafe { zstd_sys::ZSTD_isError(n) } == 0 {
                        z.truncate(n);
                        for flip in [*flip1, *flip2].into_iter().flatten() {
                            if !z.is_empty() {
                                let idx = usize::from(flip.0) % z.len();
                                z[idx] ^= flip.1;
                            }
                        }
                        if *truncate_by > 0 && (*truncate_by & 7) == 0 {
                            let new_len = z.len().saturating_sub(usize::from(*truncate_by >> 3));
                            z.truncate(new_len);
                        }
                        src.extend_from_slice(&z);
                    }
                }
            }
        }

        if input.shrink_before {
            ctx.scratch.shrink_to(0);
        }
        let mut ours = vec![GUARD_BYTE; 2 * GUARD + cap];
        let mut theirs = vec![GUARD_BYTE; 2 * GUARD + cap];

        let got = if input.use_multi_frame {
            zstd::decompress_frames_into(
                &src,
                &mut ours[GUARD..GUARD + cap],
                max_window,
                &mut ctx.scratch,
            )
        } else {
            zstd::decompress_into(
                &src,
                &mut ours[GUARD..GUARD + cap],
                max_window,
                &mut ctx.scratch,
            )
        };
        let want = c_zstd_decompress(ctx.dctx, &src, &mut theirs[GUARD..GUARD + cap]);

        for (name, buf) in [("blosc-decode", &ours), ("libzstd", &theirs)] {
            assert!(
                buf[..GUARD].iter().all(|&b| b == GUARD_BYTE)
                    && buf[GUARD + cap..].iter().all(|&b| b == GUARD_BYTE),
                "{name} wrote outside destination bounds"
            );
        }

        match (got, want) {
            (Ok(n), Some(m)) => {
                assert_eq!(n, m, "decoded len mismatch vs libzstd");
                assert_eq!(
                    ours[GUARD..GUARD + n],
                    theirs[GUARD..GUARD + m],
                    "decoded bytes mismatch vs libzstd"
                );
            }
            (Err(_), None) => {}
            (Ok(n), None) => {
                panic!(
                    "multi={} max_window={max_window} cap={cap}: blosc-decode ACCEPTED ({n} B) structured frame that C libzstd REJECTS! src={src:?}",
                    input.use_multi_frame
                );
            }
            (Err(Error::WindowTooLarge), Some(_)) => {
                if !input.use_multi_frame {
                    let hdr = zstd::validate_frame_header(&src, usize::MAX).unwrap();
                    assert!(hdr.window_size() > max_window as u64);
                }
            }
            (Err(Error::UnsupportedDictionary), Some(_)) => {}
            (Err(Error::TrailingData | Error::SkippableFrame), Some(_))
                if !input.use_multi_frame => {}
            (Err(Error::Malformed), Some(0)) if !input.use_multi_frame && src.is_empty() => {}
            (Err(Error::Malformed), Some(m))
                if !ruzstd_accepts(&src, &theirs[GUARD..GUARD + m]) =>
            {
                // Confirmed malformed by independent RFC 8878 oracle (`ruzstd`): C libzstd's
                // fast-path accepted an invalid bitstream.
            }
            (Err(e), Some(m)) => {
                panic!(
                    "multi={} max_window={max_window} cap={cap}: blosc-decode REJECTED ({e:?}) structured frame that BOTH C libzstd and ruzstd decoded to {m} B! src={src:?}",
                    input.use_multi_frame
                );
            }
        }

        let Ctx {
            canary_zst,
            scratch,
            ..
        } = &mut *ctx;
        let mut canary_out = [0u8; 64];
        let cn = zstd::decompress_into(canary_zst, &mut canary_out, 1 << 20, scratch)
            .expect("ZstdScratch poisoned");
        assert_eq!(&canary_out[..cn], CANARY_RAW);
    });
});
