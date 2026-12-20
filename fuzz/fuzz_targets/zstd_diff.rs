//! `zstd_diff(dst_capacity, window_log, mode, src)`: differential fuzz target comparing
//! `blosc_decode::zstd::{decompress_into, decompress_frames_into}` against C `libzstd`
//! (`ZSTD_decompressDCtx` via `zstd-sys`).
//!
//! Invariants verified on every input:
//! * Zero panics, OOMs, or guard-byte corruption in `dst`.
//! * `ZstdScratch` is reused across calls and verified with a canary frame after every input
//!   so a malformed frame can never poison subsequent valid decodes.
//! * `decompress_frames_into` matches C `libzstd` on acceptance, length, and every decoded byte
//!   (modulo `Error::UnsupportedDictionary` when `Dictionary_ID != 0`, which `blosc-decode`
//!   explicitly rejects without a dictionary).
//! * `decompress_into` never accepts any input that C `libzstd` rejects, and on success always
//!   produces byte-identical output.
//! * `decompress_prefix_into` never writes outside `dst`. When `decompress_into` decodes `n`
//!   bytes, a prefix decode of `k` bytes returns `min(k, n)` bytes equal to the start of that
//!   output, and from a truncated input either does the same or fails with `Malformed`.
//! * When `decompress_frames_into` decodes `n` bytes, `decompress_frames_capped` returns them
//!   with a cap of `n` and fails with `OutputTooSmall` with a cap of `n - 1`.
#![no_main]

use std::cell::RefCell;
use std::ffi::c_void;

use arbitrary::{Arbitrary, Unstructured};
use blosc_decode::zstd::{self, Error, ZstdScratch};
use libfuzzer_sys::fuzz_target;

const GUARD: usize = 32;
const GUARD_BYTE: u8 = 0xA5;
const MAX_CAPACITY: u32 = 256 * 1024;
const PARAMS_LEN: usize = 6;

// Valid single-frame zstd payload ("blosc-decode-canary-0123456789") for scratch-poisoning checks.
const CANARY_RAW: &[u8] = b"blosc-decode-canary-0123456789";

#[derive(Arbitrary, Debug)]
struct Params {
    dst_capacity: u32,
    window_log_raw: u8,
    mode: u8,
}

struct Ctx {
    dctx: *mut zstd_sys::ZSTD_DCtx,
    scratch: ZstdScratch,
    canary_zst: Vec<u8>,
}

impl Drop for Ctx {
    fn drop(&mut self) {
        // SAFETY: `dctx` was created by `ZSTD_createDCtx` and is freed once here.
        unsafe {
            zstd_sys::ZSTD_freeDCtx(self.dctx);
        }
    }
}

thread_local! {
    static CTX: RefCell<Ctx> = RefCell::new({
        // SAFETY: `ZSTD_createDCtx` allocates a fresh decompression context.
        let dctx = unsafe { zstd_sys::ZSTD_createDCtx() };
        assert!(!dctx.is_null());
        let mut canary_zst = vec![0u8; 128];
        // SAFETY: compressing `CANARY_RAW` into a 128-byte buffer.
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
        Ctx {
            dctx,
            scratch: ZstdScratch::new(),
            canary_zst,
        }
    });
}

fn c_zstd_decompress(
    dctx: *mut zstd_sys::ZSTD_DCtx,
    src: &[u8],
    dst: &mut [u8],
    window_log: i32,
) -> Option<usize> {
    // SAFETY: `dctx` is valid; pointers and lengths match `src` and `dst`.
    unsafe {
        zstd_sys::ZSTD_DCtx_reset(
            dctx,
            zstd_sys::ZSTD_ResetDirective::ZSTD_reset_session_and_parameters,
        );
        let r = zstd_sys::ZSTD_DCtx_setParameter(
            dctx,
            zstd_sys::ZSTD_dParameter::ZSTD_d_windowLogMax,
            window_log,
        );
        if zstd_sys::ZSTD_isError(r) != 0 {
            return None;
        }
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
    let (head, src) = data.split_at(data.len().min(PARAMS_LEN));
    let Ok(params) = Params::arbitrary(&mut Unstructured::new(head)) else {
        return;
    };
    let cap = (params.dst_capacity % (MAX_CAPACITY + 1)) as usize;
    let wlog = 10 + (params.window_log_raw % 11) as i32; // 1 KiB .. 1 MiB
    let max_window = 1usize << (wlog as u32);
    let mode = params.mode % 3;

    CTX.with(|cell| {
        let mut ctx = cell.borrow_mut();
        let mut ours = vec![GUARD_BYTE; 2 * GUARD + cap];
        let mut theirs = vec![GUARD_BYTE; 2 * GUARD + cap];

        // Exercise `ZstdScratch::shrink_to` with both zero and fuzzed non-zero caps.
        if mode == 2 {
            let shrink_cap = if params.window_log_raw & 1 == 0 {
                0
            } else {
                (params.dst_capacity as usize) % 4096
            };
            ctx.scratch.shrink_to(shrink_cap);
        }

        // Exercise `zstd::validate_frame_header` and check consistency with `decompress_into`.
        let hdr_res = zstd::validate_frame_header(src, max_window);
        if let Ok(hdr) = &hdr_res {
            assert!(
                hdr.header_len() <= src.len(),
                "validate_frame_header returned header_len {} > src.len() {}",
                hdr.header_len(),
                src.len()
            );
            assert!(
                hdr.window_size() <= max_window as u64,
                "validate_frame_header returned window_size {} > max_window {}",
                hdr.window_size(),
                max_window
            );
        }

        let got = if mode == 0 {
            zstd::decompress_into(src, &mut ours[GUARD..GUARD + cap], max_window, &mut ctx.scratch)
        } else {
            zstd::decompress_frames_into(
                src,
                &mut ours[GUARD..GUARD + cap],
                max_window,
                &mut ctx.scratch,
            )
        };

        if mode == 0 {
            match (&hdr_res, &got) {
                (Err(e), Ok(n)) => {
                    panic!(
                        "validate_frame_header rejected ({e:?}) frame that decompress_into decoded ({n} B)"
                    );
                }
                (Ok(hdr), Ok(n)) => {
                    if let Some(cs) = hdr.content_size() {
                        assert_eq!(
                            *n as u64, cs,
                            "decompress_into len {n} differs from validate_frame_header().content_size() {cs}"
                        );
                    }
                }
                _ => {}
            }
        }
        let want = c_zstd_decompress(ctx.dctx, src, &mut theirs[GUARD..GUARD + cap], wlog);

        for (name, buf) in [("blosc-decode", &ours), ("libzstd", &theirs)] {
            assert!(
                buf[..GUARD].iter().all(|&b| b == GUARD_BYTE)
                    && buf[GUARD + cap..].iter().all(|&b| b == GUARD_BYTE),
                "{name} wrote outside destination bounds"
            );
        }

        match (got, want) {
            (Ok(n), Some(m)) => {
                assert_eq!(n, m, "mode={mode} wlog={wlog} cap={cap}: decoded len mismatch");
                assert_eq!(
                    ours[GUARD..GUARD + n],
                    theirs[GUARD..GUARD + m],
                    "mode={mode} wlog={wlog} cap={cap}: decoded bytes differ from libzstd"
                );
            }
            (Err(_), None) => {}
            (Ok(n), None) => {
                panic!(
                    "mode={mode} wlog={wlog} cap={cap}: blosc-decode ACCEPTED ({n} B) input that C libzstd REJECTS! src_len={}",
                    src.len()
                );
            }
            (Err(Error::WindowTooLarge), Some(_)) => {
                // Intentional: C `ZSTD_decompressDCtx` (1-shot) ignores `ZSTD_d_windowLogMax`,
                // whereas `blosc-decode` strictly enforces `max_window`. Verify the frame actually
                // declared a window > `max_window` (for single-frame mode 0).
                if mode == 0 {
                    let hdr = zstd::validate_frame_header(src, usize::MAX)
                        .expect("WindowTooLarge on frame whose header failed with usize::MAX");
                    assert!(
                        hdr.window_size() > max_window as u64,
                        "WindowTooLarge returned for window {} <= max_window {}",
                        hdr.window_size(),
                        max_window
                    );
                }
            }
            (Err(Error::UnsupportedDictionary), Some(_)) => {
                // Intentional: blosc-decode rejects frames with Dictionary_ID != 0.
            }
            (Err(Error::TrailingData | Error::SkippableFrame), Some(_)) if mode == 0 => {
                // Intentional: single-frame decompress_into rejects multi-frame / skippable.
            }
            (Err(Error::Malformed), Some(0)) if mode == 0 && src.is_empty() => {
                // Intentional: single-frame decompress_into requires a frame; empty input is
                // valid only for multi-frame decompress_frames_into.
            }
            (Err(Error::Malformed), Some(m))
                if !ruzstd_accepts(src, &theirs[GUARD..GUARD + m]) =>
            {
                // Confirmed malformed by independent RFC 8878 oracle (`ruzstd`): C libzstd's
                // fast-path accepted an invalid bitstream (e.g., unconsumed 4-stream Huffman
                // trailing bits or truncated FSE table).
            }
            (Err(e), Some(m)) => {
                panic!(
                    "mode={mode} wlog={wlog} cap={cap}: blosc-decode REJECTED ({e:?}) input that BOTH C libzstd and ruzstd decoded to {m} B! src_len={}",
                    src.len()
                );
            }
        }

        // Prefix decodes: `k` and the truncation are derived from otherwise unused bits.
        let k = (params.dst_capacity as usize / 7) % (cap + 2);
        let cut = src.len().saturating_sub(usize::from(params.mode >> 2));
        let mut prefix = vec![GUARD_BYTE; 2 * GUARD + k];
        for (src, whole) in [(src, true), (&src[..cut], cut == src.len())] {
            let res = zstd::decompress_prefix_into(
                src,
                &mut prefix[GUARD..GUARD + k],
                max_window,
                &mut ctx.scratch,
            );
            assert!(
                prefix[..GUARD].iter().all(|&b| b == GUARD_BYTE)
                    && prefix[GUARD + k..].iter().all(|&b| b == GUARD_BYTE),
                "decompress_prefix_into wrote outside destination bounds"
            );
            if let (0, Ok(n)) = (mode, got) {
                let want = k.min(n);
                match res {
                    Ok(m) => {
                        assert_eq!(m, want, "prefix k={k} cut={cut} of {n} B");
                        assert_eq!(
                            prefix[GUARD..GUARD + m],
                            ours[GUARD..GUARD + m],
                            "prefix k={k} cut={cut} bytes differ from decompress_into"
                        );
                    }
                    Err(e) => assert!(
                        !whole && e == Error::Malformed,
                        "prefix k={k} cut={cut} of {n} B failed: {e:?}"
                    ),
                }
            }
        }
        if let (1, Ok(n)) = (mode, got) {
            assert_eq!(
                zstd::decompress_frames_capped(src, n).as_deref(),
                Ok(&ours[GUARD..GUARD + n]),
                "decompress_frames_capped differs from decompress_frames_into"
            );
            if n > 0 {
                assert_eq!(
                    zstd::decompress_frames_capped(src, n - 1),
                    Err(Error::OutputTooSmall)
                );
            }
        }

        // Verify scratch was never poisoned by `src`, including after `shrink_to`.
        let Ctx {
            canary_zst,
            scratch,
            ..
        } = &mut *ctx;
        if params.window_log_raw & 2 != 0 {
            scratch.shrink_to((params.dst_capacity as usize) % 256);
        }
        let mut canary_out = [0u8; 64];
        let cn = zstd::decompress_into(canary_zst, &mut canary_out, 1 << 20, scratch)
            .expect("ZstdScratch poisoned after fuzzed input");
        assert_eq!(&canary_out[..cn], CANARY_RAW, "canary output corrupted");
    });
});
