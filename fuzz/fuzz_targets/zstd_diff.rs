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

        if mode == 2 {
            ctx.scratch.shrink_to(0);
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
            (Err(e), Some(m)) => {
                panic!(
                    "mode={mode} wlog={wlog} cap={cap}: blosc-decode REJECTED ({e:?}) input that C libzstd decoded to {m} B! src_len={}",
                    src.len()
                );
            }
        }

        // Verify scratch was never poisoned by `src`.
        let Ctx {
            canary_zst,
            scratch,
            ..
        } = &mut *ctx;
        let mut canary_out = [0u8; 64];
        let cn = zstd::decompress_into(canary_zst, &mut canary_out, 1 << 20, scratch)
            .expect("ZstdScratch poisoned after fuzzed input");
        assert_eq!(&canary_out[..cn], CANARY_RAW, "canary output corrupted");
    });
});
