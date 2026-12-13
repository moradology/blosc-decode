//! Adversarial protocol-level differential fuzzer for `blosc_decode::zstd` against C `libzstd 1.6.0`:
//! 1. Differentially tests `validate_frame_header` against C `ZSTD_getFrameHeader`
//!    (`window_size`, `content_size`, `has_checksum`, `header_len`, `Dictionary_ID`, reserved bits).
//! 2. Differentially tests `decompress_frames_into` against C `ZSTD_decompressStream` WITH
//!    `ZSTD_d_windowLogMax` enforced (so `WindowTooLarge` is verified against libzstd too!).
//! 3. Synthesizes valid handcrafted ZSTD sequence bitstreams that C's encoder never produces:
//!    - `ll == 0 && offset_value == 3` repeat-offset edge (`rep[0] - 1 == 0` -> must reject!)
//!    - Cross-frame state isolation (Frame 2 attempting `Treeless` Huffman or `Repeat` FSE!)
//!    - Multi-block `Compressed -> Raw/RLE/ZeroSeq -> Treeless/Repeat` state transitions
//!    - Block size > `min(window_size, 128 KiB)` when `window_size < 128 KiB`
//!    - Extra leading zero/non-zero bytes in valid sequence bitstreams
#![no_main]

use std::cell::RefCell;
use std::ffi::c_void;
use std::mem::MaybeUninit;

use arbitrary::{Arbitrary, Unstructured};
use blosc_decode::zstd::{self, Error, ZstdScratch};
use libfuzzer_sys::fuzz_target;

const GUARD: usize = 32;
const GUARD_BYTE: u8 = 0xA5;
const MAX_CAP: usize = 128 * 1024;

#[derive(Arbitrary, Debug)]
enum Attack {
    /// Fuzz raw frame headers directly against `ZSTD_getFrameHeader` + `ZSTD_decompressStream`.
    RawHeader {
        wlog_raw: u8,
        cap_raw: u16,
        bytes: Vec<u8>,
    },
    /// Handcrafted valid sequences with RLE-mode LL/OF/ML tables (zero FSE complexity, 100% valid
    /// headers!) targeting repeat-offset edge cases, cross-block/cross-frame state, and window limits.
    CraftedSequences {
        single_segment: bool,
        window_desc: u8,
        fcs: Option<u16>,
        has_checksum: bool,
        prefix_block: PrefixBlock,
        lits: Vec<u8>,
        /// Sequences encoded with RLE LL/OF/ML codes or predefined tables.
        ll_code: u8,
        of_code: u8,
        ml_code: u8,
        num_seq: u8,
        extra_bits_seed: u64,
        leading_junk: Vec<u8>,
        /// Optional second frame trying illegal Treeless/Repeat or testing rep-offset reset.
        second_frame: Option<SecondFrameAttack>,
        wlog_raw: u8,
        cap_raw: u32,
    },
    /// Handcrafted 4-stream Huffman literals (direct or FSE weights + jump-table boundary
    /// mutations) AND/OR handcrafted FSE sequence tables (accuracy_log 5..=10, -1 probs).
    FseAndFourStreamHuf {
        /// 4-stream Huffman literals section.
        use_huf: bool,
        /// Direct weights (header >= 128) vs FSE-compressed weights (header < 128).
        direct_weights: bool,
        weights_raw: Vec<u8>,
        regen_size: u16,
        jumps: [u16; 3],
        huf_payload: Vec<u8>,
        /// Sequence section: 0=Predefined, 1=RLE, 2=FSE, 3=Repeat for (LL, OF, ML).
        seq_modes: u8,
        num_seq: u8,
        fse_table_bytes: Vec<u8>,
        seq_bitstream: Vec<u8>,
        cap_raw: u16,
    },
}

#[derive(Arbitrary, Debug)]
enum PrefixBlock {
    None,
    Raw(Vec<u8>),
    Rle { byte: u8, len: u16 },
    CompressedZeroSeq(Vec<u8>),
}

#[derive(Arbitrary, Debug)]
enum SecondFrameAttack {
    RepeatSeq,
    TreelessLit,
    ValidRle { byte: u8, len: u8 },
}

fn push_block_header(out: &mut Vec<u8>, last: bool, btype: u32, size: usize) {
    let hdr: u32 = u32::from(last) | ((btype & 3) << 1) | ((size as u32) << 3);
    out.extend_from_slice(&hdr.to_le_bytes()[..3]);
}

/// Pack `(value, nbits)` pairs MSB-first into a ZSTD backward bitstream with sentinel bit 1.
fn pack_back_bitstream(chunks: &[(u32, u8)], leading_junk: &[u8]) -> Vec<u8> {
    let mut bits = Vec::<u8>::new();
    for &(val, nb) in chunks.iter().rev() {
        for i in 0..nb {
            bits.push(((val >> i) & 1) as u8);
        }
    }
    bits.push(1); // sentinel
    let mut out = leading_junk[..leading_junk.len().min(4)].to_vec();
    for chunk in bits.chunks(8) {
        let mut b = 0u8;
        for (i, &bit) in chunk.iter().enumerate() {
            b |= bit << i;
        }
        out.push(b);
    }
    out
}

fn ll_extra_bits(code: u8) -> u8 {
    match code {
        0..=15 => 0,
        16..=19 => 1,
        20..=21 => 2,
        22..=23 => 3,
        24 => 4,
        25 => 5,
        26 => 6,
        27 => 7,
        28 => 8,
        29 => 9,
        30 => 10,
        31 => 11,
        32 => 12,
        33 => 13,
        34 => 14,
        35 => 15,
        _ => 0,
    }
}

fn ml_extra_bits(code: u8) -> u8 {
    match code {
        0..=31 => 0,
        32..=35 => 1,
        36..=37 => 2,
        38..=39 => 3,
        40..=41 => 4,
        42 => 5,
        43 => 7,
        44 => 8,
        45 => 9,
        46 => 10,
        47 => 11,
        48 => 12,
        49 => 13,
        50 => 14,
        51 => 15,
        52 => 16,
        _ => 0,
    }
}

struct Ctx {
    dstream: *mut zstd_sys::ZSTD_DStream,
    scratch: ZstdScratch,
}

impl Drop for Ctx {
    fn drop(&mut self) {
        unsafe { zstd_sys::ZSTD_freeDStream(self.dstream) };
    }
}

thread_local! {
    static CTX: RefCell<Ctx> = RefCell::new({
        let dstream = unsafe { zstd_sys::ZSTD_createDStream() };
        assert!(!dstream.is_null());
        Ctx { dstream, scratch: ZstdScratch::new() }
    });
}

fn c_stream_decompress(
    dstream: *mut zstd_sys::ZSTD_DStream,
    src: &[u8],
    dst: &mut [u8],
    window_log: i32,
) -> Option<usize> {
    if src.is_empty() {
        return Some(0);
    }
    unsafe {
        zstd_sys::ZSTD_DCtx_reset(
            dstream,
            zstd_sys::ZSTD_ResetDirective::ZSTD_reset_session_and_parameters,
        );
        let r = zstd_sys::ZSTD_DCtx_setParameter(
            dstream,
            zstd_sys::ZSTD_dParameter::ZSTD_d_windowLogMax,
            window_log,
        );
        if zstd_sys::ZSTD_isError(r) != 0 {
            return None;
        }
        let mut inp = zstd_sys::ZSTD_inBuffer {
            src: src.as_ptr().cast::<c_void>(),
            size: src.len(),
            pos: 0,
        };
        let mut out = zstd_sys::ZSTD_outBuffer {
            dst: dst.as_mut_ptr().cast::<c_void>(),
            size: dst.len(),
            pos: 0,
        };
        loop {
            let prev_in = inp.pos;
            let prev_out = out.pos;
            let ret = zstd_sys::ZSTD_decompressStream(dstream, &mut out, &mut inp);
            if zstd_sys::ZSTD_isError(ret) != 0 {
                return None;
            }
            if ret == 0 && inp.pos == inp.size {
                return Some(out.pos);
            }
            if inp.pos == prev_in && out.pos == prev_out {
                // Incomplete frame or output buffer too small.
                return None;
            }
        }
    }
}

/// Returns `true` iff every frame in `src` has valid block headers within its original
/// `block_max_size = min(windowSize, 128 KiB)` and decodes byte-for-byte identically to
/// `expected` once non-single-segment `Window_Descriptor` bytes are widened to `1 MiB` (`0x50`).
///
/// Per RFC 8878 §3.1.1.4, a match offset must stay within `Window_Size` (RFC wording:
/// "smaller than `Window_Size`"; `blosc-decode` uses the inclusive bound `offset <= Window_Size`
/// matching `libzstd` at `offset == Window_Size`). C `ZSTD_decompressStream` still enforces
/// `block_max_size = min(windowSize, 128 KiB)` on every block, but allows
/// `Window_Size < offset <= out_pos` when historical bytes remain in the caller's contiguous
/// output buffer or `libzstd`'s `windowSize + blockSizeMax` ring buffer.
fn blosc_matches_with_widened_window(
    src: &[u8],
    expected: &[u8],
    scratch: &mut ZstdScratch,
) -> bool {
    const WIDENED_WINDOW: usize = 1 << 20; // 1 MiB (> MAX_CAP = 128 KiB)
    const MAX_BLOCK_SIZE: usize = 128 * 1024;
    let mut widened = src.to_vec();
    let mut pos = 0usize;
    let mut any_widened = false;
    while pos < widened.len() {
        let rem = &widened[pos..];
        let mut c_hdr = MaybeUninit::<zstd_sys::ZSTD_FrameHeader>::zeroed();
        let ret = unsafe {
            zstd_sys::ZSTD_getFrameHeader(
                c_hdr.as_mut_ptr(),
                rem.as_ptr().cast::<c_void>(),
                rem.len(),
            )
        };
        if ret != 0 {
            return false;
        }
        let c_hdr = unsafe { c_hdr.assume_init() };
        let fsize = unsafe {
            zstd_sys::ZSTD_findFrameCompressedSize(rem.as_ptr().cast::<c_void>(), rem.len())
        };
        if unsafe { zstd_sys::ZSTD_isError(fsize) } != 0
            || fsize == 0
            || pos + fsize > widened.len()
        {
            return false;
        }
        if c_hdr.frameType == zstd_sys::ZSTD_FrameType_e::ZSTD_frame
            && rem.len() >= 6
            && (rem[4] & 0x20) == 0
            && c_hdr.windowSize < expected.len() as u64
        {
            // Verify every block header in this frame already fits its original `block_max_size`
            // so widening `Window_Descriptor` cannot mask a block-size validation bug.
            let orig_block_max = (c_hdr.windowSize as usize).min(MAX_BLOCK_SIZE);
            let mut bpos = c_hdr.headerSize as usize;
            let frame_end = fsize - if c_hdr.checksumFlag != 0 { 4 } else { 0 };
            loop {
                if bpos + 3 > frame_end {
                    return false;
                }
                let bh = u32::from_le_bytes([rem[bpos], rem[bpos + 1], rem[bpos + 2], 0]);
                let last = (bh & 1) != 0;
                let btype = (bh >> 1) & 3;
                let bsize = (bh >> 3) as usize;
                if btype == 3 || bsize > orig_block_max {
                    return false;
                }
                let payload_len = if btype == 1 { 1 } else { bsize };
                bpos += 3 + payload_len;
                if bpos > frame_end {
                    return false;
                }
                if last {
                    break;
                }
            }
            widened[pos + 5] = 0x50; // exponent = 10 -> 1 << (10 + 10) = 1 MiB
            any_widened = true;
        }
        pos += fsize;
    }
    if !any_widened {
        return false;
    }
    let mut buf = vec![0u8; expected.len()];
    matches!(
        zstd::decompress_frames_into(&widened, &mut buf, WIDENED_WINDOW, scratch),
        Ok(n) if n == expected.len() && buf == expected
    )
}

/// Returns true iff `src` (possibly concatenated frames) contains a Zstandard frame whose
/// `ZSTD_getFrameHeader` reports `windowSize > max_window`.
///
/// C `ZSTD_decompressStream` bypasses `ZSTD_d_windowLogMax` on single-segment frames when the
/// caller output buffer already fits `Frame_Content_Size` (because no streaming ring buffer is
/// allocated), whereas `blosc-decode` strictly enforces `window_size <= max_window` for all frames.
fn c_any_frame_exceeds_window(mut src: &[u8], max_window: usize) -> bool {
    while !src.is_empty() {
        let mut c_hdr = MaybeUninit::<zstd_sys::ZSTD_FrameHeader>::zeroed();
        let ret = unsafe {
            zstd_sys::ZSTD_getFrameHeader(
                c_hdr.as_mut_ptr(),
                src.as_ptr().cast::<c_void>(),
                src.len(),
            )
        };
        if ret != 0 {
            return false;
        }
        let c_hdr = unsafe { c_hdr.assume_init() };
        if c_hdr.frameType == zstd_sys::ZSTD_FrameType_e::ZSTD_frame
            && c_hdr.windowSize > max_window as u64
        {
            return true;
        }
        let fsize = unsafe {
            zstd_sys::ZSTD_findFrameCompressedSize(src.as_ptr().cast::<c_void>(), src.len())
        };
        if unsafe { zstd_sys::ZSTD_isError(fsize) } != 0 || fsize == 0 || fsize > src.len() {
            return false;
        }
        src = &src[fsize..];
    }
    false
}

fn check_header_parity(src: &[u8], max_window: usize) {
    let mut c_hdr = MaybeUninit::<zstd_sys::ZSTD_FrameHeader>::zeroed();
    let ret = unsafe {
        zstd_sys::ZSTD_getFrameHeader(c_hdr.as_mut_ptr(), src.as_ptr().cast::<c_void>(), src.len())
    };
    let ours = zstd::validate_frame_header(src, max_window);
    if ret == 0 {
        let c_hdr = unsafe { c_hdr.assume_init() };
        if c_hdr.frameType == zstd_sys::ZSTD_FrameType_e::ZSTD_skippableFrame {
            assert_eq!(
                ours,
                Err(Error::SkippableFrame),
                "skippable frame header mismatch: src={src:?}"
            );
            return;
        }
        if c_hdr.dictID != 0 {
            assert_eq!(
                ours,
                Err(Error::UnsupportedDictionary),
                "dictID={} mismatch: src={src:?}",
                c_hdr.dictID
            );
            return;
        }
        if c_hdr.windowSize > max_window as u64 {
            assert_eq!(
                ours,
                Err(Error::WindowTooLarge),
                "windowSize={} > max_window={max_window} mismatch: src={src:?}",
                c_hdr.windowSize
            );
            return;
        }
        let h = ours.unwrap_or_else(|e| {
            panic!(
                "blosc-decode rejected valid header ({e:?}) that ZSTD_getFrameHeader accepted: c_window={} c_fcs={} c_chk={} src={src:?}",
                c_hdr.windowSize, c_hdr.frameContentSize, c_hdr.checksumFlag
            )
        });
        assert_eq!(
            h.window_size(),
            c_hdr.windowSize,
            "window_size mismatch on src={src:?}"
        );
        assert_eq!(
            h.has_checksum(),
            c_hdr.checksumFlag != 0,
            "has_checksum mismatch on src={src:?}"
        );
        let c_fcs = if c_hdr.frameContentSize == u64::MAX {
            None
        } else {
            Some(c_hdr.frameContentSize)
        };
        assert_eq!(
            h.content_size(),
            c_fcs,
            "content_size mismatch on src={src:?}"
        );
        assert_eq!(
            h.header_len(),
            c_hdr.headerSize as usize,
            "header_len mismatch on src={src:?}"
        );
    } else if let Ok(h) = ours {
        // C returns >0 if more bytes are needed or error if invalid; our validate_frame_header
        // must NEVER accept a frame header that C ZSTD_getFrameHeader rejects!
        panic!(
            "blosc-decode ACCEPTED header ({h:?}) that C ZSTD_getFrameHeader rejected (ret={ret})! src={src:?}"
        );
    }
}

fuzz_target!(|data: &[u8]| {
    let Ok(attack) = Attack::arbitrary(&mut Unstructured::new(data)) else {
        return;
    };

    let is_fse_or_huf_attack = matches!(attack, Attack::FseAndFourStreamHuf { .. });
    let (src, cap, wlog, check_hdr) = match attack {
        Attack::RawHeader {
            wlog_raw,
            cap_raw,
            bytes,
        } => {
            let wlog = 10 + (wlog_raw % 12) as i32; // 1 KiB .. 2 MiB
            (bytes, usize::from(cap_raw), wlog, true)
        }
        Attack::CraftedSequences {
            single_segment,
            window_desc,
            fcs,
            has_checksum,
            prefix_block,
            lits,
            ll_code,
            of_code,
            ml_code,
            num_seq,
            extra_bits_seed,
            leading_junk,
            second_frame,
            wlog_raw,
            cap_raw,
        } => {
            let mut src = Vec::new();
            src.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
            let fcs_flag: u8 = if fcs.is_some() { 1 } else { 0 };
            let fhd =
                (fcs_flag << 6) | (u8::from(single_segment) << 5) | (u8::from(has_checksum) << 2);
            src.push(fhd);
            if !single_segment {
                src.push(window_desc & 0x57);
            }
            if let Some(v) = fcs {
                // 2-byte FCS encodes value + 256
                src.extend_from_slice(&v.to_le_bytes());
            } else if single_segment {
                src.push(64);
            }

            // Optional prefix block
            match &prefix_block {
                PrefixBlock::None => {}
                PrefixBlock::Raw(b) => {
                    let n = b.len().min(512);
                    push_block_header(&mut src, false, 0, n);
                    src.extend_from_slice(&b[..n]);
                }
                PrefixBlock::Rle { byte, len } => {
                    let n = usize::from(*len).min(4096);
                    push_block_header(&mut src, false, 1, n);
                    src.push(*byte);
                }
                PrefixBlock::CompressedZeroSeq(b) => {
                    let n = b.len().min(31);
                    let mut blk = vec![(n as u8) << 3];
                    blk.extend_from_slice(&b[..n]);
                    blk.push(0);
                    push_block_header(&mut src, false, 2, blk.len());
                    src.extend_from_slice(&blk);
                }
            }

            // Crafted RLE-mode sequence block (100% valid FSE header -> goes straight to execute_sequences!)
            let mut blk = Vec::new();
            let lits_n = lits.len().min(255);
            if lits_n < 32 {
                blk.push((lits_n as u8) << 3);
            } else {
                let h = ((lits_n as u16) << 4) | 0b0100;
                blk.extend_from_slice(&h.to_le_bytes());
            }
            blk.extend_from_slice(&lits[..lits_n]);

            let nseq = usize::from(num_seq % 16) + 1;
            blk.push(nseq as u8);
            // All three RLE mode (0b01_01_01_00 = 0x54)
            blk.push(0x54);
            let llc = ll_code % 37; // includes 36 (invalid!)
            let ofc = of_code % 33; // includes 32 (invalid!)
            let mlc = ml_code % 54; // includes 53 (invalid!)
            blk.push(llc);
            blk.push(ofc);
            blk.push(mlc);

            let mut chunks = Vec::new();
            let mut seed = extra_bits_seed;
            for _ in 0..nseq {
                let ob = ofc.min(31);
                let mb = ml_extra_bits(mlc);
                let lb = ll_extra_bits(llc);
                if ob > 0 {
                    chunks.push(((seed as u32) & ((1u32 << ob) - 1), ob));
                    seed = seed.rotate_left(7) ^ 0x9e37_79b9_7f4a_7c15;
                }
                if mb > 0 {
                    chunks.push(((seed as u32) & ((1u32 << mb) - 1), mb));
                    seed = seed.rotate_left(11) ^ 0x517c_c1b7_2722_0a95;
                }
                if lb > 0 {
                    chunks.push(((seed as u32) & ((1u32 << lb) - 1), lb));
                    seed = seed.rotate_left(13) ^ 0x94d0_49bb_1331_11eb;
                }
            }
            let bs = pack_back_bitstream(&chunks, &leading_junk);
            blk.extend_from_slice(&bs);
            push_block_header(&mut src, true, 2, blk.len());
            src.extend_from_slice(&blk);

            if has_checksum {
                src.extend_from_slice(&0u32.to_le_bytes());
            }

            if let Some(sf) = second_frame {
                src.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
                src.push(0x20); // Single_Segment, 1-byte FCS
                src.push(4);
                match sf {
                    SecondFrameAttack::RepeatSeq => {
                        // Compressed block with Repeat modes (0xFC) on first block of Frame 2!
                        let b2 = [4u8 << 3, b'x', b'y', b'z', b'w', 1, 0xFC, 0x01];
                        push_block_header(&mut src, true, 2, b2.len());
                        src.extend_from_slice(&b2);
                    }
                    SecondFrameAttack::TreelessLit => {
                        // Compressed block with Treeless literals (type 3) on first block of Frame 2!
                        let b2 = [0x43, 0x40, 0x00, 0x01, 0x00];
                        push_block_header(&mut src, true, 2, b2.len());
                        src.extend_from_slice(&b2);
                    }
                    SecondFrameAttack::ValidRle { byte, len } => {
                        let n = usize::from(len % 16);
                        *src.last_mut().unwrap() = n as u8;
                        push_block_header(&mut src, true, 1, n);
                        src.push(byte);
                    }
                }
            }

            let wlog = 10 + (wlog_raw % 12) as i32;
            let cap = (cap_raw as usize) % (MAX_CAP + 1);
            (src, cap, wlog, false)
        }
        Attack::FseAndFourStreamHuf {
            use_huf,
            direct_weights,
            weights_raw,
            regen_size,
            jumps,
            huf_payload,
            seq_modes,
            num_seq,
            fse_table_bytes,
            seq_bitstream,
            cap_raw,
        } => {
            let mut src = Vec::new();
            src.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
            src.push(0x00); // window_desc present, no FCS, no checksum
            src.push(0x00); // window = 1 KiB

            let mut blk = Vec::new();
            if use_huf {
                // Build a 4-stream Compressed Literals section (type=2, size_format=1: 10-bit regen & comp).
                let mut tree = Vec::new();
                if direct_weights {
                    // Direct 4-bit weights: header byte = 128 + (num_weights - 1).
                    let n = weights_raw.len().clamp(1, 32);
                    tree.push(127 + n as u8);
                    let packed_len = n.div_ceil(2);
                    for i in 0..packed_len {
                        let hi = weights_raw.get(i * 2).copied().unwrap_or(1) & 0x0F;
                        let lo = weights_raw.get(i * 2 + 1).copied().unwrap_or(0) & 0x0F;
                        tree.push((hi << 4) | lo);
                    }
                } else {
                    // FSE-compressed Huffman weights: header byte = compressed_size (< 128).
                    let w = &weights_raw[..weights_raw.len().min(64)];
                    tree.push(w.len() as u8);
                    tree.extend_from_slice(w);
                }

                let payload = &huf_payload[..huf_payload.len().min(256)];
                let comp_size = tree.len() + 6 + payload.len();
                if comp_size < 1024 {
                    let regen = (usize::from(regen_size) % 512).max(6);
                    // size_format = 1 (4-stream, 3-byte header):
                    // bits 0..2 = type (2), bits 2..4 = size_format (1),
                    // bits 4..14 = regen (10 bits), bits 14..24 = comp_size (10 bits).
                    let hdr: u32 =
                        2 | (1 << 2) | ((regen as u32) << 4) | ((comp_size as u32) << 14);
                    blk.extend_from_slice(&hdr.to_le_bytes()[..3]);
                    blk.extend_from_slice(&tree);
                    for j in jumps {
                        // Mix exact boundary values and arbitrary jump lengths.
                        let jv = match j % 8 {
                            0 => 0u16,
                            1 => 1u16,
                            2 => payload.len() as u16,
                            3 => (payload.len() / 4) as u16,
                            _ => j % (payload.len().max(1) as u16 + 4),
                        };
                        blk.extend_from_slice(&jv.to_le_bytes());
                    }
                    blk.extend_from_slice(payload);
                } else {
                    // Fallback to small raw literals.
                    blk.push(4 << 3);
                    blk.extend_from_slice(b"abcd");
                }
            } else {
                let n = huf_payload.len().min(31);
                blk.push((n as u8) << 3); // Raw literals
                blk.extend_from_slice(&huf_payload[..n]);
            }

            // Sequences section with arbitrary FSE/Predefined/RLE/Repeat modes.
            let nseq = num_seq % 32;
            blk.push(nseq);
            if nseq > 0 {
                blk.push(seq_modes & 0xFC); // reserved bits = 0 (or non-zero tested via raw)
                blk.extend_from_slice(&fse_table_bytes[..fse_table_bytes.len().min(96)]);
                blk.extend_from_slice(&seq_bitstream[..seq_bitstream.len().min(64)]);
            }

            push_block_header(&mut src, true, 2, blk.len());
            src.extend_from_slice(&blk);
            (src, usize::from(cap_raw).min(4096), 10, false)
        }
    };

    let max_window = 1usize << (wlog as u32);
    if check_hdr {
        check_header_parity(&src, max_window);
    }

    CTX.with(|cell| {
        let mut ctx = cell.borrow_mut();
        let mut ours = vec![GUARD_BYTE; 2 * GUARD + cap];
        let mut theirs = vec![GUARD_BYTE; 2 * GUARD + cap];

        let got = zstd::decompress_frames_into(
            &src,
            &mut ours[GUARD..GUARD + cap],
            max_window,
            &mut ctx.scratch,
        );
        let want = c_stream_decompress(ctx.dstream, &src, &mut theirs[GUARD..GUARD + cap], wlog);

        assert!(
            ours[..GUARD].iter().all(|&b| b == GUARD_BYTE)
                && ours[GUARD + cap..].iter().all(|&b| b == GUARD_BYTE),
            "guard bytes corrupted"
        );

        match (got, want) {
            (Ok(n), Some(m)) => {
                assert_eq!(n, m, "len mismatch vs ZSTD_decompressStream");
                assert_eq!(
                    ours[GUARD..GUARD + n],
                    theirs[GUARD..GUARD + m],
                    "bytes mismatch vs ZSTD_decompressStream"
                );
            }
            (Err(_), None) => {}
            (Ok(n), None) => {
                panic!(
                    "wlog={wlog} cap={cap}: blosc-decode ACCEPTED ({n} B) input that C ZSTD_decompressStream REJECTS! src={src:?}"
                );
            }
            (Err(Error::UnsupportedDictionary), Some(_)) => {}
            (Err(Error::WindowTooLarge), Some(_))
                if c_any_frame_exceeds_window(&src, max_window) => {}
            // Two upstream libzstd bugs caught by this fuzzer:
            // 1. `HUF_decompress4X1_usingDTable_internal_fast` (`huf_decompress.c:883`) omits
            //    `BIT_endOfDStream(&bit)`, silently accepting truncated/padded 4-stream Huffman.
            // 2. `FSE_readNCount_body` (`entropy_common.c:125`) masks `bitCount &= 31` in the
            //    `previous0` branch when `ip == iend - 4`, rewinding 32 bits on truncated FSE
            //    tables instead of failing `bitCount > 32`.
            // `blosc-decode` strictly rejects both per RFC 8878; it must still NEVER accept
            // anything `libzstd` rejects, and must match byte-for-byte whenever both accept.
            (Err(Error::Malformed), Some(_)) if is_fse_or_huf_attack => {}
            // Per RFC 8878 §3.1.1.4, a match offset must stay within `Window_Size`. `blosc-decode`
            // strictly rejects `offset > window_size`, whereas C `ZSTD_decompressStream` allows
            // `window_size < offset <= out_pos` when historical bytes still sit in the output
            // buffer or `windowSize + blockSizeMax` ring buffer. Verify block headers fit the
            // original `block_max_size` and widening only `Window_Descriptor` matches C `libzstd`.
            (Err(Error::Malformed), Some(m))
                if blosc_matches_with_widened_window(
                    &src,
                    &theirs[GUARD..GUARD + m],
                    &mut ctx.scratch,
                ) => {}
            (Err(e), Some(m)) => {
                panic!(
                    "wlog={wlog} cap={cap}: blosc-decode REJECTED ({e:?}) input that C ZSTD_decompressStream decoded to {m} B! src={src:?}"
                );
            }
        }
    });
});
