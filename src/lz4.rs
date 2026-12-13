//! Pure safe-Rust (`#![forbid(unsafe_code)]`, `core`-only) raw LZ4 block decoder
//! matching `lz4` 1.10.0 `LZ4_decompress_safe` acceptance rules, with one deliberate exception:
//! a match with offset 0 is rejected (the LZ4 block format declares it invalid), whereas
//! `LZ4_decompress_safe` accepts it and reads from the unwritten destination position.
//!
//! # Format & Usage Notes
//!
//! - Decodes **raw LZ4 blocks** (not the framed `.lz4` stream container format). Callers pass the
//!   compressed block slice `src` and a pre-sized output buffer `dst` large enough to hold the
//!   expected uncompressed payload.
//! - Zero dependencies, zero heap allocations, and no `unsafe` code.
//! - Main public items: [`decompress_into`] and [`Error`].
//!
//! # Example
//!
//! Decode a literal-only block, a back-reference match block, and verify invalid input returns
//! an [`Error`]:
//!
//! ```
//! use blosc_decode::lz4::{Error, decompress_into};
//!
//! // Literal-only LZ4 block encoding b"hello" (token 0x50 = 5 literals, 0 match).
//! let literal_block = [0x50, b'h', b'e', b'l', b'l', b'o'];
//! let mut out = [0u8; 5];
//! let n = decompress_into(&literal_block, &mut out)?;
//! assert_eq!(&out[..n], b"hello");
//!
//! // Back-reference block: 4 literals ("abcd"), overlapping 8-byte match at offset 4,
//! // followed by 5 trailing literals ("!done") -> 17 bytes from 13 compressed bytes.
//! let match_block = [
//!     0x44, b'a', b'b', b'c', b'd', 4, 0, // 4 literals + 8-byte match at offset 4
//!     0x50, b'!', b'd', b'o', b'n', b'e', // final 5 literals
//! ];
//! let mut decoded = [0u8; 17];
//! let n = decompress_into(&match_block, &mut decoded)?;
//! assert_eq!(&decoded[..n], b"abcdabcdabcd!done");
//!
//! // A truncated block is malformed; a valid block that does not fit is reported separately.
//! assert_eq!(decompress_into(&[0x50, b'h'], &mut out), Err(Error::Malformed));
//! assert_eq!(decompress_into(&match_block, &mut out), Err(Error::OutputTooSmall));
//! # Ok::<(), Error>(())
//! ```

/// Why [`decompress_into`] rejected a block.
///
/// Errors are reported at the first point where decoding cannot continue, so a block that is
/// both malformed further on *and* too large for `dst` may report either variant.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Error {
    /// The block (as far as it was read) is well-formed but needs more output space than
    /// `dst` provides: a literal run or match would end past `dst`, or past the point where
    /// the LZ4 end-of-block rules (`MFLIMIT`, `LASTLITERALS`) require it to stop.
    OutputTooSmall,
    /// The block is not valid LZ4: empty or truncated input, a match offset of zero or before
    /// the start of the output, a length overflow, or trailing bytes after the final literals.
    Malformed,
}

impl core::error::Error for Error {}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::OutputTooSmall => "LZ4 block does not fit in the output buffer",
            Self::Malformed => "malformed LZ4 block",
        })
    }
}

const MINMATCH: usize = 4;
const LASTLITERALS: usize = 5;
const MFLIMIT: usize = 12;
const FASTLOOP_SAFE_DISTANCE: usize = 64;
const ML_BITS: u32 = 4;
const ML_MASK: usize = (1 << ML_BITS) - 1;
const RUN_MASK: usize = (1 << (8 - ML_BITS)) - 1;

/// Read a variable-length extension starting at `src[*ip..]`.
#[inline(always)]
fn read_var_len(src: &[u8], ip: &mut usize, ilimit: usize) -> Result<usize, Error> {
    let mut pos = *ip;
    if pos >= ilimit {
        return Err(Error::Malformed);
    }
    let Some(&first) = src.get(pos) else {
        return Err(Error::Malformed);
    };
    pos += 1;
    let mut length = first as usize;
    if first != 255 {
        *ip = pos;
        return Ok(length);
    }

    while pos + 8 <= ilimit {
        if let Some(chunk) = src.get(pos..pos + 8) {
            let word = u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            if word == u64::MAX {
                pos += 8;
                length = length.wrapping_add(8 * 255);
                if core::mem::size_of::<usize>() < 8 && length > usize::MAX / 2 {
                    return Err(Error::Malformed);
                }
                continue;
            }
        }
        break;
    }

    loop {
        let Some(&s) = src.get(pos) else {
            return Err(Error::Malformed);
        };
        pos += 1;
        length = length.wrapping_add(s as usize);
        if pos > ilimit {
            return Err(Error::Malformed);
        }
        if core::mem::size_of::<usize>() < 8 && length > usize::MAX / 2 {
            return Err(Error::Malformed);
        }
        if s != 255 {
            break;
        }
    }
    *ip = pos;
    Ok(length)
}

/// Write a repeating 8-byte pattern into `dst[op..op + padded_len]` in 32-byte steps
/// using pure register-word `u64` stores (zero `[u8; 32]` shadow-stack spill in WASM,
/// auto-vectorizes to `v128.store` / `movdqu` / `vmovdqu`).
/// Caller guarantees `op + length <= dst.len() - 32`.
#[inline(always)]
fn wild_fill_pat8_32(dst: &mut [u8], op: usize, length: usize, pat8: u64) {
    let p = pat8.to_ne_bytes();
    let padded = (length + 31) & !31;
    if let Some(out) = dst.get_mut(op..op + padded) {
        let (chunks, _) = out.as_chunks_mut::<32>();
        for c in chunks {
            c[0..8].copy_from_slice(&p);
            c[8..16].copy_from_slice(&p);
            c[16..24].copy_from_slice(&p);
            c[24..32].copy_from_slice(&p);
        }
    }
}

/// Write a repeating 8-byte pattern into `dst[op..op + 16]` using two register-word stores.
#[inline(always)]
fn wild_fill_pat8_16(dst: &mut [u8], op: usize, pat8: u64) {
    let p = pat8.to_ne_bytes();
    if let Some(d16) = dst.get_mut(op..op + 16) {
        d16[0..8].copy_from_slice(&p);
        d16[8..16].copy_from_slice(&p);
    }
}

/// Exact-length repeating 8-byte pattern fill (for tail path without slack).
#[inline(always)]
fn exact_fill_pat8(out: &mut [u8], pat8: u64) {
    let p = pat8.to_ne_bytes();
    let (chunks, rem) = out.as_chunks_mut::<32>();
    for c in chunks {
        c[0..8].copy_from_slice(&p);
        c[8..16].copy_from_slice(&p);
        c[16..24].copy_from_slice(&p);
        c[24..32].copy_from_slice(&p);
    }
    let (chunks8, rem8) = rem.as_chunks_mut::<8>();
    for c in chunks8 {
        *c = p;
    }
    for (d, &s) in rem8.iter_mut().zip(p.iter()) {
        *d = s;
    }
}

/// Copy an overlapping match via doubling copies from `op - offset`.
#[inline(always)]
fn copy_overlap_doubling(dst: &mut [u8], op: usize, offset: usize, length: usize) {
    let mut copied = offset.min(length);
    {
        let (left, right) = dst.split_at_mut(op);
        let src_start = op - offset;
        right[..copied].copy_from_slice(&left[src_start..src_start + copied]);
    }
    while copied < length {
        let step = copied.min(length - copied);
        let (left, right) = dst.split_at_mut(op + copied);
        right[..step].copy_from_slice(&left[op..op + step]);
        copied += step;
    }
}

/// Fill `dst[op..]` with repeated 8-byte pattern `p8` using either padded wild writes
/// (`WILD = true`, >= 64 bytes slack) or exact length (`WILD = false`).
#[inline(always)]
fn fill_pat8<const WILD: bool>(dst: &mut [u8], op: usize, length: usize, p8: u64) {
    if WILD {
        if length <= 16 {
            wild_fill_pat8_16(dst, op, p8);
        } else {
            wild_fill_pat8_32(dst, op, length, p8);
        }
    } else {
        exact_fill_pat8(&mut dst[op..op + length], p8);
    }
}

/// Small-offset match copier (`1 <= offset < 16`).
/// When `WILD = true`, assumes >= 64 bytes slack after `op + length` for padded/wild writes.
#[inline(always)]
pub(crate) fn copy_small_offset<const WILD: bool>(
    dst: &mut [u8],
    op: usize,
    offset: usize,
    length: usize,
) {
    match offset {
        2 => {
            let Some(p) = dst.get(op - 2..op) else { return };
            let p2 = u16::from_ne_bytes([p[0], p[1]]) as u64;
            let p8 = p2.wrapping_mul(0x0001_0001_0001_0001u64);
            fill_pat8::<WILD>(dst, op, length, p8);
        }
        1 => {
            let b = dst[op - 1];
            if length < 1024 {
                let p8 = (b as u64).wrapping_mul(0x0101_0101_0101_0101u64);
                fill_pat8::<WILD>(dst, op, length, p8);
            } else {
                dst[op..op + length].fill(b);
            }
        }
        4 => {
            let Some(p) = dst.get(op - 4..op) else { return };
            let p4 = u32::from_ne_bytes([p[0], p[1], p[2], p[3]]) as u64;
            fill_pat8::<WILD>(dst, op, length, p4 | (p4 << 32));
        }
        8 => {
            let Some(p) = dst.get(op - 8..op) else { return };
            let p8 = u64::from_ne_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]]);
            fill_pat8::<WILD>(dst, op, length, p8);
        }
        3 => {
            // 3 register words = 24 bytes (8 copies of the 3-byte period), ZERO stack array!
            let Some(p) = dst.get(op - 3..op) else { return };
            let (b0, b1, b2) = (p[0], p[1], p[2]);
            let w0 = [b0, b1, b2, b0, b1, b2, b0, b1];
            let w1 = [b2, b0, b1, b2, b0, b1, b2, b0];
            let w2 = [b1, b2, b0, b1, b2, b0, b1, b2];
            if WILD {
                let padded = length.div_ceil(24) * 24;
                if let Some(out) = dst.get_mut(op..op + padded) {
                    let (chunks, _) = out.as_chunks_mut::<24>();
                    for c in chunks {
                        c[0..8].copy_from_slice(&w0);
                        c[8..16].copy_from_slice(&w1);
                        c[16..24].copy_from_slice(&w2);
                    }
                }
            } else {
                let (chunks, rem) = dst[op..op + length].as_chunks_mut::<24>();
                for c in chunks {
                    c[0..8].copy_from_slice(&w0);
                    c[8..16].copy_from_slice(&w1);
                    c[16..24].copy_from_slice(&w2);
                }
                let pat = [b0, b1, b2];
                for (i, d) in rem.iter_mut().enumerate() {
                    *d = pat[i % 3];
                }
            }
        }
        _ => copy_overlap_doubling(dst, op, offset, length),
    }
}

/// Fast inline 18-byte speculative match copy for `offset >= 8`.
#[inline(always)]
fn copy_short_match_18(dst: &mut [u8], op: usize, offset: usize) {
    let match_pos = op - offset;
    if offset >= 18 {
        let (left, right) = dst.split_at_mut(op);
        if let (Some(src18), Some(dst18)) =
            (left.get(match_pos..match_pos + 18), right.get_mut(..18))
        {
            dst18[0..16].copy_from_slice(&src18[0..16]);
            dst18[16..18].copy_from_slice(&src18[16..18]);
        }
        return;
    }
    {
        let (left, right) = dst.split_at_mut(op);
        if let (Some(s8), Some(d8)) = (left.get(match_pos..match_pos + 8), right.get_mut(..8)) {
            d8.copy_from_slice(s8);
        }
    }
    {
        let (left, right) = dst.split_at_mut(op + 8);
        if let (Some(s8), Some(d8)) = (left.get(match_pos + 8..match_pos + 16), right.get_mut(..8))
        {
            d8.copy_from_slice(s8);
        }
    }
    {
        let (left, right) = dst.split_at_mut(op + 16);
        if let (Some(s2), Some(d2)) = (left.get(match_pos + 16..match_pos + 18), right.get_mut(..2))
        {
            d2.copy_from_slice(s2);
        }
    }
}

/// Fast-loop match copier (`op + length < dst.len() - FASTLOOP_SAFE_DISTANCE`).
#[inline(always)]
pub(crate) fn copy_match_fastloop(dst: &mut [u8], op: usize, offset: usize, length: usize) {
    if offset < 16 {
        copy_small_offset::<true>(dst, op, offset, length);
        return;
    }
    let match_pos = op - offset;
    if length <= 32 {
        if offset >= 32 {
            let (left, right) = dst.split_at_mut(op);
            if let (Some(s32), Some(d32)) =
                (left.get(match_pos..match_pos + 32), right.get_mut(..32))
            {
                d32[0..16].copy_from_slice(&s32[0..16]);
                d32[16..32].copy_from_slice(&s32[16..32]);
                return;
            }
        }
        {
            let (left, right) = dst.split_at_mut(op);
            if let (Some(s16), Some(d16)) =
                (left.get(match_pos..match_pos + 16), right.get_mut(..16))
            {
                d16.copy_from_slice(s16);
            }
        }
        {
            let (left, right) = dst.split_at_mut(op + 16);
            if let (Some(s16), Some(d16)) = (
                left.get(match_pos + 16..match_pos + 32),
                right.get_mut(..16),
            ) {
                d16.copy_from_slice(s16);
            }
        }
        return;
    }
    if offset >= length {
        let (history, tail) = dst.split_at_mut(op);
        if length <= 256 {
            let padded = (length + 31) & !31;
            if let (Some(s), Some(d)) = (
                history.get(match_pos..match_pos + padded),
                tail.get_mut(..padded),
            ) {
                let (sc, _) = s.as_chunks::<32>();
                let (dc, _) = d.as_chunks_mut::<32>();
                for (dst_c, src_c) in dc.iter_mut().zip(sc.iter()) {
                    dst_c[0..16].copy_from_slice(&src_c[0..16]);
                    dst_c[16..32].copy_from_slice(&src_c[16..32]);
                }
                return;
            }
        }
        tail[..length].copy_from_slice(&history[match_pos..match_pos + length]);
        return;
    }
    copy_overlap_doubling(dst, op, offset, length);
}

/// Exact-length match copier (safe tail path).
#[inline(always)]
pub(crate) fn copy_match_general(dst: &mut [u8], op: usize, offset: usize, length: usize) {
    if offset < 16 {
        copy_small_offset::<false>(dst, op, offset, length);
        return;
    }
    if offset >= length {
        let (history, tail) = dst.split_at_mut(op);
        let src_start = op - offset;
        tail[..length].copy_from_slice(&history[src_start..src_start + length]);
        return;
    }
    copy_overlap_doubling(dst, op, offset, length);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    Token,
    SafeLiteralCopy,
    SafeMatchCopy,
}

/// Decode a raw LZ4 block `src` into `dst`, returning the number of decompressed bytes written.
///
/// Matches `lz4` 1.10.0 `LZ4_decompress_safe` acceptance rules (except that a zero match offset
/// is rejected; see the [module docs](self)), including end-of-block
/// literal constraints (`LASTLITERALS = 5`, `MFLIMIT = 12`). This function expects a raw LZ4
/// block, not an LZ4 frame container.
///
/// # Errors
///
/// Returns [`Error::Malformed`] if `src` is empty (except `[0]` for an empty output), truncated,
/// contains an out-of-bounds back-reference offset or violates the LZ4 end-of-block rules, and
/// [`Error::OutputTooSmall`] if the block needs more than `dst.len()` bytes of output. The
/// contents of `dst` are unspecified after an error.
pub fn decompress_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
    let iend = src.len();
    let oend = dst.len();

    if oend == 0 {
        // `LZ4_decompress_safe` accepts only `[0]` for an empty output. A block whose first
        // literal run is present needs output space; anything else is malformed (a first
        // sequence without literals starts with a match, which has nothing to reference).
        if src == [0] {
            return Ok(0);
        }
        let Some(&token) = src.first() else {
            return Err(Error::Malformed);
        };
        let mut ip = 1;
        let mut lit_len = usize::from(token) >> ML_BITS;
        if lit_len == RUN_MASK {
            lit_len += read_var_len(src, &mut ip, iend.saturating_sub(RUN_MASK))?;
        }
        let literals_present = ip.checked_add(lit_len).is_some_and(|end| end <= iend);
        return Err(if lit_len > 0 && literals_present {
            Error::OutputTooSmall
        } else {
            Error::Malformed
        });
    }
    if iend == 0 {
        return Err(Error::Malformed);
    }

    let mut ip: usize = 0;
    let mut op: usize = 0;
    let mut token: usize = 0;
    let mut length: usize = 0;
    let mut offset: usize = 0;
    let mut entry = Entry::Token;

    let iend_minus_15 = iend.saturating_sub(RUN_MASK);
    let iend_minus_4 = iend.saturating_sub(LASTLITERALS - 1);

    if oend >= FASTLOOP_SAFE_DISTANCE && iend >= 18 {
        let fast_oend = oend - FASTLOOP_SAFE_DISTANCE;
        let fast_iend = iend - 18;
        let lit_oend = oend - 32;
        let lit_iend = iend.saturating_sub(32);

        'fast: while op < fast_oend && ip <= fast_iend {
            let in_win: &[u8; 18] = (&src[ip..ip + 18]).try_into().unwrap();
            token = in_win[0] as usize;
            let lit_len = token >> ML_BITS;

            if lit_len != RUN_MASK {
                dst[op..op + 16].copy_from_slice(&in_win[1..17]);
                offset = u16::from_le_bytes([in_win[1 + lit_len], in_win[2 + lit_len]]) as usize;
                ip += 1 + lit_len + 2;
                op += lit_len;
            } else {
                ip += 1;
                length = RUN_MASK;
                let addl = read_var_len(src, &mut ip, iend_minus_15)?;
                length = length.wrapping_add(addl);
                if op.checked_add(length).is_none() || ip.checked_add(length).is_none() {
                    return Err(Error::Malformed);
                }
                if op + length > lit_oend || ip + length > lit_iend {
                    entry = Entry::SafeLiteralCopy;
                    break 'fast;
                }
                dst[op..op + length].copy_from_slice(&src[ip..ip + length]);
                ip += length;
                op += length;
                offset = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
                ip += 2;
            }

            length = token & ML_MASK;
            if length != ML_MASK {
                length += MINMATCH;
                if op + length >= fast_oend {
                    entry = Entry::SafeMatchCopy;
                    break 'fast;
                }
                if offset >= 8 && offset <= op {
                    copy_short_match_18(dst, op, offset);
                    op += length;
                    continue 'fast;
                }
            } else {
                let addl = read_var_len(src, &mut ip, iend_minus_4)?;
                length = length.wrapping_add(addl).wrapping_add(MINMATCH);
                if op.checked_add(length).is_none() {
                    return Err(Error::Malformed);
                }
                if op + length >= fast_oend {
                    entry = Entry::SafeMatchCopy;
                    break 'fast;
                }
            }

            if offset == 0 || offset > op {
                return Err(Error::Malformed);
            }
            copy_match_fastloop(dst, op, offset, length);
            op += length;
        }
    }

    // Safe tail loop: exact LZ4 1.10.0 boundary semantics.
    'safe: loop {
        'smc: {
            'cm: {
                'lit: {
                    match entry {
                        Entry::Token => {}
                        Entry::SafeLiteralCopy => {
                            entry = Entry::Token;
                            break 'lit;
                        }
                        Entry::SafeMatchCopy => {
                            entry = Entry::Token;
                            break 'smc;
                        }
                    }

                    let Some(&t) = src.get(ip) else {
                        return Err(Error::Malformed);
                    };
                    ip += 1;
                    token = t as usize;
                    length = token >> ML_BITS;

                    if length != RUN_MASK
                        && iend > 16
                        && ip < iend - 16
                        && oend >= 32
                        && op <= oend - 32
                    {
                        dst[op..op + 16].copy_from_slice(&src[ip..ip + 16]);
                        op += length;
                        ip += length;

                        length = token & ML_MASK;
                        offset = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
                        ip += 2;

                        if length != ML_MASK && offset >= 8 && offset <= op {
                            copy_short_match_18(dst, op, offset);
                            op += length + MINMATCH;
                            continue 'safe;
                        }
                        break 'cm;
                    }

                    if length == RUN_MASK {
                        let addl = read_var_len(src, &mut ip, iend_minus_15)?;
                        length = length.wrapping_add(addl);
                        if op.checked_add(length).is_none() || ip.checked_add(length).is_none() {
                            return Err(Error::Malformed);
                        }
                    }
                }
                let cpy = op.wrapping_add(length);
                if cpy > oend.saturating_sub(MFLIMIT)
                    || ip.wrapping_add(length) > iend.saturating_sub(2 + 1 + LASTLITERALS)
                    || oend < MFLIMIT
                    || iend < 2 + 1 + LASTLITERALS
                {
                    let lit_end = ip.wrapping_add(length);
                    if lit_end != iend {
                        // Not the final literal run. If the input cannot hold the match offset
                        // and last literals that must follow, the block is malformed; otherwise
                        // the run ends too close to the end of `dst` (`MFLIMIT`).
                        let input_short = lit_end > iend.saturating_sub(2 + 1 + LASTLITERALS)
                            || iend < 2 + 1 + LASTLITERALS;
                        return Err(if input_short {
                            Error::Malformed
                        } else {
                            Error::OutputTooSmall
                        });
                    }
                    if cpy > oend {
                        return Err(Error::OutputTooSmall);
                    }
                    dst[op..cpy].copy_from_slice(&src[ip..ip + length]);
                    op = cpy;
                    break 'safe;
                } else {
                    dst[op..cpy].copy_from_slice(&src[ip..ip + length]);
                    ip += length;
                    op = cpy;
                }

                offset = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
                ip += 2;
                length = token & ML_MASK;
            }
            if length == ML_MASK {
                let addl = read_var_len(src, &mut ip, iend_minus_4)?;
                length = length.wrapping_add(addl);
                if op.checked_add(length).is_none() {
                    return Err(Error::Malformed);
                }
            }
            length = length.wrapping_add(MINMATCH);
        }
        if offset == 0 || offset > op {
            return Err(Error::Malformed);
        }
        let Some(cpy) = op.checked_add(length) else {
            return Err(Error::Malformed);
        };
        if oend < LASTLITERALS || cpy > oend - LASTLITERALS {
            // A valid block ends every match at least `LASTLITERALS` bytes before its end.
            return Err(Error::OutputTooSmall);
        }
        copy_match_general(dst, op, offset, length);
        op = cpy;
    }

    Ok(op)
}

/// One sequence of an LZ4 block: a literal run, then an optional match `(offset, length)`.
/// The last sequence of a block has no match.
struct Lz4Sequence<'a> {
    literals: &'a [u8],
    back_reference: Option<(usize, usize)>,
    /// Encoded length of the sequence in `src`.
    len: usize,
}

/// Parse the sequence at the start of `src`, the rest of an LZ4 block. Returns `None` when the
/// input ends inside the sequence or right after its match.
fn parse_lz4_sequence(src: &[u8]) -> Option<Lz4Sequence<'_>> {
    let length = |nibble: u8, pos: &mut usize| {
        let mut len = nibble as usize;
        if nibble == 15 {
            while src.get(*pos..*pos + 8) == Some(&[255; 8][..]) {
                len = len.checked_add(8 * 255)?;
                *pos += 8;
            }
            loop {
                let byte = *src.get(*pos)?;
                *pos += 1;
                len = len.checked_add(byte as usize)?;
                if byte != 255 {
                    break;
                }
            }
        }
        Some(len)
    };
    let token = *src.first()?;
    let mut pos = 1;
    let literal_len = length(token >> 4, &mut pos)?;
    let literals = src.get(pos..pos.checked_add(literal_len)?)?;
    pos += literal_len;
    let mut back_reference = None;
    if pos < src.len() {
        let offset = u16::from_le_bytes(*src[pos..].first_chunk::<2>()?) as usize;
        pos += 2;
        let match_len = MINMATCH.checked_add(length(token & 0x0F, &mut pos)?)?;
        if pos == src.len() {
            return None;
        }
        back_reference = Some((offset, match_len));
    }
    Some(Lz4Sequence {
        literals,
        back_reference,
        len: pos,
    })
}

/// Whether a well-formed LZ4 block has at most 32 sequences with a literal run under 1 KiB.
/// Walks sequence headers only and stops at the 33rd such sequence.
fn is_literal_heavy_lz4_block(mut src: &[u8]) -> bool {
    let mut short_runs = 0u32;
    while !src.is_empty() {
        let Some(sequence) = parse_lz4_sequence(src) else {
            return false;
        };
        short_runs += u32::from(sequence.literals.len() < 1024);
        if short_runs > 32 {
            return false;
        }
        src = &src[sequence.len..];
    }
    true
}

/// Decode `src` by appending its sequences to `out` without pre-zeroing `max_out` bytes.
/// Returns `None` when the block is malformed, violates `LASTLITERALS`/`MFLIMIT` end-of-block
/// rules, or exceeds `max_out` (caller truncates `out` and falls back to [`decompress_into`]).
fn copy_lz4_sequences(
    mut src: &[u8],
    out: &mut alloc::vec::Vec<u8>,
    max_out: usize,
) -> Option<usize> {
    let start = out.len();
    let mut had_match = false;
    while !src.is_empty() {
        let sequence = parse_lz4_sequence(src)?;
        let written = out.len() - start;
        if sequence.literals.len() > max_out.checked_sub(written)? {
            return None;
        }
        out.extend_from_slice(sequence.literals);
        if let Some((offset, match_len)) = sequence.back_reference {
            let written = out.len() - start;
            let remaining = max_out.checked_sub(written)?;
            if offset == 0
                || offset > written
                || remaining < MFLIMIT
                || match_len > remaining.saturating_sub(LASTLITERALS)
            {
                return None;
            }
            let from = out.len() - offset;
            if offset >= match_len {
                out.extend_from_within(from..from + match_len);
            } else {
                for index in from..from + match_len {
                    out.push(out[index]);
                }
            }
            had_match = true;
        } else if had_match && sequence.literals.len() < LASTLITERALS {
            return None;
        }
        src = &src[sequence.len..];
    }
    Some(out.len() - start)
}

/// Decode a raw LZ4 block, appending at most `max_out` bytes to `out` and returning the number of
/// bytes appended.
///
/// For incompressible or literal-heavy blocks (`src.len() >= max_out - max_out / 10` with at most
/// 32 short literal runs), sequences are appended directly without pre-zeroing a `max_out`-byte
/// output slice. All other blocks cap pre-allocation to `max_out.min(src.len() * 255)` and decode
/// via [`decompress_into`].
///
/// On error, `out` is truncated back to its original length.
pub fn decompress_append(
    src: &[u8],
    out: &mut alloc::vec::Vec<u8>,
    max_out: usize,
) -> Result<usize, Error> {
    if src.is_empty() {
        return Err(Error::Malformed);
    }
    let start = out.len();
    if max_out > 0
        && src.len() >= max_out.saturating_sub(max_out / 10)
        && is_literal_heavy_lz4_block(src)
    {
        if let Some(written) = copy_lz4_sequences(src, out, max_out) {
            return Ok(written);
        }
        out.truncate(start);
    }
    let room = max_out.min(src.len().saturating_mul(255));
    out.try_reserve_exact(room)
        .map_err(|_| Error::OutputTooSmall)?;
    out.resize(start + room, 0);
    match decompress_into(src, &mut out[start..]) {
        Ok(written) => {
            out.truncate(start + written);
            Ok(written)
        }
        Err(error) => {
            out.truncate(start);
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests;
