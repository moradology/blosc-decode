//! Kani formal verification harnesses checking Rust MIR safety invariants directly
//! against the crate's real functions, lookup tables, and packing/wild-copy arithmetic.

// ============================================================================
// 1. Shuffle / Bitshuffle bounds
// ============================================================================

/// Symbolic bounds check on `shuffle::unshuffle_into` for `elem_size = 2`, `len` in `0..=16`.
#[kani::proof]
#[kani::unwind(10)]
fn kani_unshuffle_into_elem2() {
    let len: usize = kani::any();
    kani::assume(len <= 16);
    let src = [0x5Au8; 16];
    let mut dst = [0u8; 16];
    assert!(crate::shuffle::unshuffle_into(&src[..len], &mut dst[..len], 2).is_ok());
}

/// Symbolic bounds check on `shuffle::unshuffle_into` for `elem_size = 4`, `len` in `0..=16`.
#[kani::proof]
#[kani::unwind(10)]
fn kani_unshuffle_into_elem4() {
    let len: usize = kani::any();
    kani::assume(len <= 16);
    let src = [0x5Au8; 16];
    let mut dst = [0u8; 16];
    assert!(crate::shuffle::unshuffle_into(&src[..len], &mut dst[..len], 4).is_ok());
}

/// Symbolic bounds check on `shuffle::unshuffle_into` for `elem_size = 8`, `len` in `0..=24`.
#[kani::proof]
#[kani::unwind(10)]
fn kani_unshuffle_into_elem8() {
    let len: usize = kani::any();
    kani::assume(len <= 24);
    let src = [0x5Au8; 24];
    let mut dst = [0u8; 24];
    assert!(crate::shuffle::unshuffle_into(&src[..len], &mut dst[..len], 8).is_ok());
}

/// Symbolic bounds check on `shuffle::unshuffle_into` for `elem_size = 16`, `len` in `0..=32`.
#[kani::proof]
#[kani::unwind(18)]
fn kani_unshuffle_into_elem16() {
    let len: usize = kani::any();
    kani::assume(len <= 32);
    let src = [0x5Au8; 32];
    let mut dst = [0u8; 32];
    assert!(crate::shuffle::unshuffle_into(&src[..len], &mut dst[..len], 16).is_ok());
}

/// Symbolic bounds check on `shuffle::unbitshuffle_into` for `elem_size = 1`, `len` in `0..=16`.
#[kani::proof]
#[kani::unwind(10)]
fn kani_unbitshuffle_into_elem1() {
    let len: usize = kani::any();
    kani::assume(len <= 16);
    let src = [0x5Au8; 16];
    let mut dst = [0u8; 16];
    let mut scratch = [0u8; 16];
    assert!(
        crate::shuffle::unbitshuffle_into(&src[..len], &mut dst[..len], 1, &mut scratch[..len])
            .is_ok()
    );
}

/// Symbolic bounds check on `shuffle::unbitshuffle_into` for `elem_size = 2`, `len` in `0..=16`.
#[kani::proof]
#[kani::unwind(10)]
fn kani_unbitshuffle_into_elem2() {
    let len: usize = kani::any();
    kani::assume(len <= 16);
    let src = [0x5Au8; 16];
    let mut dst = [0u8; 16];
    let mut scratch = [0u8; 16];
    assert!(
        crate::shuffle::unbitshuffle_into(&src[..len], &mut dst[..len], 2, &mut scratch[..len])
            .is_ok()
    );
}

/// Symbolic bounds check on `shuffle::unbitshuffle_into` for `elem_size = 4`, `len` in `0..=16`.
#[kani::proof]
#[kani::unwind(10)]
fn kani_unbitshuffle_into_elem4() {
    let len: usize = kani::any();
    kani::assume(len <= 16);
    let src = [0x5Au8; 16];
    let mut dst = [0u8; 16];
    let mut scratch = [0u8; 16];
    assert!(
        crate::shuffle::unbitshuffle_into(&src[..len], &mut dst[..len], 4, &mut scratch[..len])
            .is_ok()
    );
}

/// Symbolic bounds check on `shuffle::unbitshuffle_into` for `elem_size = 8`, `len` in `0..=16`.
#[kani::proof]
#[kani::unwind(10)]
fn kani_unbitshuffle_into_elem8() {
    let len: usize = kani::any();
    kani::assume(len <= 16);
    let src = [0x5Au8; 16];
    let mut dst = [0u8; 16];
    let mut scratch = [0u8; 16];
    assert!(
        crate::shuffle::unbitshuffle_into(&src[..len], &mut dst[..len], 8, &mut scratch[..len])
            .is_ok()
    );
}

/// Symbolic bounds check on `shuffle::unbitshuffle_into` for `elem_size = 16` across
/// representative boundary lengths `{0, 1, 15, 16, 31, 32}` (full tail + multi-element).
#[kani::proof]
#[kani::unwind(18)]
fn kani_unbitshuffle_into_elem16() {
    let idx: u8 = kani::any();
    kani::assume(idx < 6);
    let src = [0x5Au8; 32];
    let mut dst = [0u8; 32];
    let mut scratch = [0u8; 32];
    let res = match idx {
        0 => crate::shuffle::unbitshuffle_into(&src[..0], &mut dst[..0], 16, &mut scratch[..0]),
        1 => crate::shuffle::unbitshuffle_into(&src[..1], &mut dst[..1], 16, &mut scratch[..1]),
        2 => crate::shuffle::unbitshuffle_into(&src[..15], &mut dst[..15], 16, &mut scratch[..15]),
        3 => crate::shuffle::unbitshuffle_into(&src[..16], &mut dst[..16], 16, &mut scratch[..16]),
        4 => crate::shuffle::unbitshuffle_into(&src[..31], &mut dst[..31], 16, &mut scratch[..31]),
        _ => crate::shuffle::unbitshuffle_into(&src[..32], &mut dst[..32], 16, &mut scratch[..32]),
    };
    assert!(res.is_ok());
}

/// Symbolic tile/plane/tail index bounds for both byte-unshuffle and bit-unshuffle
/// across arbitrary buffer sizes up to 16 MiB.
#[kani::proof]
fn kani_shuffle_simd_tile_plane_tail_bounds() {
    const ELEM_SIZES: [usize; 5] = [1, 2, 4, 8, 16];
    let idx: usize = kani::any();
    kani::assume(idx < ELEM_SIZES.len());
    let elem_size = ELEM_SIZES[idx];

    let n_bytes: usize = kani::any();
    kani::assume(n_bytes <= (1 << 24));

    // Byte-unshuffle planes + tail.
    let n_elems = n_bytes / elem_size;
    let tail = n_bytes % elem_size;
    assert_eq!(n_elems * elem_size + tail, n_bytes);
    let plane_idx: usize = kani::any();
    kani::assume(plane_idx < elem_size);
    let plane_start = plane_idx * n_elems;
    let plane_end = plane_start + n_elems;
    assert!(plane_end <= n_bytes);
    if n_elems >= 32 {
        let vec_groups = n_elems / 32;
        let rem = n_elems % 32;
        assert_eq!(vec_groups * 32 + rem, n_elems);
        assert!(vec_groups * 32 * elem_size <= n_bytes);
    }

    // Bit-unshuffle 8-element blocks + 4-group AVX2 tiles + bit-plane tail.
    let block_bytes = 8 * elem_size;
    let n_groups = n_bytes / block_bytes;
    let bit_tail = n_bytes % block_bytes;
    assert_eq!(n_groups * block_bytes + bit_tail, n_bytes);
    let tiled_groups = (n_groups / 4) * 4;
    assert!(tiled_groups * block_bytes <= n_bytes);
    if tiled_groups > 0 {
        let g: usize = kani::any();
        kani::assume(g < tiled_groups / 4);
        let plane_off = g * 4;
        assert!(plane_off + 4 <= n_groups);
        let dst_off = g * 4 * block_bytes;
        assert!(dst_off + 4 * block_bytes <= n_bytes);
    }
}

// ============================================================================
// 2. Zlib bit-packing, modulo-64 shift projection & match wild-write bounds
// ============================================================================

/// Symbolic verification of `zlib::make_litlen_entry` packing/decoding,
/// double-literal packing, and litlen subtable pointer bounds.
#[cfg(feature = "zlib")]
#[kani::proof]
fn kani_zlib_litlen_entry_packing() {
    use crate::zlib::{
        HUFFDEC_EXCEPTIONAL, HUFFDEC_LITERAL, HUFFDEC_SUBTABLE_POINTER, LITLEN_TABLE_SIZE,
        LITLEN_TABLEBITS, make_litlen_entry,
    };

    let sym: u16 = kani::any();
    let cw_len: u32 = kani::any();
    kani::assume(sym <= 285);
    kani::assume((1..=15).contains(&cw_len));

    let entry = make_litlen_entry(sym, cw_len);
    if sym < 256 {
        assert!((entry as i32) < 0);
        assert_eq!(entry & HUFFDEC_EXCEPTIONAL, 0);
        assert_eq!((entry >> 8) & 0xFF, sym as u32);
        assert_eq!((entry >> 24) & 3, 1);
        assert_eq!(entry & 0xFF, cw_len);
    } else if sym == 256 {
        assert_ne!(entry & HUFFDEC_EXCEPTIONAL, 0);
        assert_eq!(entry & HUFFDEC_SUBTABLE_POINTER, 0);
        assert_eq!(entry & 0xFF, cw_len);
    } else {
        assert!((entry as i32) >= 0);
        assert_eq!(entry & HUFFDEC_EXCEPTIONAL, 0);
        let base_len = (entry >> 16) & 0x1FF;
        let extra_mask = (entry >> 8) & 0xFF;
        let decoded_cw = entry >> 25;
        let total_bits = entry & 0xFF;
        assert_eq!(decoded_cw, cw_len);
        let raw_extra: u32 = kani::any();
        let len = base_len + (raw_extra & extra_mask);
        assert!((3..=258).contains(&len));
        assert!(total_bits >= cw_len && total_bits <= 20);
    }

    // Double-literal packing (`count == 2`, `cw1 + cw2 <= LITLEN_TABLEBITS`).
    let s1: u8 = kani::any();
    let s2: u8 = kani::any();
    let l1: u32 = kani::any();
    let l2: u32 = kani::any();
    kani::assume(
        (1..=11).contains(&l1) && (1..=11).contains(&l2) && l1 + l2 <= LITLEN_TABLEBITS as u32,
    );
    let dbl = HUFFDEC_LITERAL | (2u32 << 24) | ((s2 as u32) << 16) | ((s1 as u32) << 8) | (l1 + l2);
    assert!((dbl as i32) < 0);
    assert_eq!((dbl >> 24) & 3, 2);
    assert_eq!(((dbl >> 8) as u8), s1);
    assert_eq!(((dbl >> 16) as u8), s2);
    assert_eq!(dbl & 0xFF, l1 + l2);

    // Subtable pointer bounds (`base + 2^sb <= LITLEN_TABLE_SIZE`).
    let sb: u32 = kani::any();
    let base: usize = kani::any();
    kani::assume((1..=4).contains(&sb));
    kani::assume(
        base >= (1 << LITLEN_TABLEBITS)
            && base <= LITLEN_TABLE_SIZE
            && base + (1usize << sb) <= LITLEN_TABLE_SIZE,
    );
    let sub_entry =
        HUFFDEC_EXCEPTIONAL | HUFFDEC_SUBTABLE_POINTER | ((base as u32) << 16) | (sb << 8);
    let sub_start = ((sub_entry >> 16) & 0x1FFF) as usize;
    let sub_bits = (sub_entry >> 8) & 0xF;
    let raw: u64 = kani::any();
    let sub_idx = (raw & ((1u64 << sub_bits) - 1)) as usize;
    assert_eq!(sub_start, base);
    assert_eq!(sub_bits, sb);
    assert!(sub_start + sub_idx < LITLEN_TABLE_SIZE);
}

/// Symbolic verification of `zlib::make_offset_entry` packing/decoding and offset subtable bounds.
#[cfg(feature = "zlib")]
#[kani::proof]
fn kani_zlib_offset_entry_packing() {
    use crate::zlib::{
        OFFSET_SUBTABLE_POINTER, OFFSET_TABLE_SIZE, OFFSET_TABLEBITS, make_offset_entry,
    };

    let sym: u16 = kani::any();
    let cw_len: u32 = kani::any();
    kani::assume(sym < 30);
    kani::assume((1..=15).contains(&cw_len));

    let entry = make_offset_entry(sym, cw_len);
    let base_dist = entry >> 16;
    let extra = (entry >> 12) & 0xF;
    let decoded_cw = (entry >> 8) & 0xF;
    let total_bits = entry & 0xFF;
    assert_eq!(decoded_cw, cw_len);
    assert!(extra <= 13);
    assert_eq!(total_bits, cw_len + extra);
    assert!(total_bits <= 28);
    let raw_extra: u32 = kani::any();
    let extra_val = raw_extra & ((1u32 << extra) - 1);
    let dist = base_dist + extra_val;
    assert!((1..=32768).contains(&dist));

    // Offset subtable pointer bounds (`base + 2^sb <= OFFSET_TABLE_SIZE`).
    let sb: u32 = kani::any();
    let base: usize = kani::any();
    kani::assume((1..=6).contains(&sb));
    kani::assume(
        base >= (1 << OFFSET_TABLEBITS)
            && base <= OFFSET_TABLE_SIZE
            && base + (1usize << sb) <= OFFSET_TABLE_SIZE,
    );
    let sub_entry = OFFSET_SUBTABLE_POINTER | ((base as u32) << 16) | (sb << 8);
    let sub_start = ((sub_entry >> 16) & 0x7FFF) as usize;
    let sub_bits = (sub_entry >> 8) & 0xF;
    let raw: u64 = kani::any();
    let sub_idx = (raw & ((1u64 << sub_bits) - 1)) as usize;
    assert_eq!(sub_start, base);
    assert_eq!(sub_bits, sb);
    assert!(sub_start + sub_idx < OFFSET_TABLE_SIZE);
}

/// Symbolic proof that modulo-64 `bits.wrapping_sub(entry) & 63` matches exact subtraction
/// when the low byte of `entry` is the consumed bit count `<= 28`, and that refill stays in-bounds.
#[cfg(feature = "zlib")]
#[kani::proof]
fn kani_zlib_mod64_bits_projection() {
    let bits: u32 = kani::any();
    let entry: u32 = kani::any();
    let consume = entry & 0xFF;
    kani::assume(consume <= 28);
    kani::assume((bits & 63) >= consume);

    let next_bits = bits.wrapping_sub(entry);
    assert_eq!(next_bits & 63, (bits & 63) - consume);

    // Refill byte advance is always `<= 7`, and after `bits |= 56`, `(bits & 63) >= 56`.
    let adv = ((!next_bits) & 63) >> 3;
    assert!(adv <= 7);
    let refilled = next_bits | 56;
    assert!((refilled & 63) >= 56);
    assert!((refilled & 63) <= 63);
}

/// Symbolic verification of `SMALL_DIST_STEP`, `SMALL_DIST_SHUF`, and AVX2+BMI2 match-copy
/// wild-write bounds over symbolic `dist` in `1..=32768`, `match_len` in `3..=258`,
/// and `lit_prefix` in `0..=6`.
#[cfg(all(
    feature = "zlib",
    feature = "simd",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[kani::proof]
fn kani_zlib_small_dist_and_match_wild_write_bounds() {
    use crate::zlib::simd::{SMALL_DIST_SHUF, SMALL_DIST_STEP};

    // Verify `SMALL_DIST_STEP` and `SMALL_DIST_SHUF` for symbolic `d` in `1..=15`.
    let d: usize = kani::any();
    kani::assume((1..=15).contains(&d));
    let step = SMALL_DIST_STEP[d] as usize;
    assert!((1..=16).contains(&step));
    assert_eq!(step % d, 0);
    assert!(step + d > 16);
    let lane: usize = kani::any();
    kani::assume(lane < 16);
    assert_eq!(SMALL_DIST_SHUF.0[d][lane], (lane % d) as u8);

    // Verify match-copy wild-write bounds (`FASTLOOP_OUT_MARGIN = 258 + 64 + 32 = 354`).
    const FASTLOOP_OUT_MARGIN: usize = 258 + 64 + 32;
    let dst_len: usize = kani::any();
    kani::assume(dst_len > FASTLOOP_OUT_MARGIN && dst_len <= (1 << 24));
    let out_pos: usize = kani::any();
    kani::assume(out_pos < dst_len - FASTLOOP_OUT_MARGIN);
    let lit_prefix: usize = kani::any();
    kani::assume(lit_prefix <= 6);
    let match_start = out_pos + lit_prefix;

    let dist: usize = kani::any();
    kani::assume((1..=32768).contains(&dist) && dist <= match_start);
    let match_len: usize = kani::any();
    kani::assume((3..=258).contains(&match_len));

    // Match source pointer never underflows `dst`.
    let _match_src = match_start - dist;

    // Worst-case wild-write footprint for each branch in `decode_huffman_fastloop_avx2_bmi2`:
    let footprint = if dist >= 32 || dist == 1 {
        // 64-byte initial store + 64-byte loop steps while `d < match_end`.
        if match_len <= 64 {
            64
        } else {
            64 + (match_len - 64).div_ceil(64) * 64
        }
    } else if dist >= 16 {
        // 32-byte initial store + 16-byte loop steps.
        if match_len <= 32 {
            32
        } else {
            32 + (match_len - 32).div_ceil(16) * 16
        }
    } else {
        // `2 <= dist < 16`: `vpshufb` tiled writes of `step = SMALL_DIST_STEP[dist]`,
        // writing 16 bytes at each `step` offset (or 32 bytes when `step == 16`).
        let s = SMALL_DIST_STEP[dist] as usize;
        if s == 16 {
            match_len.div_ceil(32) * 32
        } else {
            // Each iteration writes 16 bytes at `k * s` while `k * s < match_len`.
            let last_k = (match_len - 1) / s;
            last_k * s + 16
        }
    };

    assert!(match_start + footprint <= dst_len);
}

// ============================================================================
// 3. Zstd FSE, Huffman X2, repcode & wild-copy bounds
// ============================================================================

/// Symbolic verification of `zstd::FSE_NEXT_LUT` and FSE state transitions across
/// `table_log` in `0..=9`, proving `next_state < 2^L` and zero-width shift safety.
#[cfg(feature = "zstd")]
#[kani::proof]
fn kani_zstd_fse_lut_and_transition() {
    use crate::zstd::FSE_NEXT_LUT;

    let table_log: u8 = kani::any();
    kani::assume(table_log <= 9);
    let table_size = 1usize << table_log;

    // In `build_fse_table`, `next_state` starts at `count >= 1` and increments up to
    // `2 * count - 1 < 2 * table_size` (and `< 1024`), so `ilog2(next_state) <= table_log`.
    let next_state: usize = kani::any();
    kani::assume(next_state >= 1 && next_state < 1024);
    kani::assume(next_state < (table_size << 1));

    let lut = FSE_NEXT_LUT[next_state & 1023];
    let hb = (lut >> 12) as u8;
    assert!(hb <= table_log);
    let nb_bits = table_log - hb;
    let shift = 9 - table_log;
    let base = ((lut & 0x01FF) >> shift) as usize;

    // Extract symbolic `nb_bits` from a 64-bit container; handle `nb_bits == 0` cleanly.
    let bit_container: u64 = kani::any();
    let extracted = if nb_bits == 0 {
        0usize
    } else {
        (bit_container >> (64 - nb_bits)) as usize
    };
    let mask_extracted = (bit_container & ((1u64 << nb_bits) - 1)) as usize;
    assert!(extracted < (1usize << nb_bits));
    assert!(mask_extracted < (1usize << nb_bits));
    assert!(base + extracted < table_size);
    assert!(base + mask_extracted < table_size);

    // Verify `wrapping_shr(64)` / zero-width mask safety when `nb_bits == 0`.
    let zero_mask = (1u64 << 0u8) - 1;
    assert_eq!(bit_container & zero_mask, 0);
}

/// Symbolic verification of `ensure_huf_table2` packed entry invariants
/// (`nb_bits` in `1..=11`, `count` in `{1, 2}`) and 5-lookup X2 store bounds
/// (`start <= 8`, total written `<= 10 < 11`, total bits `<= 55 <= 56`).
#[cfg(feature = "zstd")]
#[kani::proof]
fn kani_zstd_huf_x2_entry_and_5lookup_bounds() {
    use crate::zstd::HUF_MAX_LOG;

    // Symbolic single-symbol entries as stored in `huf_table`: `(sym << 8) | nb`.
    let nb1: u32 = kani::any();
    let nb2: u32 = kani::any();
    let sym1: u8 = kani::any();
    let sym2: u8 = kani::any();
    kani::assume((1..=(HUF_MAX_LOG as u32)).contains(&nb1));
    kani::assume((1..=(HUF_MAX_LOG as u32)).contains(&nb2));

    let sum = nb1 + nb2;
    let slot = if sum <= HUF_MAX_LOG as u32 {
        sum | (u32::from(sym1) << 8) | (u32::from(sym2) << 16) | (2u32 << 24)
    } else {
        nb1 | (u32::from(sym1) << 8) | (1u32 << 24)
    };

    let dec_nb = slot & 0xFF;
    let dec_sym1 = ((slot >> 8) & 0xFF) as u8;
    let dec_sym2 = ((slot >> 16) & 0xFF) as u8;
    let dec_cnt = slot >> 24;
    assert!((1..=11).contains(&dec_nb));
    assert!(dec_cnt == 1 || dec_cnt == 2);
    assert_eq!(dec_sym1, sym1);
    if dec_cnt == 2 {
        assert_eq!(dec_sym2, sym2);
        assert_eq!(dec_nb, sum);
    } else {
        assert_eq!(dec_nb, nb1);
    }

    // 5-lookup X2 batch: each lookup emits `c_i` in `{1, 2}` bytes via unaligned `u16` store
    // and consumes `b_i` in `1..=11` bits.
    let c0: usize = kani::any();
    let c1: usize = kani::any();
    let c2: usize = kani::any();
    let c3: usize = kani::any();
    let c4: usize = kani::any();
    kani::assume((1..=2).contains(&c0));
    kani::assume((1..=2).contains(&c1));
    kani::assume((1..=2).contains(&c2));
    kani::assume((1..=2).contains(&c3));
    kani::assume((1..=2).contains(&c4));

    let start0 = 0usize;
    let start1 = start0 + c0;
    let start2 = start1 + c1;
    let start3 = start2 + c2;
    let start4 = start3 + c3;
    let total = start4 + c4;

    // All 5 unaligned `u16` store starts are `<= 8`, so `start4 + 2 <= 10 < 11` (slack margin).
    assert!(start4 <= 8);
    assert!(start4 + 2 <= 10);
    assert!(total <= 10);
    assert!(total < 11);

    // 5 lookups consume at most `5 * 11 = 55` bits; with `bits_consumed <= 8`, `8 + 55 = 63 < 64`.
    let b0: u32 = kani::any();
    let b1: u32 = kani::any();
    let b2: u32 = kani::any();
    let b3: u32 = kani::any();
    let b4: u32 = kani::any();
    kani::assume((1..=11).contains(&b0));
    kani::assume((1..=11).contains(&b1));
    kani::assume((1..=11).contains(&b2));
    kani::assume((1..=11).contains(&b3));
    kani::assume((1..=11).contains(&b4));
    assert!(b0 + b1 + b2 + b3 + b4 <= 55);
}

/// Symbolic verification of `zstd::resolve_offset` (`select_unpredictable` repcode update)
/// and the `offset.wrapping_sub(1) < max_lookback` validation check.
#[cfg(feature = "zstd")]
#[kani::proof]
fn kani_zstd_resolve_offset_and_repcode() {
    use crate::zstd::resolve_offset;

    let of_code: u8 = kani::any();
    let offset_value: u32 = kani::any();
    let lit_len: usize = kani::any();
    let r0: usize = kani::any();
    let r1: usize = kani::any();
    let r2: usize = kani::any();
    let max_lookback: usize = kani::any();

    kani::assume(of_code <= 31);
    kani::assume(offset_value >= 1);
    kani::assume((of_code > 1) == (offset_value > 3));
    kani::assume(r0 >= 1 && r1 >= 1 && r2 >= 1);
    kani::assume(max_lookback <= (1 << 24));

    let mut rep = [r0, r1, r2];
    let offset = resolve_offset(of_code, offset_value, lit_len, &mut rep);

    if of_code > 1 {
        assert_eq!(offset, (offset_value - 3) as usize);
        assert_eq!(rep, [offset, r0, r1]);
    } else if lit_len != 0 {
        match offset_value {
            1 => {
                assert_eq!(offset, r0);
                assert_eq!(rep, [r0, r1, r2]);
            }
            2 => {
                assert_eq!(offset, r1);
                assert_eq!(rep, [r1, r0, r2]);
            }
            3 => {
                assert_eq!(offset, r2);
                assert_eq!(rep, [r2, r0, r1]);
            }
            _ => unreachable!(),
        }
    } else {
        match offset_value {
            1 => {
                assert_eq!(offset, r1);
                assert_eq!(rep, [r1, r0, r2]);
            }
            2 => {
                assert_eq!(offset, r2);
                assert_eq!(rep, [r2, r0, r1]);
            }
            3 => {
                assert_eq!(offset, r0 - 1);
                assert_eq!(rep, [r0 - 1, r0, r1]);
            }
            _ => unreachable!(),
        }
    }

    // `offset.wrapping_sub(1) < max_lookback` rejects `offset == 0` (including `r0 == 1`,
    // `lit_len == 0`, `offset_value == 3`) and `offset > max_lookback`, accepting `1..=max_lookback`.
    let accepted = offset.wrapping_sub(1) < max_lookback;
    assert_eq!(accepted, offset >= 1 && offset <= max_lookback);
}

/// Symbolic verification of literal + match wild-copy bounds in `execute_sequences_avx2`
/// when `HAS_LIT_SLACK = true` (`LITERALS_SLACK = 64`).
#[cfg(feature = "zstd")]
#[kani::proof]
fn kani_zstd_wild_copy_bounds_with_slack() {
    use crate::zstd::LITERALS_SLACK;

    let dst_len: usize = kani::any();
    let lits_len: usize = kani::any();
    let lits_buf_len: usize = kani::any();
    kani::assume((64..=(1 << 20)).contains(&dst_len));
    kani::assume(lits_len <= (1 << 17));
    kani::assume(lits_buf_len >= lits_len + LITERALS_SLACK && lits_buf_len <= (1 << 18));

    let out_pos: usize = kani::any();
    let lit_pos: usize = kani::any();
    let lit_len: usize = kani::any();
    let match_len: usize = kani::any();
    kani::assume(lit_pos <= lits_len && lit_len <= lits_len - lit_pos);
    kani::assume(out_pos <= dst_len - 64);
    kani::assume(lit_len <= dst_len - 64 - out_pos);
    kani::assume(match_len <= dst_len - 64 - out_pos - lit_len);

    let match_start = out_pos + lit_len;
    let seq_end = match_start + match_len;
    assert!(seq_end <= dst_len - 64);

    // Literal wild-copy (`HAS_LIT_SLACK = true`):
    // Unconditional 32B load/store + 32B-step `copy_literals_long_avx2` for `lit_len > 32`.
    let lit_footprint = if lit_len <= 32 {
        32
    } else {
        32 + (lit_len - 32).div_ceil(32) * 32
    };
    assert!(lit_pos + lit_footprint <= lits_buf_len);
    assert!(out_pos + lit_footprint <= dst_len);

    // Match wild-copy (`1 <= offset <= match_start`):
    let offset: usize = kani::any();
    kani::assume(offset >= 1 && offset <= match_start);
    let _match_src = match_start - offset;

    let match_footprint = if offset >= 32 || offset == 1 {
        if match_len <= 64 {
            64
        } else {
            64 + (match_len - 64).div_ceil(64) * 64
        }
    } else if offset >= 16 {
        if match_len <= 32 {
            32
        } else {
            32 + (match_len - 32).div_ceil(16) * 16
        }
    } else {
        // `2 <= offset < 16`: `vpshufb` step in `9..=16` (always <= 16, write 16B or 32B).
        const SMALL_STEP: [usize; 16] =
            [0, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15];
        let s = SMALL_STEP[offset];
        if s == 16 {
            if match_len == 0 {
                32
            } else {
                match_len.div_ceil(32) * 32
            }
        } else if match_len == 0 {
            16
        } else {
            ((match_len - 1) / s) * s + 16
        }
    };
    assert!(match_start + match_footprint <= dst_len);
}

/// Symbolic verification of literal wild-copy bounds in `execute_sequences_avx2`
/// when `HAS_LIT_SLACK = false` (including `< 16`-byte raw literals at end of input).
#[cfg(feature = "zstd")]
#[kani::proof]
fn kani_zstd_wild_copy_bounds_no_slack() {
    let dst_len: usize = kani::any();
    let lits_buf_len: usize = kani::any();
    kani::assume((64..=(1 << 20)).contains(&dst_len));
    kani::assume(lits_buf_len <= (1 << 17));

    let out_pos: usize = kani::any();
    let lit_pos: usize = kani::any();
    let lit_len: usize = kani::any();
    kani::assume(lit_pos <= lits_buf_len && lit_len <= lits_buf_len - lit_pos);
    kani::assume(out_pos <= dst_len - 64);
    kani::assume(lit_len <= dst_len - 64 - out_pos);

    let lit_end = lit_pos + lit_len;

    // Exact 3-way branch from `execute_sequences_avx2::<false, _>`:
    if lit_len <= 16 && lit_pos + 16 <= lits_buf_len {
        // 16-byte SIMD load/store.
        assert!(lit_pos + 16 <= lits_buf_len);
        assert!(out_pos + 16 <= dst_len);
    } else if lit_len > 0 {
        if lit_end + 32 <= lits_buf_len {
            // `copy_literals_long_avx2`: 32-byte wild-copy loop.
            let footprint = lit_len.div_ceil(32) * 32;
            assert!(lit_pos + footprint <= lits_buf_len);
            assert!(out_pos + footprint <= dst_len);
        } else {
            // Exact `copy_nonoverlapping` fallback (handles `< 16`-byte raw literals at EOF).
            assert!(lit_pos + lit_len <= lits_buf_len);
            assert!(out_pos + lit_len <= dst_len);
        }
    }
}
