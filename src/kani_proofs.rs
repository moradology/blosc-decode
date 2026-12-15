//! Kani MIR formal verification harnesses.
//!
//! Run with:
//! `cargo kani --all-features --output-format terse -j`
//!
//! Under `#[cfg(kani)]`, `crate::simd_intrinsics` supplies exact-width memory-access and
//! alignment shims (`read_unaligned::<[u8; 32]>`, `write_unaligned::<[u8; 32]>`,
//! `read_unaligned::<[u8; 16]>`, `write_unaligned::<[u8; 16]>`, `read::<__m128i>` for 16-byte
//! alignment, and exact `_bzhi_u64` / `_mm_shuffle_epi8` / broadcast semantics). This lets
//! Kani/CBMC symbolically execute the real `unsafe` functions in `src/shuffle/simd.rs`,
//! `src/zlib/simd.rs`, and `src/zstd/simd.rs` directly at the MIR level, verifying pointer
//! bounds, alignment, arithmetic overflow, and slice indexing within each harness's finite
//! buffer and unwind bounds.
//!
//! What Kani does NOT verify here: unbounded input/output lengths beyond each harness's
//! finite buffer/unwind bound (covered by the unbounded Lean 4 proofs in `proofs/lean/`),
//! LLVM x86_64 machine-code generation, or CPU microarchitecture (covered by tests and
//! libFuzzer/ASan under `--features simd`).

// ============================================================================
// 1. Pure-helper & lookup-table harnesses (real crate code)
// ============================================================================

/// Symbolic verification of `zlib::make_litlen_entry` packing/decoding across all valid
/// DEFLATE symbols (`0..=285`) and codeword lengths (`1..=15`), plus double-literal and
/// subtable pointer bounds.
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
    let sub_entry = HUFFDEC_EXCEPTIONAL
        | HUFFDEC_SUBTABLE_POINTER
        | ((base as u32) << 16)
        | (sb << 8)
        | (LITLEN_TABLEBITS as u32);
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
    let sub_entry =
        OFFSET_SUBTABLE_POINTER | ((base as u32) << 16) | (sb << 8) | (OFFSET_TABLEBITS as u32);
    assert!((sub_entry as i32) < 0);
    let sub_start = ((sub_entry >> 16) & 0x7FFF) as usize;
    let sub_bits = (sub_entry >> 8) & 0xF;
    let raw: u64 = kani::any();
    let sub_idx = (raw & ((1u64 << sub_bits) - 1)) as usize;
    assert_eq!(sub_start, base);
    assert_eq!(sub_bits, sb);
    assert!(sub_start + sub_idx < OFFSET_TABLE_SIZE);
}

/// Symbolic verification of `zlib::simd::SMALL_DIST_STEP` and `SMALL_DIST_SHUF` tables.
#[cfg(all(
    feature = "zlib",
    feature = "simd",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[kani::proof]
fn kani_zlib_small_dist_tables() {
    use crate::zlib::simd::{SMALL_DIST_SHUF, SMALL_DIST_STEP};

    let d: usize = kani::any();
    kani::assume((1..16).contains(&d));
    let step = SMALL_DIST_STEP[d] as usize;
    assert!(step >= d && step <= 16);
    assert_eq!(step % d, 0);
    assert!(step + d > 16);
    let lane: usize = kani::any();
    kani::assume(lane < 16);
    assert_eq!(SMALL_DIST_SHUF.0[d][lane], (lane % d) as u8);
}

/// Symbolic verification of `zstd::FSE_NEXT_LUT` and FSE state transitions across
/// `table_log` in `0..=9`, proving `next_state < 2^L` and zero-width shift safety.
#[cfg(feature = "zstd")]
#[kani::proof]
fn kani_zstd_fse_lut_and_transition() {
    use crate::zstd::FSE_NEXT_LUT;

    let table_log: u8 = kani::any();
    kani::assume(table_log <= 9);
    let table_size = 1usize << table_log;

    let next_state: usize = kani::any();
    kani::assume(next_state >= 1 && next_state < 1024);
    kani::assume(next_state < (table_size << 1));

    let lut = FSE_NEXT_LUT[next_state & 1023];
    let hb = (lut >> 12) as u8;
    assert!(hb <= table_log);
    let nb_bits = table_log - hb;
    let shift = 9 - table_log;
    let base = ((lut & 0x01FF) >> shift) as usize;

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

    let zero_mask = (1u64 << 0u8) - 1;
    assert_eq!(bit_container & zero_mask, 0);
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

    let accepted = offset.wrapping_sub(1) < max_lookback;
    assert_eq!(accepted, offset >= 1 && offset <= max_lookback);
}

// ============================================================================
// 2. Real `src/shuffle/simd.rs` AVX2 unsafe kernels
// ============================================================================

/// Executes real `shuffle::simd::unshuffle_planes_2_avx2` across 0, 1, and 2 full 32-element
/// AVX2 tiles plus scalar tails (`n_elems <= 68`, `n_elems % 32 <= 4`).
#[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(6)]
fn kani_shuffle_unshuffle_planes_2_avx2() {
    let n_elems: usize = kani::any();
    kani::assume(n_elems <= 68 && (n_elems % 32) <= 4);
    let p0 = [0x11u8; 68];
    let p1 = [0x22u8; 68];
    let mut dst = [0u8; 68 * 2];
    // SAFETY: Under `cfg(kani)`, `crate::simd_intrinsics` executes exact-width 32B memory shims.
    unsafe {
        crate::shuffle::simd::unshuffle_planes_2_avx2(
            &p0[..n_elems],
            &p1[..n_elems],
            &mut dst[..n_elems * 2],
        );
    }
}

/// Executes real `shuffle::simd::unshuffle_planes_4_avx2` across 0, 1, and 2 full 32-element
/// AVX2 tiles plus scalar tails (`n_elems <= 68`, `n_elems % 32 <= 4`).
#[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(6)]
fn kani_shuffle_unshuffle_planes_4_avx2() {
    let n_elems: usize = kani::any();
    kani::assume(n_elems <= 68 && (n_elems % 32) <= 4);
    let p0 = [0x11u8; 68];
    let p1 = [0x22u8; 68];
    let p2 = [0x33u8; 68];
    let p3 = [0x44u8; 68];
    let mut dst = [0u8; 68 * 4];
    // SAFETY: Under `cfg(kani)`, `crate::simd_intrinsics` executes exact-width 32B memory shims.
    unsafe {
        crate::shuffle::simd::unshuffle_planes_4_avx2(
            &p0[..n_elems],
            &p1[..n_elems],
            &p2[..n_elems],
            &p3[..n_elems],
            &mut dst[..n_elems * 4],
        );
    }
}

/// Executes real `shuffle::simd::unshuffle_planes_8_avx2` across 0 and 1 full 32-element
/// AVX2 tile plus scalar tails (`n_elems <= 36`, `n_elems % 32 <= 4`).
#[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_unshuffle_planes_8_avx2() {
    let n_elems: usize = kani::any();
    kani::assume(n_elems <= 36 && (n_elems % 32) <= 4);
    let bufs = [[0x5Au8; 36]; 8];
    let planes: [&[u8]; 8] = core::array::from_fn(|k| &bufs[k][..n_elems]);
    let mut dst = [0u8; 36 * 8];
    // SAFETY: Under `cfg(kani)`, `crate::simd_intrinsics` executes exact-width 32B memory shims.
    unsafe {
        crate::shuffle::simd::unshuffle_planes_8_avx2(planes, &mut dst[..n_elems * 8]);
    }
}

/// Executes real `shuffle::simd::unshuffle_planes_16_avx2` on 1 full 32-element AVX2 tile
/// plus 2-element scalar tail (34 elements = 544 bytes), plus an empty (0-element) check.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(18)]
fn kani_shuffle_unshuffle_planes_16_avx2() {
    let bufs = [[0x5Au8; 34]; 16];
    let mut dst = [0u8; 34 * 16];
    let planes: [&[u8]; 16] = [
        &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &bufs[5], &bufs[6], &bufs[7], &bufs[8],
        &bufs[9], &bufs[10], &bufs[11], &bufs[12], &bufs[13], &bufs[14], &bufs[15],
    ];
    // SAFETY: Under `cfg(kani)`, `crate::simd_intrinsics` executes exact-width 32B memory shims.
    unsafe {
        crate::shuffle::simd::unshuffle_planes_16_avx2(planes, &mut dst);
    }
    let empty: [&[u8]; 16] = [&[]; 16];
    // SAFETY: Empty slices are trivially valid.
    unsafe {
        crate::shuffle::simd::unshuffle_planes_16_avx2(empty, &mut []);
    }
}

/// Executes real `shuffle::simd::transpose_bit_tile32_avx2` with symbolic `n_groups` and `g_start`.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_transpose_bit_tile32_avx2() {
    let n_groups: usize = kani::any();
    kani::assume((32..=36).contains(&n_groups));
    let g_start: usize = kani::any();
    kani::assume(g_start <= n_groups - 32);
    let bufs = [[0xA5u8; 36]; 8];
    let planes: [&[u8]; 8] = core::array::from_fn(|k| &bufs[k][..n_groups]);
    let mut dst = [0u8; 256];
    // SAFETY: `g_start + 32 <= n_groups == planes[b].len()` and `dst` is 256 bytes.
    unsafe {
        crate::shuffle::simd::transpose_bit_tile32_avx2(&planes, g_start, &mut dst);
    }
}

/// Executes real `shuffle::simd::transpose_bit_plane_avx2` on 1 full 32-group AVX2 tile
/// plus 2-group scalar tail (34 groups = 272 bytes), plus an empty (0-group) check.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_transpose_bit_plane_avx2() {
    let bufs = [[0xA5u8; 34]; 8];
    let mut dst = [0u8; 34 * 8];
    let planes: [&[u8]; 8] = [
        &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &bufs[5], &bufs[6], &bufs[7],
    ];
    // SAFETY: Under `cfg(kani)`, `crate::simd_intrinsics` executes exact-width 32B memory shims.
    unsafe {
        crate::shuffle::simd::transpose_bit_plane_avx2(&planes, &mut dst);
    }
    let empty: [&[u8]; 8] = [&[]; 8];
    // SAFETY: Empty slices are trivially valid.
    unsafe {
        crate::shuffle::simd::transpose_bit_plane_avx2(&empty, &mut []);
    }
}

/// Executes real `shuffle::simd::unbitshuffle_tiled_planes_avx2::<2>` on 33 groups
/// (1 full 32-group AVX2 tile + 1-group scalar remainder) and 0 groups.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_unbitshuffle_tiled_planes_2_avx2() {
    let bufs2 = [[0x3Cu8; 33 * 8]; 2];
    let mut dst2 = [0u8; 33 * 8 * 2];
    // SAFETY: Each plane has `8 * 33` bytes and `dst2` has `33 * 8 * 2` bytes.
    unsafe {
        crate::shuffle::simd::unbitshuffle_tiled_planes_avx2::<2>(
            [&bufs2[0], &bufs2[1]],
            &mut dst2,
            33,
        );
        crate::shuffle::simd::unbitshuffle_tiled_planes_avx2::<2>([&[], &[]], &mut [], 0);
    }
}

/// Executes real `shuffle::simd::unbitshuffle_tiled_planes_avx2::<4>` on 33 groups
/// (1 full 32-group AVX2 tile + 1-group scalar remainder).
#[cfg(all(feature = "simd", target_arch = "x86_64", target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_unbitshuffle_tiled_planes_4_avx2() {
    let bufs4 = [[0x3Cu8; 33 * 8]; 4];
    let mut dst4 = [0u8; 33 * 8 * 4];
    // SAFETY: Each plane has `8 * 33` bytes and `dst4` has `33 * 8 * 4` bytes.
    unsafe {
        crate::shuffle::simd::unbitshuffle_tiled_planes_avx2::<4>(
            [&bufs4[0], &bufs4[1], &bufs4[2], &bufs4[3]],
            &mut dst4,
            33,
        );
    }
}

// ============================================================================
// 3. Real `src/zlib/simd.rs` AVX2 + BMI2 unsafe kernels
// ============================================================================

/// Executes real `zlib::simd::adler32_avx2` across `0..=196` bytes (`len % 32 <= 4`),
/// covering the 128-byte 4x-unrolled AVX2 quad loop, the 32-byte AVX2 tail loop, and
/// the `< 32`-byte scalar tail.
#[cfg(all(
    feature = "zlib",
    feature = "simd",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[kani::proof]
#[kani::unwind(6)]
fn kani_zlib_adler32_avx2() {
    let len: usize = kani::any();
    kani::assume(len <= 196 && (len % 32) <= 4);
    let buf = [0x42u8; 196];
    // SAFETY: Under `cfg(kani)`, `crate::simd_intrinsics` executes exact-width 32B memory shims.
    let _sum = unsafe { crate::zlib::simd::adler32_avx2(&buf[..len]) };
}

/// Executes real `zlib::simd::copy_match_avx2` across ALL match-copy branches (`dist == 1`,
/// `2..16` with `step == 16` and `step < 16` including aligned `_mm_load_si128`, `16..32`,
/// and `>= 32`) and full DEFLATE match lengths (`3..=258`) at the exact `FASTLOOP_OUT_MARGIN`
/// worst-case position (after up to 6 literal bytes).
#[cfg(all(
    feature = "zlib",
    feature = "simd",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[kani::proof]
#[kani::unwind(30)]
fn kani_zlib_copy_match_avx2() {
    use crate::zlib::simd::{FASTLOOP_OUT_MARGIN, copy_match_avx2};

    const DST_LEN: usize = FASTLOOP_OUT_MARGIN + 64;
    let mut dst = [0x55u8; DST_LEN];

    let out_pos: usize = kani::any();
    // Worst-case `out_ptr` in `decode_huffman_fastloop_avx2_bmi2` after up to 6 literal bytes:
    // `out_pos <= DST_LEN - FASTLOOP_OUT_MARGIN + 6`, so `>= FASTLOOP_OUT_MARGIN - 6` bytes remain.
    kani::assume(out_pos >= 1 && out_pos <= DST_LEN - FASTLOOP_OUT_MARGIN + 6);

    let dist: usize = kani::any();
    kani::assume(dist >= 1 && dist <= out_pos);

    let length: usize = kani::any();
    kani::assume((3..=258).contains(&length));

    // SAFETY: `1 <= dist <= out_pos`, `dst` is initialized, and `DST_LEN - out_pos >= FASTLOOP_OUT_MARGIN - 6`.
    let end_ptr = unsafe { copy_match_avx2(dst.as_mut_ptr().add(out_pos), dist, length) };
    // SAFETY: `end_ptr` is within `dst`.
    let end_pos = unsafe { end_ptr.offset_from(dst.as_ptr()) } as usize;
    assert_eq!(end_pos, out_pos + length);
    assert!(end_pos <= DST_LEN);
}

#[cfg(all(feature = "zlib", feature = "simd"))]
const ZLIB_KANI_LL_TABLE: [u32; crate::zlib::LITLEN_TABLE_SIZE] = {
    use crate::zlib::{
        HUFFDEC_EXCEPTIONAL, HUFFDEC_LITERAL, HUFFDEC_SUBTABLE_POINTER, LITLEN_TABLE_SIZE,
        LITLEN_TABLEBITS,
    };
    let lit_a = HUFFDEC_LITERAL | (1u32 << 24) | ((b'A' as u32) << 8) | 4;
    let lit_z = HUFFDEC_LITERAL | (1u32 << 24) | ((b'Z' as u32) << 8) | 2;
    let dbl_ab = HUFFDEC_LITERAL | (2u32 << 24) | ((b'B' as u32) << 16) | ((b'A' as u32) << 8) | 8;
    let eob4 = HUFFDEC_EXCEPTIONAL | 4;
    let eob2 = HUFFDEC_EXCEPTIONAL | 2;
    // Match length 3 (base=3, extra_mask=0, cw=4, total=4)
    let m_len3 = (4u32 << 25) | (3u32 << 16) | 4;
    // Match length 35..=42 (base=35, extra_mask=7, cw=4, total=7)
    let m_len35 = (4u32 << 25) | (35u32 << 16) | (7u32 << 8) | 7;
    let sub_base = 1usize << LITLEN_TABLEBITS;
    let sub_ptr = HUFFDEC_EXCEPTIONAL
        | HUFFDEC_SUBTABLE_POINTER
        | ((sub_base as u32) << 16)
        | (2u32 << 8)
        | (LITLEN_TABLEBITS as u32);

    let mut t = [lit_a; LITLEN_TABLE_SIZE];
    t[0] = eob4;
    t[1] = dbl_ab;
    t[2] = m_len3;
    t[3] = m_len35;
    t[4] = sub_ptr;
    t[sub_base] = lit_z;
    t[sub_base + 1] = eob2;
    t[sub_base + 2] = (2u32 << 25) | (4u32 << 16) | 2;
    t[sub_base + 3] = lit_z;
    t
};

#[cfg(all(feature = "zlib", feature = "simd"))]
const ZLIB_KANI_OFF_TABLE: [u32; crate::zlib::OFFSET_TABLE_SIZE] = {
    use crate::zlib::{OFFSET_SUBTABLE_POINTER, OFFSET_TABLE_SIZE, OFFSET_TABLEBITS};
    // dist = 1 (base=1, extra=0, cw=4, total=4)
    let d1 = (1u32 << 16) | (4u32 << 8) | 4;
    // dist = 3 (vpshufb step < 16)
    let d3 = (3u32 << 16) | (4u32 << 8) | 4;
    // dist = 4 (vpshufb step == 16)
    let d4 = (4u32 << 16) | (4u32 << 8) | 4;
    // dist = 17..=24 (16..32 branch)
    let d17 = (17u32 << 16) | (3u32 << 12) | (4u32 << 8) | 7;
    let osub_base = 1usize << OFFSET_TABLEBITS;
    let osub_ptr = OFFSET_SUBTABLE_POINTER
        | ((osub_base as u32) << 16)
        | (1u32 << 8)
        | (OFFSET_TABLEBITS as u32);

    let mut t = [d1; OFFSET_TABLE_SIZE];
    t[1] = d3;
    t[2] = d4;
    t[3] = d17;
    t[4] = osub_ptr;
    t[osub_base] = (1u32 << 16) | (1u32 << 8) | 1;
    t[osub_base + 1] = (2u32 << 16) | (1u32 << 8) | 1;
    t
};

/// Executes real `zlib::simd::decode_huffman_fastloop_avx2_bmi2::<true>` and `::<false>` on
/// a symbolic input bitstream with valid Huffman tables exercising single literals, double
/// literals, EOB, length+distance matches, subtable pointers, and BMI2 `_bzhi_u64` refills.
#[cfg(all(
    feature = "zlib",
    feature = "simd",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[kani::proof]
#[kani::unwind(8)]
fn kani_zlib_decode_huffman_fastloop_avx2_bmi2() {
    use crate::zlib::simd::{FASTLOOP_OUT_MARGIN, decode_huffman_fastloop_avx2_bmi2};

    // `src.len() == 40`: `in_fast_limit == 8`, so after the initial 7-byte refill (`in_ptr == 7`),
    // `in_ptr < in_fast_limit` is true and the fastloop body executes on every symbolic trace.
    let src: [u8; 40] = kani::any();
    let mut dst = [0u8; FASTLOOP_OUT_MARGIN + 20];

    let mut in_pos: usize = 0;
    let mut bitbuf: u64 = 0;
    let mut bits: u32 = 0;
    let mut out_pos: usize = 4; // Pre-seed 4 bytes so small distances are valid immediately.

    let use_double: bool = kani::any();
    // SAFETY: Tables are valid, `in_pos <= src.len()`, `out_pos <= dst.len()`.
    let res = unsafe {
        if use_double {
            decode_huffman_fastloop_avx2_bmi2::<true>(
                &src,
                &mut in_pos,
                &mut bitbuf,
                &mut bits,
                &mut dst,
                &mut out_pos,
                &ZLIB_KANI_LL_TABLE,
                &ZLIB_KANI_OFF_TABLE,
                32768,
            )
        } else {
            decode_huffman_fastloop_avx2_bmi2::<false>(
                &src,
                &mut in_pos,
                &mut bitbuf,
                &mut bits,
                &mut dst,
                &mut out_pos,
                &ZLIB_KANI_LL_TABLE,
                &ZLIB_KANI_OFF_TABLE,
                32768,
            )
        }
    };
    if let Ok(hit_eob) = res {
        assert!(in_pos <= src.len());
        assert!(out_pos <= dst.len());
        assert!(bits <= 63);
        if !hit_eob {
            assert!(out_pos > 4);
        }
    }
    kani::cover!(res == Ok(true), "avx2 fastloop reaches EOB");
    kani::cover!(
        res == Ok(false) && out_pos > 4,
        "avx2 fastloop decodes bytes"
    );
    kani::cover!(res.is_err(), "avx2 fastloop rejects invalid distance");
}

// ============================================================================
// 4. Real `src/zstd/simd.rs` AVX2 + BMI1 + BMI2 unsafe kernels
// ============================================================================

/// Executes real `zstd::simd::copy_literals_long_avx2` across `rem` in `1..=128` on
/// exact `rem.div_ceil(32) * 32` buffers (proving exact 32-byte wild slack sufficiency).
#[cfg(all(
    feature = "zstd",
    feature = "simd",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[kani::proof]
#[kani::unwind(6)]
fn kani_zstd_copy_literals_long_avx2() {
    let rem: usize = kani::any();
    kani::assume((1..=128).contains(&rem));
    // Use exact `rem.div_ceil(32) * 32`-byte backing allocations so Kani checks the true boundary.
    if rem <= 32 {
        let src = [0x77u8; 32];
        let mut dst = [0u8; 32];
        // SAFETY: Both buffers have exactly 32 non-overlapping bytes (`rem <= 32`).
        unsafe {
            crate::zstd::simd::copy_literals_long_avx2(src.as_ptr(), dst.as_mut_ptr(), rem);
        }
    } else if rem <= 64 {
        let src = [0x77u8; 64];
        let mut dst = [0u8; 64];
        // SAFETY: Both buffers have exactly 64 non-overlapping bytes (`rem <= 64`).
        unsafe {
            crate::zstd::simd::copy_literals_long_avx2(src.as_ptr(), dst.as_mut_ptr(), rem);
        }
    } else if rem <= 96 {
        let src = [0x77u8; 96];
        let mut dst = [0u8; 96];
        // SAFETY: Both buffers have exactly 96 non-overlapping bytes (`rem <= 96`).
        unsafe {
            crate::zstd::simd::copy_literals_long_avx2(src.as_ptr(), dst.as_mut_ptr(), rem);
        }
    } else {
        let src = [0x77u8; 128];
        let mut dst = [0u8; 128];
        // SAFETY: Both buffers have exactly 128 non-overlapping bytes (`rem <= 128`).
        unsafe {
            crate::zstd::simd::copy_literals_long_avx2(src.as_ptr(), dst.as_mut_ptr(), rem);
        }
    }
}

#[cfg(all(feature = "zstd", feature = "simd"))]
const ZSTD_KANI_LL_TABLE: [crate::zstd::SeqFseEntry; 1 << crate::zstd::LL_MAX_LOG] = {
    use crate::zstd::{LL_MAX_LOG, SeqFseEntry};
    let d = SeqFseEntry {
        base_value: 0,
        next_state: 0,
        nb_add_bits: 0,
        nb_bits: 2,
    };
    let mut t = [d; 1 << LL_MAX_LOG];
    // State 0: lit_len = 0
    t[0] = SeqFseEntry {
        base_value: 0,
        next_state: 0,
        nb_add_bits: 0,
        nb_bits: 2,
    };
    // State 1: lit_len in 1..=16 (hits 16B literal copy)
    t[1] = SeqFseEntry {
        base_value: 1,
        next_state: 0,
        nb_add_bits: 4,
        nb_bits: 2,
    };
    // State 2: lit_len in 17..=48 (hits >32B `copy_literals_long_avx2`)
    t[2] = SeqFseEntry {
        base_value: 17,
        next_state: 0,
        nb_add_bits: 5,
        nb_bits: 2,
    };
    // State 3: lit_len in 0..=3
    t[3] = SeqFseEntry {
        base_value: 0,
        next_state: 0,
        nb_add_bits: 2,
        nb_bits: 2,
    };
    t
};

#[cfg(all(feature = "zstd", feature = "simd"))]
const ZSTD_KANI_OF_TABLE: [crate::zstd::SeqFseEntry; 1 << crate::zstd::OF_MAX_LOG] = {
    use crate::zstd::{OF_MAX_LOG, SeqFseEntry};
    let d = SeqFseEntry {
        base_value: 1,
        next_state: 0,
        nb_add_bits: 0,
        nb_bits: 2,
    };
    let mut t = [d; 1 << OF_MAX_LOG];
    // State 0: repcode 1 (`offset_value = 1`)
    t[0] = SeqFseEntry {
        base_value: 1,
        next_state: 0,
        nb_add_bits: 0,
        nb_bits: 2,
    };
    // State 1: repcode 2..=3 (`offset_value = 2..=3`)
    t[1] = SeqFseEntry {
        base_value: 2,
        next_state: 0,
        nb_add_bits: 1,
        nb_bits: 2,
    };
    // State 2: `offset_value = 19..=26` -> `offset = 16..=23` (hits `16..32`)
    t[2] = SeqFseEntry {
        base_value: 19,
        next_state: 0,
        nb_add_bits: 3,
        nb_bits: 2,
    };
    // State 3: `offset_value = 35..=42` -> `offset = 32..=39` (hits `>= 32`)
    t[3] = SeqFseEntry {
        base_value: 35,
        next_state: 0,
        nb_add_bits: 3,
        nb_bits: 2,
    };
    t
};

#[cfg(all(feature = "zstd", feature = "simd"))]
const ZSTD_KANI_ML_TABLE: [crate::zstd::SeqFseEntry; 1 << crate::zstd::ML_MAX_LOG] = {
    use crate::zstd::{ML_MAX_LOG, SeqFseEntry};
    let d = SeqFseEntry {
        base_value: 3,
        next_state: 0,
        nb_add_bits: 0,
        nb_bits: 2,
    };
    let mut t = [d; 1 << ML_MAX_LOG];
    // State 0: match_len in 3..=6
    t[0] = SeqFseEntry {
        base_value: 3,
        next_state: 0,
        nb_add_bits: 2,
        nb_bits: 2,
    };
    // State 1: match_len in 33..=40 (hits >32 loop)
    t[1] = SeqFseEntry {
        base_value: 33,
        next_state: 0,
        nb_add_bits: 3,
        nb_bits: 2,
    };
    // State 2: match_len in 65..=68 (hits >64 loop; fits in unwind(7) for step >= 15)
    t[2] = SeqFseEntry {
        base_value: 65,
        next_state: 0,
        nb_add_bits: 2,
        nb_bits: 2,
    };
    // State 3: match_len = 3
    t[3] = SeqFseEntry {
        base_value: 3,
        next_state: 0,
        nb_add_bits: 0,
        nb_bits: 2,
    };
    t
};

#[cfg(all(feature = "zstd", feature = "simd"))]
const ZSTD_KANI_LONG_LL_TABLE: [crate::zstd::SeqFseEntry; 1 << crate::zstd::LL_MAX_LOG] = {
    use crate::zstd::{LL_MAX_LOG, SeqFseEntry};
    // `nb_add_bits = 6` -> `lit_len` in `0..=63`; combined with ML (6) + OF (20) = 32 > 31.
    [SeqFseEntry {
        base_value: 0,
        next_state: 0,
        nb_add_bits: 6,
        nb_bits: 2,
    }; 1 << LL_MAX_LOG]
};

#[cfg(all(feature = "zstd", feature = "simd"))]
const ZSTD_KANI_LONG_OF_TABLE: [crate::zstd::SeqFseEntry; 1 << crate::zstd::OF_MAX_LOG] = {
    use crate::zstd::{OF_MAX_LOG, SeqFseEntry};
    // `nb_add_bits = 20` -> `offset_value` in `1..=1_048_576`; triggers `total_add > 31` long-bit path.
    [SeqFseEntry {
        base_value: 1,
        next_state: 0,
        nb_add_bits: 20,
        nb_bits: 2,
    }; 1 << OF_MAX_LOG]
};

#[cfg(all(feature = "zstd", feature = "simd"))]
const ZSTD_KANI_LONG_ML_TABLE: [crate::zstd::SeqFseEntry; 1 << crate::zstd::ML_MAX_LOG] = {
    use crate::zstd::{ML_MAX_LOG, SeqFseEntry};
    // `nb_add_bits = 6` -> `match_len` in `3..=66`.
    [SeqFseEntry {
        base_value: 3,
        next_state: 0,
        nb_add_bits: 6,
        nb_bits: 2,
    }; 1 << ML_MAX_LOG]
};

/// Constant 1-symbol Huffman tables covering boundary `nb_bits` (`1`, `6`, `11`).
/// Selecting among constant tables avoids a 2048-way symbolic array mux per lookup in CBMC
/// while still verifying all 3 widths across multiple batch iterations.
#[cfg(all(feature = "zstd", feature = "simd"))]
const HUF_KANI_X1_T1: [u16; crate::zstd::HUF_TABLE_SIZE] =
    [(0x41u16 << 8) | 1; crate::zstd::HUF_TABLE_SIZE];
#[cfg(all(feature = "zstd", feature = "simd"))]
const HUF_KANI_X1_T6: [u16; crate::zstd::HUF_TABLE_SIZE] =
    [(0x42u16 << 8) | 6; crate::zstd::HUF_TABLE_SIZE];
#[cfg(all(feature = "zstd", feature = "simd"))]
const HUF_KANI_X1_T11: [u16; crate::zstd::HUF_TABLE_SIZE] =
    [(0x43u16 << 8) | 11; crate::zstd::HUF_TABLE_SIZE];

/// Constant 2-symbol Huffman tables covering boundary `(count, nb_bits)` pairs:
/// `(1, 1)`, `(1, 11)`, `(2, 2)`, and `(2, 11)`.
#[cfg(all(feature = "zstd", feature = "simd"))]
const HUF_KANI_X2_C1_B1: [u32; crate::zstd::HUF_TABLE_SIZE] =
    [(1u32 << 24) | (0x42u32 << 8) | 1; crate::zstd::HUF_TABLE_SIZE];
#[cfg(all(feature = "zstd", feature = "simd"))]
const HUF_KANI_X2_C1_B11: [u32; crate::zstd::HUF_TABLE_SIZE] =
    [(1u32 << 24) | (0x42u32 << 8) | 11; crate::zstd::HUF_TABLE_SIZE];
#[cfg(all(feature = "zstd", feature = "simd"))]
const HUF_KANI_X2_C2_B2: [u32; crate::zstd::HUF_TABLE_SIZE] =
    [(2u32 << 24) | (0x43u32 << 16) | (0x42u32 << 8) | 2; crate::zstd::HUF_TABLE_SIZE];
#[cfg(all(feature = "zstd", feature = "simd"))]
const HUF_KANI_X2_C2_B11: [u32; crate::zstd::HUF_TABLE_SIZE] =
    [(2u32 << 24) | (0x43u32 << 16) | (0x42u32 << 8) | 11; crate::zstd::HUF_TABLE_SIZE];

/// Executes real `zstd::simd::execute_sequences_avx2::<true, false>` (`HAS_LIT_SLACK = true`)
/// across 2 consecutive sequences (so iteration 0's FSE transitions index iteration 1's tables),
/// nonzero backward reload displacement (`br_bits <= 15`), and reachable tail fallback.
#[cfg(all(
    feature = "zstd",
    feature = "simd",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[kani::proof]
#[kani::unwind(12)]
fn kani_zstd_execute_sequences_avx2_with_slack() {
    use crate::zstd::LITERALS_SLACK;
    use crate::zstd::simd::{SeqFastState, execute_sequences_avx2};

    let bitstream: [u8; 24] = kani::any();
    let lits_len: usize = 64;
    let lits = [0x33u8; 64 + LITERALS_SLACK];
    let mut dst = [0x11u8; 224];
    let block_limit = dst.len();
    let dst_fast_limit = block_limit - 64;

    let ll_state: usize = kani::any();
    let of_state: usize = kani::any();
    let ml_state: usize = kani::any();
    kani::assume(ll_state < 4 && of_state < 4 && ml_state < 4);

    let br_bits: u32 = kani::any();
    kani::assume(br_bits <= 15);

    let mut state = SeqFastState {
        seq_idx: 0,
        br_ptr: 16,
        br_container: u64::from_le_bytes(bitstream[16..24].try_into().unwrap()),
        br_bits,
        lit_pos: 0,
        out_pos: 40, // Pre-seed 40 bytes so offsets up to 40 are valid immediately.
        rep0: 1,     // Hits `offset == 1`
        rep1: 3,     // Hits `2..16` with `step == 15 < 16`
        rep2: 4,     // Hits `2..16` with `step == 16`
        ll_state,
        of_state,
        ml_state,
    };

    // SAFETY: All table, pointer, slack, and limit preconditions hold.
    let res = unsafe {
        execute_sequences_avx2::<true, false>(
            &bitstream,
            2,
            &lits,
            lits_len,
            &mut dst,
            block_limit,
            dst_fast_limit,
            256,
            &ZSTD_KANI_LL_TABLE,
            &ZSTD_KANI_OF_TABLE,
            &ZSTD_KANI_ML_TABLE,
            &mut state,
        )
    };
    if res.is_ok() {
        assert!(state.lit_pos <= lits_len);
        assert!(state.out_pos <= block_limit);
    }
    kani::cover!(
        res.is_ok() && state.seq_idx == 2,
        "avx2 executes 2 consecutive sequences"
    );
    kani::cover!(
        res.is_ok() && state.out_pos > dst_fast_limit,
        "avx2 reaches tail fallback"
    );
}

/// Executes real `zstd::simd::execute_sequences_avx2::<false, true>` (`HAS_LIT_SLACK = false`,
/// `CHECK_WINDOW = true`) across 2 consecutive sequences on an exact-sized literals buffer
/// (zero slack), nonzero backward reload displacement, and symbolic `max_offset`.
#[cfg(all(
    feature = "zstd",
    feature = "simd",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[kani::proof]
#[kani::unwind(12)]
fn kani_zstd_execute_sequences_avx2_no_slack_window() {
    use crate::zstd::simd::{SeqFastState, execute_sequences_avx2};

    let bitstream: [u8; 24] = kani::any();
    let lits_len: usize = kani::any();
    kani::assume(lits_len <= 64);
    let lits_buf = [0x33u8; 64];
    let lits = &lits_buf[..lits_len];

    let mut dst = [0x11u8; 224];
    let block_limit = dst.len();
    let dst_fast_limit = block_limit - 64;
    let max_offset: usize = kani::any();
    kani::assume((1..=64).contains(&max_offset));

    let ll_state: usize = kani::any();
    let of_state: usize = kani::any();
    let ml_state: usize = kani::any();
    kani::assume(ll_state < 4 && of_state < 4 && ml_state < 4);

    let br_bits: u32 = kani::any();
    kani::assume(br_bits <= 15);

    let mut state = SeqFastState {
        seq_idx: 0,
        br_ptr: 16,
        br_container: u64::from_le_bytes(bitstream[16..24].try_into().unwrap()),
        br_bits,
        lit_pos: 0,
        out_pos: 40,
        rep0: 1,
        rep1: 3,
        rep2: 4,
        ll_state,
        of_state,
        ml_state,
    };

    // SAFETY: All table, pointer, and limit preconditions hold (zero literal slack).
    let res = unsafe {
        execute_sequences_avx2::<false, true>(
            &bitstream,
            2,
            lits,
            lits_len,
            &mut dst,
            block_limit,
            dst_fast_limit,
            max_offset,
            &ZSTD_KANI_LL_TABLE,
            &ZSTD_KANI_OF_TABLE,
            &ZSTD_KANI_ML_TABLE,
            &mut state,
        )
    };
    if res.is_ok() {
        assert!(state.lit_pos <= lits_len);
        assert!(state.out_pos <= block_limit);
    }
    kani::cover!(
        res.is_ok() && state.seq_idx == 2,
        "avx2 no-slack executes 2 sequences"
    );
}

/// Executes the `total_add > 31` (`decode_seq_long_bits`) branch of `execute_sequences_avx2`.
#[cfg(all(
    feature = "zstd",
    feature = "simd",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[kani::proof]
#[kani::unwind(12)]
fn kani_zstd_execute_sequences_avx2_long_bits() {
    use crate::zstd::LITERALS_SLACK;
    use crate::zstd::simd::{SeqFastState, execute_sequences_avx2};

    let bitstream: [u8; 24] = kani::any();
    let lits_len: usize = 64;
    let lits = [0x33u8; 64 + LITERALS_SLACK];
    let mut dst = [0x11u8; 224];
    let block_limit = dst.len();
    let dst_fast_limit = block_limit - 64;

    let br_bits: u32 = kani::any();
    kani::assume(br_bits <= 15);

    let mut state = SeqFastState {
        seq_idx: 0,
        br_ptr: 16,
        br_container: u64::from_le_bytes(bitstream[16..24].try_into().unwrap()),
        br_bits,
        lit_pos: 0,
        out_pos: 40,
        rep0: 1,
        rep1: 3,
        rep2: 4,
        ll_state: 0,
        of_state: 0,
        ml_state: 0,
    };

    // SAFETY: All table, pointer, slack, and limit preconditions hold.
    let res = unsafe {
        execute_sequences_avx2::<true, false>(
            &bitstream,
            2,
            &lits,
            lits_len,
            &mut dst,
            block_limit,
            dst_fast_limit,
            256,
            &ZSTD_KANI_LONG_LL_TABLE,
            &ZSTD_KANI_LONG_OF_TABLE,
            &ZSTD_KANI_LONG_ML_TABLE,
            &mut state,
        )
    };
    if res.is_ok() {
        assert!(state.lit_pos <= lits_len);
        assert!(state.out_pos <= block_limit);
    }
    kani::cover!(
        res.is_ok() && state.seq_idx >= 1,
        "avx2 long-bits path succeeds"
    );
}

/// Executes real `zstd::simd::huf_decode_4streams_x1_avx2` on 4 input streams,
/// symbolic initial bit offsets (`0..=8`), mixed `nb_bits` (`1`, `6`, `11`), and
/// symbolic `dst` length (`20..=40`) entering up to 2 batch iterations.
#[cfg(all(
    feature = "zstd",
    feature = "simd",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[kani::proof]
#[kani::unwind(4)]
fn kani_zstd_huf_decode_4streams_x1_avx2() {
    use crate::zstd::simd::huf_decode_4streams_x1_avx2;

    let kind: u8 = kani::any();
    kani::assume(kind < 3);
    let table = match kind {
        0 => &HUF_KANI_X1_T1,
        1 => &HUF_KANI_X1_T6,
        _ => &HUF_KANI_X1_T11,
    };

    let in0 = [0xA5u8; 24];
    let in1 = [0x5Au8; 24];
    let in2 = [0x3Cu8; 24];
    let in3 = [0xC3u8; 24];

    let mut b0_ptr: usize = 16;
    let mut b1_ptr: usize = 16;
    let mut b2_ptr: usize = 16;
    let mut b3_ptr: usize = 16;
    let mut b0_c: u64 = 0;
    let mut b1_c: u64 = 0;
    let mut b2_c: u64 = 0;
    let mut b3_c: u64 = 0;
    let mut b0_bits: u32 = kani::any();
    let mut b1_bits: u32 = kani::any();
    let mut b2_bits: u32 = kani::any();
    let mut b3_bits: u32 = kani::any();
    kani::assume(b0_bits <= 8 && b1_bits <= 8 && b2_bits <= 8 && b3_bits <= 8);

    let dst_len: usize = kani::any();
    kani::assume((20..=40).contains(&dst_len));
    let part = dst_len.div_ceil(4);
    let mut dst_buf = [0u8; 40];

    // SAFETY: Each `in_k.len() == 24 >= 8`, `b_k_ptr == 16 <= 24 - 8`, `b_k_bits <= 8`,
    // `part == dst_len.div_ceil(4)`, `3 * part <= dst_len`, and all table entries have `nb_bits in 1..=11`.
    let written = unsafe {
        huf_decode_4streams_x1_avx2(
            &in0,
            &in1,
            &in2,
            &in3,
            &mut b0_ptr,
            &mut b0_c,
            &mut b0_bits,
            &mut b1_ptr,
            &mut b1_c,
            &mut b1_bits,
            &mut b2_ptr,
            &mut b2_c,
            &mut b2_bits,
            &mut b3_ptr,
            &mut b3_c,
            &mut b3_bits,
            &mut dst_buf[..dst_len],
            part,
            table,
        )
    };
    assert!(written <= dst_len - 3 * part);
    if dst_len - 3 * part >= 5 {
        assert!(written >= 5);
    }
    assert!(b0_ptr <= in0.len() - 8);
    assert!(b1_ptr <= in1.len() - 8);
    assert!(b2_ptr <= in2.len() - 8);
    assert!(b3_ptr <= in3.len() - 8);
    kani::cover!(written >= 10, "avx2 x1 runs 2 batch iterations");
}

/// Executes real `zstd::simd::huf_decode_4streams_x2_avx2` on 4 input streams,
/// symbolic initial bit offsets (`0..=8`), mixed `(count, nb_bits)` entries, and
/// symbolic `dst` length (`44..=64`) entering the X2 fastloop.
#[cfg(all(
    feature = "zstd",
    feature = "simd",
    target_arch = "x86_64",
    target_pointer_width = "64"
))]
#[kani::proof]
#[kani::unwind(4)]
fn kani_zstd_huf_decode_4streams_x2_avx2() {
    use crate::zstd::simd::huf_decode_4streams_x2_avx2;

    let kind: u8 = kani::any();
    kani::assume(kind < 4);
    let x2_table = match kind {
        0 => &HUF_KANI_X2_C1_B1,
        1 => &HUF_KANI_X2_C1_B11,
        2 => &HUF_KANI_X2_C2_B2,
        _ => &HUF_KANI_X2_C2_B11,
    };

    let in0 = [0xA5u8; 24];
    let in1 = [0x5Au8; 24];
    let in2 = [0x3Cu8; 24];
    let in3 = [0xC3u8; 24];

    let mut b0_ptr: usize = 16;
    let mut b1_ptr: usize = 16;
    let mut b2_ptr: usize = 16;
    let mut b3_ptr: usize = 16;
    let mut b0_c: u64 = 0;
    let mut b1_c: u64 = 0;
    let mut b2_c: u64 = 0;
    let mut b3_c: u64 = 0;
    let mut b0_bits: u32 = kani::any();
    let mut b1_bits: u32 = kani::any();
    let mut b2_bits: u32 = kani::any();
    let mut b3_bits: u32 = kani::any();
    kani::assume(b0_bits <= 8 && b1_bits <= 8 && b2_bits <= 8 && b3_bits <= 8);

    let dst_len: usize = kani::any();
    kani::assume((44..=64).contains(&dst_len));
    let part = dst_len.div_ceil(4);
    let mut dst_buf = [0u8; 64];

    // SAFETY: Each `in_k.len() == 24 >= 8`, `b_k_ptr == 16 <= 24 - 8`, `b_k_bits <= 8`,
    // `part == dst_len.div_ceil(4)`, `3 * part <= dst_len`, and all entries have `count in 1..=2`, `nb_bits in 1..=11`.
    let written = unsafe {
        huf_decode_4streams_x2_avx2(
            &in0,
            &in1,
            &in2,
            &in3,
            &mut b0_ptr,
            &mut b0_c,
            &mut b0_bits,
            &mut b1_ptr,
            &mut b1_c,
            &mut b1_bits,
            &mut b2_ptr,
            &mut b2_c,
            &mut b2_bits,
            &mut b3_ptr,
            &mut b3_c,
            &mut b3_bits,
            &mut dst_buf[..dst_len],
            part,
            x2_table,
        )
    };
    assert!(written[0] <= part);
    assert!(written[1] <= part);
    assert!(written[2] <= part);
    assert!(written[3] <= dst_len - 3 * part);
    if dst_len - 3 * part >= 11 {
        assert!(written[0] > 0 && written[1] > 0 && written[2] > 0 && written[3] > 0);
    }
    assert!(b0_ptr <= in0.len() - 8);
    assert!(b1_ptr <= in1.len() - 8);
    assert!(b2_ptr <= in2.len() - 8);
    assert!(b3_ptr <= in3.len() - 8);
}

// ============================================================================
// 5. Real ARM64 NEON unsafe kernels (`shuffle::simd_neon`, `zlib::simd_neon`,
//    `zstd::simd_neon`) via exact-width `simd_intrinsics::neon` CBMC shims
// ============================================================================

/// Executes real `shuffle::simd_neon::unshuffle_planes_2_neon` across 0, 1, and 2 full
/// 16-element NEON tiles plus scalar tails (`n_elems <= 36`, `n_elems % 16 <= 4`).
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(6)]
fn kani_shuffle_unshuffle_planes_2_neon() {
    let n_elems: usize = kani::any();
    kani::assume(n_elems <= 36 && (n_elems % 16) <= 4);
    let p0 = [0x11u8; 36];
    let p1 = [0x22u8; 36];
    let mut dst = [0u8; 36 * 2];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B memory shims.
    unsafe {
        crate::shuffle::simd_neon::unshuffle_planes_2_neon(
            &p0[..n_elems],
            &p1[..n_elems],
            &mut dst[..n_elems * 2],
        );
    }
}

/// Executes real `shuffle::simd_neon::unshuffle_planes_4_neon` across 0, 1, and 2 full
/// 16-element NEON tiles plus scalar tails (`n_elems <= 36`, `n_elems % 16 <= 4`).
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(6)]
fn kani_shuffle_unshuffle_planes_4_neon() {
    let n_elems: usize = kani::any();
    kani::assume(n_elems <= 36 && (n_elems % 16) <= 4);
    let p0 = [0x11u8; 36];
    let p1 = [0x22u8; 36];
    let p2 = [0x33u8; 36];
    let p3 = [0x44u8; 36];
    let mut dst = [0u8; 36 * 4];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B memory shims.
    unsafe {
        crate::shuffle::simd_neon::unshuffle_planes_4_neon(
            &p0[..n_elems],
            &p1[..n_elems],
            &p2[..n_elems],
            &p3[..n_elems],
            &mut dst[..n_elems * 4],
        );
    }
}

/// Executes real `shuffle::simd_neon::unshuffle_planes_8_neon` across 0 and 1 full 16-element
/// NEON tile plus scalar tails (`n_elems <= 20`, `n_elems % 16 <= 4`).
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_unshuffle_planes_8_neon() {
    let n_elems: usize = kani::any();
    kani::assume(n_elems <= 20 && (n_elems % 16) <= 4);
    let bufs = [[0x5Au8; 20]; 8];
    let planes: [&[u8]; 8] = core::array::from_fn(|k| &bufs[k][..n_elems]);
    let mut dst = [0u8; 20 * 8];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B memory shims.
    unsafe {
        crate::shuffle::simd_neon::unshuffle_planes_8_neon(planes, &mut dst[..n_elems * 8]);
    }
}

/// Executes real `shuffle::simd_neon::unshuffle_planes_16_neon` on 1 full 16-element NEON tile
/// plus 2-element scalar tail (18 elements = 288 bytes), plus an empty (0-element) check.
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(18)]
fn kani_shuffle_unshuffle_planes_16_neon() {
    let bufs = [[0x5Au8; 18]; 16];
    let mut dst = [0u8; 18 * 16];
    let planes: [&[u8]; 16] = [
        &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &bufs[5], &bufs[6], &bufs[7], &bufs[8],
        &bufs[9], &bufs[10], &bufs[11], &bufs[12], &bufs[13], &bufs[14], &bufs[15],
    ];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B memory shims.
    unsafe {
        crate::shuffle::simd_neon::unshuffle_planes_16_neon(planes, &mut dst);
    }
    let empty: [&[u8]; 16] = [&[]; 16];
    // SAFETY: Empty slices are trivially valid.
    unsafe {
        crate::shuffle::simd_neon::unshuffle_planes_16_neon(empty, &mut []);
    }
}

/// Executes real `shuffle::simd_neon::transpose_bit_tile16_neon` with symbolic `n_groups` and `g_start`.
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_transpose_bit_tile16_neon() {
    let n_groups: usize = kani::any();
    kani::assume((16..=20).contains(&n_groups));
    let g_start: usize = kani::any();
    kani::assume(g_start <= n_groups - 16);
    let bufs = [[0xA5u8; 20]; 8];
    let planes: [&[u8]; 8] = core::array::from_fn(|k| &bufs[k][..n_groups]);
    let mut dst = [0u8; 128];
    // SAFETY: `g_start + 16 <= n_groups == planes[b].len()` and `dst` is 128 bytes.
    unsafe {
        crate::shuffle::simd_neon::transpose_bit_tile16_neon(&planes, g_start, &mut dst);
    }
}

/// Executes real `shuffle::simd_neon::transpose_bit_plane_neon` on 1 full 16-group NEON tile
/// plus 2-group scalar tail (18 groups = 144 bytes), plus an empty (0-group) check.
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_transpose_bit_plane_neon() {
    let bufs = [[0xA5u8; 18]; 8];
    let mut dst = [0u8; 18 * 8];
    let planes: [&[u8]; 8] = [
        &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &bufs[5], &bufs[6], &bufs[7],
    ];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B memory shims.
    unsafe {
        crate::shuffle::simd_neon::transpose_bit_plane_neon(&planes, &mut dst);
    }
    let empty: [&[u8]; 8] = [&[]; 8];
    // SAFETY: Empty slices are trivially valid.
    unsafe {
        crate::shuffle::simd_neon::transpose_bit_plane_neon(&empty, &mut []);
    }
}

/// Executes real `shuffle::simd_neon::unbitshuffle_tiled_planes_neon::<2>` on 17 groups
/// (1 full 16-group NEON tile + 1-group scalar remainder) and 0 groups.
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_unbitshuffle_tiled_planes_2_neon() {
    let bufs2 = [[0x3Cu8; 17 * 8]; 2];
    let mut dst2 = [0u8; 17 * 8 * 2];
    // SAFETY: Each plane has `8 * 17` bytes and `dst2` has `17 * 8 * 2` bytes.
    unsafe {
        crate::shuffle::simd_neon::unbitshuffle_tiled_planes_neon::<2>(
            [&bufs2[0], &bufs2[1]],
            &mut dst2,
            17,
        );
        crate::shuffle::simd_neon::unbitshuffle_tiled_planes_neon::<2>([&[], &[]], &mut [], 0);
    }
}

/// Executes real `shuffle::simd_neon::unbitshuffle_tiled_planes_neon::<4>` on 17 groups
/// (1 full 16-group NEON tile + 1-group scalar remainder).
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_unbitshuffle_tiled_planes_4_neon() {
    let bufs4 = [[0x3Cu8; 17 * 8]; 4];
    let mut dst4 = [0u8; 17 * 8 * 4];
    // SAFETY: Each plane has `8 * 17` bytes and `dst4` has `17 * 8 * 4` bytes.
    unsafe {
        crate::shuffle::simd_neon::unbitshuffle_tiled_planes_neon::<4>(
            [&bufs4[0], &bufs4[1], &bufs4[2], &bufs4[3]],
            &mut dst4,
            17,
        );
    }
}

/// Executes real `zlib::simd_neon::adler32_neon` across `0..=100` bytes (`len % 16 <= 4`),
/// covering the 16-byte partial first row, 32-byte column accumulation,
/// weighted reduction, and scalar tail.
#[cfg(all(feature = "zlib", feature = "simd"))]
#[kani::proof]
#[kani::unwind(6)]
fn kani_zlib_adler32_neon() {
    let len: usize = kani::any();
    kani::assume(len <= 100 && (len % 16) <= 4);
    let buf = [0x42u8; 100];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B/8B memory shims.
    let _sum = unsafe { crate::zlib::simd_neon::adler32_neon(&buf[..len]) };
}

/// Executes real `zlib::simd_neon::copy_match_neon` across ALL match-copy branches (`dist == 1`,
/// `2..16` with `step == 16` and `step < 16` via `vqtbl1q_u8`, and `>= 16`) and full DEFLATE
/// match lengths (`3..=258`) at the exact `FASTLOOP_OUT_MARGIN` worst-case position.
#[cfg(all(feature = "zlib", feature = "simd"))]
#[kani::proof]
#[kani::unwind(30)]
fn kani_zlib_copy_match_neon() {
    use crate::zlib::simd_neon::{FASTLOOP_OUT_MARGIN, copy_match_neon};

    const DST_LEN: usize = FASTLOOP_OUT_MARGIN + 64;
    let mut dst = [0x55u8; DST_LEN];

    let out_pos: usize = kani::any();
    kani::assume(out_pos >= 1 && out_pos <= DST_LEN - FASTLOOP_OUT_MARGIN + 6);

    let dist: usize = kani::any();
    kani::assume(dist >= 1 && dist <= out_pos);

    let length: usize = kani::any();
    kani::assume((3..=258).contains(&length));

    // SAFETY: `1 <= dist <= out_pos`, `dst` is initialized, and `DST_LEN - out_pos >= FASTLOOP_OUT_MARGIN - 6`.
    let end_ptr = unsafe { copy_match_neon(dst.as_mut_ptr().add(out_pos), dist, length) };
    // SAFETY: `end_ptr` is within `dst`.
    let end_pos = unsafe { end_ptr.offset_from(dst.as_ptr()) } as usize;
    assert_eq!(end_pos, out_pos + length);
    assert!(end_pos <= DST_LEN);
}

/// Executes real `zlib::simd_neon::decode_huffman_fastloop_neon::<true>` and `::<false>` on
/// a symbolic input bitstream with valid Huffman tables exercising single/double literals, EOB,
/// length+distance matches, subtable pointers, and NEON match copies.
#[cfg(all(feature = "zlib", feature = "simd"))]
#[kani::proof]
#[kani::unwind(8)]
fn kani_zlib_decode_huffman_fastloop_neon() {
    use crate::zlib::simd_neon::{FASTLOOP_OUT_MARGIN, decode_huffman_fastloop_neon};

    let src: [u8; 40] = kani::any();
    let mut dst = [0u8; FASTLOOP_OUT_MARGIN + 20];

    let mut in_pos: usize = 0;
    let mut bitbuf: u64 = 0;
    let mut bits: u32 = 0;
    let mut out_pos: usize = 4;

    let use_double: bool = kani::any();
    // SAFETY: Tables are valid, `in_pos <= src.len()`, `out_pos <= dst.len()`.
    let res = unsafe {
        if use_double {
            decode_huffman_fastloop_neon::<true>(
                &src,
                &mut in_pos,
                &mut bitbuf,
                &mut bits,
                &mut dst,
                &mut out_pos,
                &ZLIB_KANI_LL_TABLE,
                &ZLIB_KANI_OFF_TABLE,
                32768,
            )
        } else {
            decode_huffman_fastloop_neon::<false>(
                &src,
                &mut in_pos,
                &mut bitbuf,
                &mut bits,
                &mut dst,
                &mut out_pos,
                &ZLIB_KANI_LL_TABLE,
                &ZLIB_KANI_OFF_TABLE,
                32768,
            )
        }
    };
    if let Ok(hit_eob) = res {
        assert!(in_pos <= src.len());
        assert!(out_pos <= dst.len());
        assert!(bits <= 63);
        if !hit_eob {
            assert!(out_pos > 4);
        }
    }
    kani::cover!(res == Ok(true), "neon fastloop reaches EOB");
    kani::cover!(
        res == Ok(false) && out_pos > 4,
        "neon fastloop decodes bytes"
    );
    kani::cover!(res.is_err(), "neon fastloop rejects invalid distance");
}

/// Executes real `zstd::simd_neon::copy_literals_long_neon` across `rem` in `1..=128` on
/// exact `rem.div_ceil(32) * 32`-byte backing allocations.
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(6)]
fn kani_zstd_copy_literals_long_neon() {
    let rem: usize = kani::any();
    kani::assume((1..=128).contains(&rem));
    if rem <= 32 {
        let src = [0x77u8; 32];
        let mut dst = [0u8; 32];
        // SAFETY: Both buffers have exactly 32 non-overlapping bytes (`rem <= 32`).
        unsafe {
            crate::zstd::simd_neon::copy_literals_long_neon(src.as_ptr(), dst.as_mut_ptr(), rem);
        }
    } else if rem <= 64 {
        let src = [0x77u8; 64];
        let mut dst = [0u8; 64];
        // SAFETY: Both buffers have exactly 64 non-overlapping bytes (`rem <= 64`).
        unsafe {
            crate::zstd::simd_neon::copy_literals_long_neon(src.as_ptr(), dst.as_mut_ptr(), rem);
        }
    } else if rem <= 96 {
        let src = [0x77u8; 96];
        let mut dst = [0u8; 96];
        // SAFETY: Both buffers have exactly 96 non-overlapping bytes (`rem <= 96`).
        unsafe {
            crate::zstd::simd_neon::copy_literals_long_neon(src.as_ptr(), dst.as_mut_ptr(), rem);
        }
    } else {
        let src = [0x77u8; 128];
        let mut dst = [0u8; 128];
        // SAFETY: Both buffers have exactly 128 non-overlapping bytes (`rem <= 128`).
        unsafe {
            crate::zstd::simd_neon::copy_literals_long_neon(src.as_ptr(), dst.as_mut_ptr(), rem);
        }
    }
}

/// Executes real `zstd::simd_neon::execute_sequences_neon::<true, false>` (`HAS_LIT_SLACK = true`)
/// across 2 consecutive sequences with nonzero backward reload displacement and reachable fallback.
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(12)]
fn kani_zstd_execute_sequences_neon_with_slack() {
    use crate::zstd::LITERALS_SLACK;
    use crate::zstd::simd_neon::{SeqFastState, execute_sequences_neon};

    let bitstream: [u8; 24] = kani::any();
    let lits_len: usize = 64;
    let lits = [0x33u8; 64 + LITERALS_SLACK];
    let mut dst = [0x11u8; 224];
    let block_limit = dst.len();
    let dst_fast_limit = block_limit - 64;

    let ll_state: usize = kani::any();
    let of_state: usize = kani::any();
    let ml_state: usize = kani::any();
    kani::assume(ll_state < 4 && of_state < 4 && ml_state < 4);

    let br_bits: u32 = kani::any();
    kani::assume(br_bits <= 15);

    let mut state = SeqFastState {
        seq_idx: 0,
        br_ptr: 16,
        br_container: u64::from_le_bytes(bitstream[16..24].try_into().unwrap()),
        br_bits,
        lit_pos: 0,
        out_pos: 40,
        rep0: 1,
        rep1: 3,
        rep2: 4,
        ll_state,
        of_state,
        ml_state,
    };

    // SAFETY: All table, pointer, slack, and limit preconditions hold.
    let res = unsafe {
        execute_sequences_neon::<true, false>(
            &bitstream,
            2,
            &lits,
            lits_len,
            &mut dst,
            block_limit,
            dst_fast_limit,
            256,
            &ZSTD_KANI_LL_TABLE,
            &ZSTD_KANI_OF_TABLE,
            &ZSTD_KANI_ML_TABLE,
            &mut state,
        )
    };
    if res.is_ok() {
        assert!(state.lit_pos <= lits_len);
        assert!(state.out_pos <= block_limit);
    }
    kani::cover!(
        res.is_ok() && state.seq_idx == 2,
        "neon executes 2 consecutive sequences"
    );
    kani::cover!(
        res.is_ok() && state.out_pos > dst_fast_limit,
        "neon reaches tail fallback"
    );
}

/// Executes real `zstd::simd_neon::execute_sequences_neon::<false, true>` (`HAS_LIT_SLACK = false`,
/// `CHECK_WINDOW = true`) across 2 consecutive sequences on exact-sized literals (zero slack).
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(12)]
fn kani_zstd_execute_sequences_neon_no_slack_window() {
    use crate::zstd::simd_neon::{SeqFastState, execute_sequences_neon};

    let bitstream: [u8; 24] = kani::any();
    let lits_len: usize = kani::any();
    kani::assume(lits_len <= 64);
    let lits_buf = [0x33u8; 64];
    let lits = &lits_buf[..lits_len];

    let mut dst = [0x11u8; 224];
    let block_limit = dst.len();
    let dst_fast_limit = block_limit - 64;
    let max_offset: usize = kani::any();
    kani::assume((1..=64).contains(&max_offset));

    let ll_state: usize = kani::any();
    let of_state: usize = kani::any();
    let ml_state: usize = kani::any();
    kani::assume(ll_state < 4 && of_state < 4 && ml_state < 4);

    let br_bits: u32 = kani::any();
    kani::assume(br_bits <= 15);

    let mut state = SeqFastState {
        seq_idx: 0,
        br_ptr: 16,
        br_container: u64::from_le_bytes(bitstream[16..24].try_into().unwrap()),
        br_bits,
        lit_pos: 0,
        out_pos: 40,
        rep0: 1,
        rep1: 3,
        rep2: 4,
        ll_state,
        of_state,
        ml_state,
    };

    // SAFETY: All table, pointer, and limit preconditions hold (zero literal slack).
    let res = unsafe {
        execute_sequences_neon::<false, true>(
            &bitstream,
            2,
            lits,
            lits_len,
            &mut dst,
            block_limit,
            dst_fast_limit,
            max_offset,
            &ZSTD_KANI_LL_TABLE,
            &ZSTD_KANI_OF_TABLE,
            &ZSTD_KANI_ML_TABLE,
            &mut state,
        )
    };
    if res.is_ok() {
        assert!(state.lit_pos <= lits_len);
        assert!(state.out_pos <= block_limit);
    }
    kani::cover!(
        res.is_ok() && state.seq_idx == 2,
        "neon no-slack executes 2 sequences"
    );
}

/// Executes the `total_add > 31` (`decode_seq_long_bits`) branch of `execute_sequences_neon`.
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(12)]
fn kani_zstd_execute_sequences_neon_long_bits() {
    use crate::zstd::LITERALS_SLACK;
    use crate::zstd::simd_neon::{SeqFastState, execute_sequences_neon};

    let bitstream: [u8; 24] = kani::any();
    let lits_len: usize = 64;
    let lits = [0x33u8; 64 + LITERALS_SLACK];
    let mut dst = [0x11u8; 224];
    let block_limit = dst.len();
    let dst_fast_limit = block_limit - 64;

    let br_bits: u32 = kani::any();
    kani::assume(br_bits <= 15);

    let mut state = SeqFastState {
        seq_idx: 0,
        br_ptr: 16,
        br_container: u64::from_le_bytes(bitstream[16..24].try_into().unwrap()),
        br_bits,
        lit_pos: 0,
        out_pos: 40,
        rep0: 1,
        rep1: 3,
        rep2: 4,
        ll_state: 0,
        of_state: 0,
        ml_state: 0,
    };

    // SAFETY: All table, pointer, slack, and limit preconditions hold.
    let res = unsafe {
        execute_sequences_neon::<true, false>(
            &bitstream,
            2,
            &lits,
            lits_len,
            &mut dst,
            block_limit,
            dst_fast_limit,
            256,
            &ZSTD_KANI_LONG_LL_TABLE,
            &ZSTD_KANI_LONG_OF_TABLE,
            &ZSTD_KANI_LONG_ML_TABLE,
            &mut state,
        )
    };
    if res.is_ok() {
        assert!(state.lit_pos <= lits_len);
        assert!(state.out_pos <= block_limit);
    }
    kani::cover!(
        res.is_ok() && state.seq_idx >= 1,
        "neon long-bits path succeeds"
    );
}

/// Executes real `zstd::simd_neon::huf_decode_4streams_x1_neon` on 4 input streams,
/// symbolic initial bit offsets (`0..=8`), mixed `nb_bits` (`1`, `6`, `11`), and
/// symbolic `dst` length (`20..=40`) entering up to 2 batch iterations.
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(4)]
fn kani_zstd_huf_decode_4streams_x1_neon() {
    use crate::zstd::simd_neon::huf_decode_4streams_x1_neon;

    let kind: u8 = kani::any();
    kani::assume(kind < 3);
    let table = match kind {
        0 => &HUF_KANI_X1_T1,
        1 => &HUF_KANI_X1_T6,
        _ => &HUF_KANI_X1_T11,
    };

    let in0 = [0xA5u8; 24];
    let in1 = [0x5Au8; 24];
    let in2 = [0x3Cu8; 24];
    let in3 = [0xC3u8; 24];

    let mut b0_ptr: usize = 16;
    let mut b1_ptr: usize = 16;
    let mut b2_ptr: usize = 16;
    let mut b3_ptr: usize = 16;
    let mut b0_c: u64 = 0;
    let mut b1_c: u64 = 0;
    let mut b2_c: u64 = 0;
    let mut b3_c: u64 = 0;
    let mut b0_bits: u32 = kani::any();
    let mut b1_bits: u32 = kani::any();
    let mut b2_bits: u32 = kani::any();
    let mut b3_bits: u32 = kani::any();
    kani::assume(b0_bits <= 8 && b1_bits <= 8 && b2_bits <= 8 && b3_bits <= 8);

    let dst_len: usize = kani::any();
    kani::assume((20..=40).contains(&dst_len));
    let part = dst_len.div_ceil(4);
    let mut dst_buf = [0u8; 40];

    // SAFETY: Each `in_k.len() == 24 >= 8`, `b_k_ptr == 16 <= 24 - 8`, `b_k_bits <= 8`,
    // `part == dst_len.div_ceil(4)`, `3 * part <= dst_len`, and all table entries have `nb_bits in 1..=11`.
    let written = unsafe {
        huf_decode_4streams_x1_neon(
            &in0,
            &in1,
            &in2,
            &in3,
            &mut b0_ptr,
            &mut b0_c,
            &mut b0_bits,
            &mut b1_ptr,
            &mut b1_c,
            &mut b1_bits,
            &mut b2_ptr,
            &mut b2_c,
            &mut b2_bits,
            &mut b3_ptr,
            &mut b3_c,
            &mut b3_bits,
            &mut dst_buf[..dst_len],
            part,
            table,
        )
    };
    assert!(written <= dst_len - 3 * part);
    if dst_len - 3 * part >= 5 {
        assert!(written >= 5);
    }
    assert!(b0_ptr <= in0.len() - 8);
    assert!(b1_ptr <= in1.len() - 8);
    assert!(b2_ptr <= in2.len() - 8);
    assert!(b3_ptr <= in3.len() - 8);
    kani::cover!(written >= 10, "neon x1 runs 2 batch iterations");
}

/// Executes real `zstd::simd_neon::huf_decode_4streams_x2_neon` on 4 input streams,
/// symbolic initial bit offsets (`0..=8`), mixed `(count, nb_bits)` entries, and
/// symbolic `dst` length (`44..=64`).
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(4)]
fn kani_zstd_huf_decode_4streams_x2_neon() {
    use crate::zstd::simd_neon::huf_decode_4streams_x2_neon;

    let kind: u8 = kani::any();
    kani::assume(kind < 4);
    let x2_table = match kind {
        0 => &HUF_KANI_X2_C1_B1,
        1 => &HUF_KANI_X2_C1_B11,
        2 => &HUF_KANI_X2_C2_B2,
        _ => &HUF_KANI_X2_C2_B11,
    };

    let in0 = [0xA5u8; 24];
    let in1 = [0x5Au8; 24];
    let in2 = [0x3Cu8; 24];
    let in3 = [0xC3u8; 24];

    let mut b0_ptr: usize = 16;
    let mut b1_ptr: usize = 16;
    let mut b2_ptr: usize = 16;
    let mut b3_ptr: usize = 16;
    let mut b0_c: u64 = 0;
    let mut b1_c: u64 = 0;
    let mut b2_c: u64 = 0;
    let mut b3_c: u64 = 0;
    let mut b0_bits: u32 = kani::any();
    let mut b1_bits: u32 = kani::any();
    let mut b2_bits: u32 = kani::any();
    let mut b3_bits: u32 = kani::any();
    kani::assume(b0_bits <= 8 && b1_bits <= 8 && b2_bits <= 8 && b3_bits <= 8);

    let dst_len: usize = kani::any();
    kani::assume((44..=64).contains(&dst_len));
    let part = dst_len.div_ceil(4);
    let mut dst_buf = [0u8; 64];

    // SAFETY: Each `in_k.len() == 24 >= 8`, `b_k_ptr == 16 <= 24 - 8`, `b_k_bits <= 8`,
    // `part == dst_len.div_ceil(4)`, `3 * part <= dst_len`, and all entries have `count in 1..=2`, `nb_bits in 1..=11`.
    let written = unsafe {
        huf_decode_4streams_x2_neon(
            &in0,
            &in1,
            &in2,
            &in3,
            &mut b0_ptr,
            &mut b0_c,
            &mut b0_bits,
            &mut b1_ptr,
            &mut b1_c,
            &mut b1_bits,
            &mut b2_ptr,
            &mut b2_c,
            &mut b2_bits,
            &mut b3_ptr,
            &mut b3_c,
            &mut b3_bits,
            &mut dst_buf[..dst_len],
            part,
            x2_table,
        )
    };
    assert!(written[0] <= part);
    assert!(written[1] <= part);
    assert!(written[2] <= part);
    assert!(written[3] <= dst_len - 3 * part);
    if dst_len - 3 * part >= 11 {
        assert!(written[0] > 0 && written[1] > 0 && written[2] > 0 && written[3] > 0);
    }
    assert!(b0_ptr <= in0.len() - 8);
    assert!(b1_ptr <= in1.len() - 8);
    assert!(b2_ptr <= in2.len() - 8);
    assert!(b3_ptr <= in3.len() - 8);
}

// ============================================================================

/// Executes real `shuffle::simd_wasm128::unshuffle_planes_2_wasm128` across 0, 1, and 2 full
/// 16-element WASM `simd128` tiles plus scalar tails (`n_elems <= 36`, `n_elems % 16 <= 4`).
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(6)]
fn kani_shuffle_unshuffle_planes_2_wasm128() {
    let n_elems: usize = kani::any();
    kani::assume(n_elems <= 36 && (n_elems % 16) <= 4);
    let p0 = [0x11u8; 36];
    let p1 = [0x22u8; 36];
    let mut dst = [0u8; 36 * 2];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B memory shims.
    unsafe {
        crate::shuffle::simd_wasm128::unshuffle_planes_2_wasm128(
            &p0[..n_elems],
            &p1[..n_elems],
            &mut dst[..n_elems * 2],
        );
    }
}

/// Executes real `shuffle::simd_wasm128::unshuffle_planes_4_wasm128` across 0, 1, and 2 full
/// 16-element WASM `simd128` tiles plus scalar tails (`n_elems <= 36`, `n_elems % 16 <= 4`).
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(6)]
fn kani_shuffle_unshuffle_planes_4_wasm128() {
    let n_elems: usize = kani::any();
    kani::assume(n_elems <= 36 && (n_elems % 16) <= 4);
    let p0 = [0x11u8; 36];
    let p1 = [0x22u8; 36];
    let p2 = [0x33u8; 36];
    let p3 = [0x44u8; 36];
    let mut dst = [0u8; 36 * 4];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B memory shims.
    unsafe {
        crate::shuffle::simd_wasm128::unshuffle_planes_4_wasm128(
            &p0[..n_elems],
            &p1[..n_elems],
            &p2[..n_elems],
            &p3[..n_elems],
            &mut dst[..n_elems * 4],
        );
    }
}

/// Executes real `shuffle::simd_wasm128::unshuffle_planes_8_wasm128` across 0 and 1 full 16-element
/// WASM `simd128` tile plus scalar tails (`n_elems <= 20`, `n_elems % 16 <= 4`).
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_unshuffle_planes_8_wasm128() {
    let n_elems: usize = kani::any();
    kani::assume(n_elems <= 20 && (n_elems % 16) <= 4);
    let bufs = [[0x5Au8; 20]; 8];
    let planes: [&[u8]; 8] = core::array::from_fn(|k| &bufs[k][..n_elems]);
    let mut dst = [0u8; 20 * 8];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B memory shims.
    unsafe {
        crate::shuffle::simd_wasm128::unshuffle_planes_8_wasm128(planes, &mut dst[..n_elems * 8]);
    }
}

/// Executes real `shuffle::simd_wasm128::unshuffle_planes_16_wasm128` on 1 full 16-element WASM `simd128` tile
/// plus 2-element scalar tail (18 elements = 288 bytes), plus an empty (0-element) check.
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(18)]
fn kani_shuffle_unshuffle_planes_16_wasm128() {
    let bufs = [[0x5Au8; 18]; 16];
    let mut dst = [0u8; 18 * 16];
    let planes: [&[u8]; 16] = [
        &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &bufs[5], &bufs[6], &bufs[7], &bufs[8],
        &bufs[9], &bufs[10], &bufs[11], &bufs[12], &bufs[13], &bufs[14], &bufs[15],
    ];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B memory shims.
    unsafe {
        crate::shuffle::simd_wasm128::unshuffle_planes_16_wasm128(planes, &mut dst);
    }
    let empty: [&[u8]; 16] = [&[]; 16];
    // SAFETY: Empty slices are trivially valid.
    unsafe {
        crate::shuffle::simd_wasm128::unshuffle_planes_16_wasm128(empty, &mut []);
    }
}

/// Executes real `shuffle::simd_wasm128::transpose_bit_tile16_wasm128` with symbolic `n_groups` and `g_start`.
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_transpose_bit_tile16_wasm128() {
    let n_groups: usize = kani::any();
    kani::assume((16..=20).contains(&n_groups));
    let g_start: usize = kani::any();
    kani::assume(g_start <= n_groups - 16);
    let bufs = [[0xA5u8; 20]; 8];
    let planes: [&[u8]; 8] = core::array::from_fn(|k| &bufs[k][..n_groups]);
    let mut dst = [0u8; 128];
    // SAFETY: `g_start + 16 <= n_groups == planes[b].len()` and `dst` is 128 bytes.
    unsafe {
        crate::shuffle::simd_wasm128::transpose_bit_tile16_wasm128(&planes, g_start, &mut dst);
    }
}

/// Executes real `shuffle::simd_wasm128::transpose_bit_plane_wasm128` on 1 full 16-group WASM `simd128` tile
/// plus 2-group scalar tail (18 groups = 144 bytes), plus an empty (0-group) check.
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_transpose_bit_plane_wasm128() {
    let bufs = [[0xA5u8; 18]; 8];
    let mut dst = [0u8; 18 * 8];
    let planes: [&[u8]; 8] = [
        &bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &bufs[5], &bufs[6], &bufs[7],
    ];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B memory shims.
    unsafe {
        crate::shuffle::simd_wasm128::transpose_bit_plane_wasm128(&planes, &mut dst);
    }
    let empty: [&[u8]; 8] = [&[]; 8];
    // SAFETY: Empty slices are trivially valid.
    unsafe {
        crate::shuffle::simd_wasm128::transpose_bit_plane_wasm128(&empty, &mut []);
    }
}

/// Executes real `shuffle::simd_wasm128::unbitshuffle_tiled_planes_wasm128::<2>` on 17 groups
/// (1 full 16-group WASM `simd128` tile + 1-group scalar remainder) and 0 groups.
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_unbitshuffle_tiled_planes_2_wasm128() {
    let bufs2 = [[0x3Cu8; 17 * 8]; 2];
    let mut dst2 = [0u8; 17 * 8 * 2];
    // SAFETY: Each plane has `8 * 17` bytes and `dst2` has `17 * 8 * 2` bytes.
    unsafe {
        crate::shuffle::simd_wasm128::unbitshuffle_tiled_planes_wasm128::<2>(
            [&bufs2[0], &bufs2[1]],
            &mut dst2,
            17,
        );
        crate::shuffle::simd_wasm128::unbitshuffle_tiled_planes_wasm128::<2>(
            [&[], &[]],
            &mut [],
            0,
        );
    }
}

/// Executes real `shuffle::simd_wasm128::unbitshuffle_tiled_planes_wasm128::<4>` on 17 groups
/// (1 full 16-group WASM `simd128` tile + 1-group scalar remainder).
#[cfg(feature = "simd")]
#[kani::proof]
#[kani::unwind(10)]
fn kani_shuffle_unbitshuffle_tiled_planes_4_wasm128() {
    let bufs4 = [[0x3Cu8; 17 * 8]; 4];
    let mut dst4 = [0u8; 17 * 8 * 4];
    // SAFETY: Each plane has `8 * 17` bytes and `dst4` has `17 * 8 * 4` bytes.
    unsafe {
        crate::shuffle::simd_wasm128::unbitshuffle_tiled_planes_wasm128::<4>(
            [&bufs4[0], &bufs4[1], &bufs4[2], &bufs4[3]],
            &mut dst4,
            17,
        );
    }
}

/// Executes real `zlib::simd_wasm128::adler32_wasm128` across `0..=100` bytes (`len % 16 <= 4`),
/// covering the 32-byte 2x-unrolled WASM `simd128` pair loop, the 16-byte odd-block tail, and the
/// `< 16`-byte scalar tail.
#[cfg(all(feature = "zlib", feature = "simd"))]
#[kani::proof]
#[kani::unwind(6)]
fn kani_zlib_adler32_wasm128() {
    let len: usize = kani::any();
    kani::assume(len <= 100 && (len % 16) <= 4);
    let buf = [0x42u8; 100];
    // SAFETY: Under `cfg(kani)`, `simd_intrinsics::neon` executes exact-width 16B/8B memory shims.
    let _sum = unsafe { crate::zlib::simd_wasm128::adler32_wasm128(&buf[..len]) };
}

/// Executes real `zlib::simd_wasm128::copy_match_wasm128` across ALL match-copy branches (`dist == 1`,
/// `2..16` with `step == 16` and `step < 16` via `vqtbl1q_u8`, and `>= 16`) and full DEFLATE
/// match lengths (`3..=258`) at the exact `FASTLOOP_OUT_MARGIN` worst-case position.
#[cfg(all(feature = "zlib", feature = "simd"))]
#[kani::proof]
#[kani::unwind(30)]
fn kani_zlib_copy_match_wasm128() {
    use crate::zlib::simd_wasm128::{FASTLOOP_OUT_MARGIN, copy_match_wasm128};

    const DST_LEN: usize = FASTLOOP_OUT_MARGIN + 64;
    let mut dst = [0x55u8; DST_LEN];

    let out_pos: usize = kani::any();
    kani::assume(out_pos >= 1 && out_pos <= DST_LEN - FASTLOOP_OUT_MARGIN + 6);

    let dist: usize = kani::any();
    kani::assume(dist >= 1 && dist <= out_pos);

    let length: usize = kani::any();
    kani::assume((3..=258).contains(&length));

    // SAFETY: `1 <= dist <= out_pos`, `dst` is initialized, and `DST_LEN - out_pos >= FASTLOOP_OUT_MARGIN - 6`.
    let end_ptr = unsafe { copy_match_wasm128(dst.as_mut_ptr().add(out_pos), dist, length) };
    // SAFETY: `end_ptr` is within `dst`.
    let end_pos = unsafe { end_ptr.offset_from(dst.as_ptr()) } as usize;
    assert_eq!(end_pos, out_pos + length);
    assert!(end_pos <= DST_LEN);
}

/// Executes real `zlib::simd_wasm128::decode_huffman_fastloop_wasm128::<true>` and `::<false>` on
/// a symbolic input bitstream with valid Huffman tables exercising single/double literals, EOB,
/// length+distance matches, subtable pointers, and WASM `simd128` match copies.
#[cfg(all(feature = "zlib", feature = "simd"))]
#[kani::proof]
#[kani::unwind(8)]
fn kani_zlib_decode_huffman_fastloop_wasm128() {
    use crate::zlib::simd_wasm128::{FASTLOOP_OUT_MARGIN, decode_huffman_fastloop_wasm128};

    let src: [u8; 40] = kani::any();
    let mut dst = [0u8; FASTLOOP_OUT_MARGIN + 20];

    let mut in_pos: usize = 0;
    let mut bitbuf: u64 = 0;
    let mut bits: u32 = 0;
    let mut out_pos: usize = 4;

    let use_double: bool = kani::any();
    // SAFETY: Tables are valid, `in_pos <= src.len()`, `out_pos <= dst.len()`.
    let res = unsafe {
        if use_double {
            decode_huffman_fastloop_wasm128::<true>(
                &src,
                &mut in_pos,
                &mut bitbuf,
                &mut bits,
                &mut dst,
                &mut out_pos,
                &ZLIB_KANI_LL_TABLE,
                &ZLIB_KANI_OFF_TABLE,
                32768,
            )
        } else {
            decode_huffman_fastloop_wasm128::<false>(
                &src,
                &mut in_pos,
                &mut bitbuf,
                &mut bits,
                &mut dst,
                &mut out_pos,
                &ZLIB_KANI_LL_TABLE,
                &ZLIB_KANI_OFF_TABLE,
                32768,
            )
        }
    };
    if let Ok(hit_eob) = res {
        assert!(in_pos <= src.len());
        assert!(out_pos <= dst.len());
        assert!(bits <= 63);
        if !hit_eob {
            assert!(out_pos > 4);
        }
    }
    kani::cover!(res == Ok(true), "wasm128 fastloop reaches EOB");
    kani::cover!(
        res == Ok(false) && out_pos > 4,
        "wasm128 fastloop decodes bytes"
    );
    kani::cover!(res.is_err(), "wasm128 fastloop rejects invalid distance");
}

/// Executes real `zstd::simd_wasm128::copy_literals_long_wasm128` across `rem` in `1..=128` on
/// exact `rem.div_ceil(32) * 32`-byte backing allocations.
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(6)]
fn kani_zstd_copy_literals_long_wasm128() {
    let rem: usize = kani::any();
    kani::assume((1..=128).contains(&rem));
    if rem <= 32 {
        let src = [0x77u8; 32];
        let mut dst = [0u8; 32];
        // SAFETY: Both buffers have exactly 32 non-overlapping bytes (`rem <= 32`).
        unsafe {
            crate::zstd::simd_wasm128::copy_literals_long_wasm128(
                src.as_ptr(),
                dst.as_mut_ptr(),
                rem,
            );
        }
    } else if rem <= 64 {
        let src = [0x77u8; 64];
        let mut dst = [0u8; 64];
        // SAFETY: Both buffers have exactly 64 non-overlapping bytes (`rem <= 64`).
        unsafe {
            crate::zstd::simd_wasm128::copy_literals_long_wasm128(
                src.as_ptr(),
                dst.as_mut_ptr(),
                rem,
            );
        }
    } else if rem <= 96 {
        let src = [0x77u8; 96];
        let mut dst = [0u8; 96];
        // SAFETY: Both buffers have exactly 96 non-overlapping bytes (`rem <= 96`).
        unsafe {
            crate::zstd::simd_wasm128::copy_literals_long_wasm128(
                src.as_ptr(),
                dst.as_mut_ptr(),
                rem,
            );
        }
    } else {
        let src = [0x77u8; 128];
        let mut dst = [0u8; 128];
        // SAFETY: Both buffers have exactly 128 non-overlapping bytes (`rem <= 128`).
        unsafe {
            crate::zstd::simd_wasm128::copy_literals_long_wasm128(
                src.as_ptr(),
                dst.as_mut_ptr(),
                rem,
            );
        }
    }
}

/// Executes real `zstd::simd_wasm128::execute_sequences_wasm128::<true, false>` (`HAS_LIT_SLACK = true`)
/// across 2 consecutive sequences with nonzero backward reload displacement and reachable fallback.
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(12)]
fn kani_zstd_execute_sequences_wasm128_with_slack() {
    use crate::zstd::LITERALS_SLACK;
    use crate::zstd::simd_wasm128::{SeqFastState, execute_sequences_wasm128};

    let bitstream: [u8; 24] = kani::any();
    let lits_len: usize = 64;
    let lits = [0x33u8; 64 + LITERALS_SLACK];
    let mut dst = [0x11u8; 224];
    let block_limit = dst.len();
    let dst_fast_limit = block_limit - 64;

    let ll_state: usize = kani::any();
    let of_state: usize = kani::any();
    let ml_state: usize = kani::any();
    kani::assume(ll_state < 4 && of_state < 4 && ml_state < 4);

    let br_bits: u32 = kani::any();
    kani::assume(br_bits <= 15);

    let mut state = SeqFastState {
        seq_idx: 0,
        br_ptr: 16,
        br_container: u64::from_le_bytes(bitstream[16..24].try_into().unwrap()),
        br_bits,
        lit_pos: 0,
        out_pos: 40,
        rep0: 1,
        rep1: 3,
        rep2: 4,
        ll_state,
        of_state,
        ml_state,
    };

    // SAFETY: All table, pointer, slack, and limit preconditions hold.
    let res = unsafe {
        execute_sequences_wasm128::<true, false>(
            &bitstream,
            2,
            &lits,
            lits_len,
            &mut dst,
            block_limit,
            dst_fast_limit,
            256,
            &ZSTD_KANI_LL_TABLE,
            &ZSTD_KANI_OF_TABLE,
            &ZSTD_KANI_ML_TABLE,
            &mut state,
        )
    };
    if res.is_ok() {
        assert!(state.lit_pos <= lits_len);
        assert!(state.out_pos <= block_limit);
    }
    kani::cover!(
        res.is_ok() && state.seq_idx == 2,
        "wasm128 executes 2 consecutive sequences"
    );
    kani::cover!(
        res.is_ok() && state.out_pos > dst_fast_limit,
        "wasm128 reaches tail fallback"
    );
}

/// Executes real `zstd::simd_wasm128::execute_sequences_wasm128::<false, true>` (`HAS_LIT_SLACK = false`,
/// `CHECK_WINDOW = true`) across 2 consecutive sequences on exact-sized literals (zero slack).
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(12)]
fn kani_zstd_execute_sequences_wasm128_no_slack_window() {
    use crate::zstd::simd_wasm128::{SeqFastState, execute_sequences_wasm128};

    let bitstream: [u8; 24] = kani::any();
    let lits_len: usize = kani::any();
    kani::assume(lits_len <= 64);
    let lits_buf = [0x33u8; 64];
    let lits = &lits_buf[..lits_len];

    let mut dst = [0x11u8; 224];
    let block_limit = dst.len();
    let dst_fast_limit = block_limit - 64;
    let max_offset: usize = kani::any();
    kani::assume((1..=64).contains(&max_offset));

    let ll_state: usize = kani::any();
    let of_state: usize = kani::any();
    let ml_state: usize = kani::any();
    kani::assume(ll_state < 4 && of_state < 4 && ml_state < 4);

    let br_bits: u32 = kani::any();
    kani::assume(br_bits <= 15);

    let mut state = SeqFastState {
        seq_idx: 0,
        br_ptr: 16,
        br_container: u64::from_le_bytes(bitstream[16..24].try_into().unwrap()),
        br_bits,
        lit_pos: 0,
        out_pos: 40,
        rep0: 1,
        rep1: 3,
        rep2: 4,
        ll_state,
        of_state,
        ml_state,
    };

    // SAFETY: All table, pointer, and limit preconditions hold (zero literal slack).
    let res = unsafe {
        execute_sequences_wasm128::<false, true>(
            &bitstream,
            2,
            lits,
            lits_len,
            &mut dst,
            block_limit,
            dst_fast_limit,
            max_offset,
            &ZSTD_KANI_LL_TABLE,
            &ZSTD_KANI_OF_TABLE,
            &ZSTD_KANI_ML_TABLE,
            &mut state,
        )
    };
    if res.is_ok() {
        assert!(state.lit_pos <= lits_len);
        assert!(state.out_pos <= block_limit);
    }
    kani::cover!(
        res.is_ok() && state.seq_idx == 2,
        "wasm128 no-slack executes 2 sequences"
    );
}

/// Executes the `total_add > 31` (`decode_seq_long_bits`) branch of `execute_sequences_wasm128`.
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(12)]
fn kani_zstd_execute_sequences_wasm128_long_bits() {
    use crate::zstd::LITERALS_SLACK;
    use crate::zstd::simd_wasm128::{SeqFastState, execute_sequences_wasm128};

    let bitstream: [u8; 24] = kani::any();
    let lits_len: usize = 64;
    let lits = [0x33u8; 64 + LITERALS_SLACK];
    let mut dst = [0x11u8; 224];
    let block_limit = dst.len();
    let dst_fast_limit = block_limit - 64;

    let br_bits: u32 = kani::any();
    kani::assume(br_bits <= 15);

    let mut state = SeqFastState {
        seq_idx: 0,
        br_ptr: 16,
        br_container: u64::from_le_bytes(bitstream[16..24].try_into().unwrap()),
        br_bits,
        lit_pos: 0,
        out_pos: 40,
        rep0: 1,
        rep1: 3,
        rep2: 4,
        ll_state: 0,
        of_state: 0,
        ml_state: 0,
    };

    // SAFETY: All table, pointer, slack, and limit preconditions hold.
    let res = unsafe {
        execute_sequences_wasm128::<true, false>(
            &bitstream,
            2,
            &lits,
            lits_len,
            &mut dst,
            block_limit,
            dst_fast_limit,
            256,
            &ZSTD_KANI_LONG_LL_TABLE,
            &ZSTD_KANI_LONG_OF_TABLE,
            &ZSTD_KANI_LONG_ML_TABLE,
            &mut state,
        )
    };
    if res.is_ok() {
        assert!(state.lit_pos <= lits_len);
        assert!(state.out_pos <= block_limit);
    }
    kani::cover!(
        res.is_ok() && state.seq_idx >= 1,
        "wasm128 long-bits path succeeds"
    );
}

/// Executes real `zstd::simd_wasm128::huf_decode_4streams_x1_wasm128` on 4 input streams,
/// symbolic initial bit offsets (`0..=8`), mixed `nb_bits` (`1`, `6`, `11`), and
/// symbolic `dst` length (`20..=40`) entering up to 2 batch iterations.
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(4)]
fn kani_zstd_huf_decode_4streams_x1_wasm128() {
    use crate::zstd::simd_wasm128::huf_decode_4streams_x1_wasm128;

    let kind: u8 = kani::any();
    kani::assume(kind < 3);
    let table = match kind {
        0 => &HUF_KANI_X1_T1,
        1 => &HUF_KANI_X1_T6,
        _ => &HUF_KANI_X1_T11,
    };

    let in0 = [0xA5u8; 24];
    let in1 = [0x5Au8; 24];
    let in2 = [0x3Cu8; 24];
    let in3 = [0xC3u8; 24];

    let mut b0_ptr: usize = 16;
    let mut b1_ptr: usize = 16;
    let mut b2_ptr: usize = 16;
    let mut b3_ptr: usize = 16;
    let mut b0_c: u64 = 0;
    let mut b1_c: u64 = 0;
    let mut b2_c: u64 = 0;
    let mut b3_c: u64 = 0;
    let mut b0_bits: u32 = kani::any();
    let mut b1_bits: u32 = kani::any();
    let mut b2_bits: u32 = kani::any();
    let mut b3_bits: u32 = kani::any();
    kani::assume(b0_bits <= 8 && b1_bits <= 8 && b2_bits <= 8 && b3_bits <= 8);

    let dst_len: usize = kani::any();
    kani::assume((20..=40).contains(&dst_len));
    let part = dst_len.div_ceil(4);
    let mut dst_buf = [0u8; 40];

    // SAFETY: Each `in_k.len() == 24 >= 8`, `b_k_ptr == 16 <= 24 - 8`, `b_k_bits <= 8`,
    // `part == dst_len.div_ceil(4)`, `3 * part <= dst_len`, and all table entries have `nb_bits in 1..=11`.
    let written = unsafe {
        huf_decode_4streams_x1_wasm128(
            &in0,
            &in1,
            &in2,
            &in3,
            &mut b0_ptr,
            &mut b0_c,
            &mut b0_bits,
            &mut b1_ptr,
            &mut b1_c,
            &mut b1_bits,
            &mut b2_ptr,
            &mut b2_c,
            &mut b2_bits,
            &mut b3_ptr,
            &mut b3_c,
            &mut b3_bits,
            &mut dst_buf[..dst_len],
            part,
            table,
        )
    };
    assert!(written <= dst_len - 3 * part);
    if dst_len - 3 * part >= 5 {
        assert!(written >= 5);
    }
    assert!(b0_ptr <= in0.len() - 8);
    assert!(b1_ptr <= in1.len() - 8);
    assert!(b2_ptr <= in2.len() - 8);
    assert!(b3_ptr <= in3.len() - 8);
    kani::cover!(written >= 10, "wasm128 x1 runs 2 batch iterations");
}

/// Executes real `zstd::simd_wasm128::huf_decode_4streams_x2_wasm128` on 4 input streams,
/// symbolic initial bit offsets (`0..=8`), mixed `(count, nb_bits)` entries, and
/// symbolic `dst` length (`44..=64`).
#[cfg(all(feature = "zstd", feature = "simd"))]
#[kani::proof]
#[kani::unwind(4)]
fn kani_zstd_huf_decode_4streams_x2_wasm128() {
    use crate::zstd::simd_wasm128::huf_decode_4streams_x2_wasm128;

    let kind: u8 = kani::any();
    kani::assume(kind < 4);
    let x2_table = match kind {
        0 => &HUF_KANI_X2_C1_B1,
        1 => &HUF_KANI_X2_C1_B11,
        2 => &HUF_KANI_X2_C2_B2,
        _ => &HUF_KANI_X2_C2_B11,
    };

    let in0 = [0xA5u8; 24];
    let in1 = [0x5Au8; 24];
    let in2 = [0x3Cu8; 24];
    let in3 = [0xC3u8; 24];

    let mut b0_ptr: usize = 16;
    let mut b1_ptr: usize = 16;
    let mut b2_ptr: usize = 16;
    let mut b3_ptr: usize = 16;
    let mut b0_c: u64 = 0;
    let mut b1_c: u64 = 0;
    let mut b2_c: u64 = 0;
    let mut b3_c: u64 = 0;
    let mut b0_bits: u32 = kani::any();
    let mut b1_bits: u32 = kani::any();
    let mut b2_bits: u32 = kani::any();
    let mut b3_bits: u32 = kani::any();
    kani::assume(b0_bits <= 8 && b1_bits <= 8 && b2_bits <= 8 && b3_bits <= 8);

    let dst_len: usize = kani::any();
    kani::assume((44..=64).contains(&dst_len));
    let part = dst_len.div_ceil(4);
    let mut dst_buf = [0u8; 64];

    // SAFETY: Each `in_k.len() == 24 >= 8`, `b_k_ptr == 16 <= 24 - 8`, `b_k_bits <= 8`,
    // `part == dst_len.div_ceil(4)`, `3 * part <= dst_len`, and all entries have `count in 1..=2`, `nb_bits in 1..=11`.
    let written = unsafe {
        huf_decode_4streams_x2_wasm128(
            &in0,
            &in1,
            &in2,
            &in3,
            &mut b0_ptr,
            &mut b0_c,
            &mut b0_bits,
            &mut b1_ptr,
            &mut b1_c,
            &mut b1_bits,
            &mut b2_ptr,
            &mut b2_c,
            &mut b2_bits,
            &mut b3_ptr,
            &mut b3_c,
            &mut b3_bits,
            &mut dst_buf[..dst_len],
            part,
            x2_table,
        )
    };
    assert!(written[0] <= part);
    assert!(written[1] <= part);
    assert!(written[2] <= part);
    assert!(written[3] <= dst_len - 3 * part);
    if dst_len - 3 * part >= 11 {
        assert!(written[0] > 0 && written[1] > 0 && written[2] > 0 && written[3] > 0);
    }
    assert!(b0_ptr <= in0.len() - 8);
    assert!(b1_ptr <= in1.len() - 8);
    assert!(b2_ptr <= in2.len() - 8);
    assert!(b3_ptr <= in3.len() - 8);
}
