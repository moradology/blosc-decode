import BloscProofs.Shuffle
import BloscProofs.Zlib

/-!
# WebAssembly (`wasm32`) `simd128` Pointer-Bounds & 32-Bit `usize` Non-Overflow Invariants

Formal machine-checked proofs for `src/shuffle/simd_wasm128.rs`, `src/zlib/simd_wasm128.rs`,
and `src/zstd/simd_wasm128.rs`:
1. **32-bit `usize` non-overflow bounds** (`slice.len() ≤ isize::MAX = 2^31 - 1` on `wasm32`):
   - Byte-unshuffle & bitshuffle tile offsets (`off + 16`, `dst_off + 256`, `n_elems * elem_size`)
   - Adler-32 chunking (`MAX_BLOCKS_PER_CHUNK = 344`, `5504 ≤ 5552` bytes) and `i32x4_dot_i16x8`
     signed `i16`/`i32` non-overflow
   - `zlib` fastloop margins (`FASTLOOP_IN_MARGIN = 32`, `FASTLOOP_OUT_MARGIN = 354`)
   - `zstd` `copy_literals_long_wasm128` (`rem.div_ceil(32) * 32`), sequence length additions
     (`lit_pos + lit_len`, `out_pos + lit_len + match_len`, `lit_end + 32`), and 4-stream Huffman
     (`part`, `2 * part`, `3 * part`, `(rem_p >> 3) + 1`, `(rem_o / 5) + 1`)
2. **128-bit `wasm128` tile & `u8x16_swizzle` small-distance wild-copy bounds** for `shuffle`,
   `zlib`, and `zstd`.
-/

namespace BloscProofs.Wasm128

open BloscProofs.Shuffle (ValidWidth validWidth_pos)
open BloscProofs.Zlib (fastloopOutMargin smallDistStep smallDistStep_bounds)

/-- Maximum valid Rust slice length on `wasm32` (`isize::MAX = 2^31 - 1`). -/
def wasm32IsizeMax : Nat := 2 ^ 31 - 1

/-- Maximum value representable in 32-bit `usize` on `wasm32` (`u32::MAX = 2^32 - 1`). -/
def wasm32UsizeMax : Nat := 2 ^ 32 - 1

/-- Fastloop input margin (`FASTLOOP_IN_MARGIN = 32`) in `src/zlib/simd_wasm128.rs`. -/
def fastloopInMargin : Nat := 32

/-! ## 1. 32-Bit `usize` Non-Overflow Bounds (`wasm32`) -/

/-- `wasm32` 32-bit `usize` non-overflow for 16-element byte-unshuffle tiles
    (`unshuffle_planes_{2,4,8,16}_wasm128`): when `P_min ≤ 2^31 - 1` and `D ≤ 2^31 - 1`,
    every plane offset `off + 16`, destination offset `N * (off + 16)` (up to `dst_off + 256`
    for `N = 16`), and total `N * C` fit in `u32` without wrapping. -/
theorem wasm32_unshuffle_no_overflow
    (N P_min D t : Nat) (_hN : ValidWidth N)
    (hP_len : P_min ≤ wasm32IsizeMax)
    (hD_len : D ≤ wasm32IsizeMax)
    (ht : t < min P_min (D / N) / 16) :
    let C := min P_min (D / N)
    let off := 16 * t
    off + 16 ≤ P_min ∧
    off + 16 ≤ wasm32UsizeMax ∧
    N * off + 16 * N ≤ D ∧
    N * off + 16 * N ≤ wasm32UsizeMax ∧
    N * C ≤ D ∧
    N * C ≤ wasm32UsizeMax := by
  intro C off
  have h1 : off + 16 ≤ C := by omega
  have hP : off + 16 ≤ P_min := Nat.le_trans h1 (Nat.min_le_left _ _)
  have hCD : C ≤ D / N := Nat.min_le_right _ _
  have hNC : N * C ≤ D :=
    Nat.le_trans (Nat.mul_le_mul_left N hCD) (Nat.mul_div_le D N)
  have hNtile : N * off + 16 * N ≤ N * C := by
    have heq : N * off + 16 * N = N * (off + 16) := by
      rw [Nat.mul_add, Nat.mul_comm 16 N]
    rw [heq]
    exact Nat.mul_le_mul_left N h1
  have hDtile : N * off + 16 * N ≤ D := Nat.le_trans hNtile hNC
  unfold wasm32IsizeMax wasm32UsizeMax at *
  exact ⟨hP, by omega, hDtile, by omega, hNC, by omega⟩

/-- `wasm32` 32-bit `usize` non-overflow for tiled bit-unshuffle
    (`unbitshuffle_tiled_planes_wasm128`) and single-plane transpose (`transpose_bit_plane_wasm128`):
    when `n_groups * 8 * N ≤ D ≤ 2^31 - 1`, every 16-group tile offset `16 * t + 16`,
    plane byte length `8 * n_groups`, and destination slice `(t + 1) * 128 * N` fit in `u32`,
    and the scalar remainder fits in the 128-byte stack tile (`8 * (n_groups % 16) ≤ 120 < 128`). -/
theorem wasm32_bitshuffle_no_overflow
    (N n_groups D t : Nat) (hN : ValidWidth N)
    (hD_len : D ≤ wasm32IsizeMax)
    (hfit : n_groups * 8 * N ≤ D)
    (ht : t < n_groups / 16) :
    16 * t + 16 ≤ n_groups ∧
    16 * t + 16 ≤ wasm32UsizeMax ∧
    8 * n_groups ≤ wasm32UsizeMax ∧
    (t + 1) * 128 * N ≤ D ∧
    (t + 1) * 128 * N ≤ wasm32UsizeMax ∧
    8 * (n_groups % 16) ≤ 120 := by
  have hNpos : 1 ≤ N := validWidth_pos hN
  have htile : (t + 1) * 16 ≤ n_groups := by omega
  have hdst : (t + 1) * 128 * N ≤ n_groups * 8 * N := by
    have h1 : (t + 1) * 128 ≤ n_groups * 8 := by omega
    exact Nat.mul_le_mul_right N h1
  have hdst_D : (t + 1) * 128 * N ≤ D := Nat.le_trans hdst hfit
  have h8g : 8 * n_groups ≤ n_groups * 8 * N := by
    have h1 : 8 * n_groups = n_groups * 8 := Nat.mul_comm 8 n_groups
    rw [h1]
    calc
      n_groups * 8 = n_groups * 8 * 1 := (Nat.mul_one _).symm
      _ ≤ n_groups * 8 * N := Nat.mul_le_mul_left _ hNpos
  unfold wasm32IsizeMax wasm32UsizeMax at *
  exact ⟨by omega, by omega, by omega, hdst_D, by omega, by omega⟩

/-- Remainder group count `r = n_groups % 16` occupies `8 * r ≤ 120 < 128` bytes per
    byte-plane for ANY `n_groups : Nat` (including `n_groups < 16` with zero full tiles). -/
theorem wasm32_bitshuffle_remainder_bound (n_groups : Nat) :
    let r := n_groups % 16
    8 * r ≤ 120 ∧ 8 * r < 128 := by
  omega

/-- 32-bit `wasm32` `usize` wrapping-distance guard (`offset.wrapping_sub(1) < limit`):
    at distance `0`, `0 - 1` wraps to `u32::MAX = 2^32 - 1`, so `dist - 1 < limit`
    is equivalent to `1 ≤ dist ≤ limit`. -/
theorem wasm32_wrapping_distance_guard (dist limit : BitVec 32) :
    dist - 1 < limit ↔ 1 ≤ dist.toNat ∧ dist.toNat ≤ limit.toNat := by
  change (dist - 1).toNat < limit.toNat ↔ _
  rw [BitVec.toNat_sub]
  have := dist.isLt
  have := limit.isLt
  change (4294967295 + dist.toNat) % 4294967296 < limit.toNat ↔ _
  omega

/-- `wasm32` `adler32_wasm128` 32-bit `usize` & `i32x4_dot_i16x8` non-overflow bounds:
    for `rem ≤ 2^31 - 1`, `blocks = min (rem / 16) 344`, `chunk_bytes = 16 * blocks ≤ 5504 ≤ 5552`:
    1. All byte offsets (`pairs * 32`, `chunk_bytes`) fit in `u32` and `≤ rem`.
    2. Each `u16x8_extend_{low,high}_u8x16` lane is `≤ 255` and weight is `≤ 16`, so every
       signed `i16` product `≤ 4080 ≤ 32767` and every `i32x4_dot_i16x8` lane is `≤ 8160`
       (`d_lo + d_hi ≤ 11730` per lane).
    3. All 4-lane `u32x4` accumulators (`v_s1`, `v_s1_acc`, `v_s2`), horizontal sums, and
       chunk `new_s2` stay strictly `< 2^32`. -/
theorem wasm32_adler32_chunk_no_overflow
    (rem s1 s2 : Nat)
    (_hrem : rem ≤ wasm32IsizeMax)
    (hs1 : s1 < 65521) (hs2 : s2 < 65521) :
    let blocks := min (rem / 16) 344
    let chunk_bytes := 16 * blocks
    let pairs := blocks / 2
    let max_dot_lane := (16 + 15 + 8 + 7) * 255
    let max_s1_total := 4080 * blocks
    let max_s1_acc_total := 4080 * (blocks * (blocks - 1) / 2)
    let max_s2_w_total := 136 * 255 * blocks
    chunk_bytes ≤ rem ∧
    chunk_bytes ≤ 5552 ∧
    chunk_bytes ≤ wasm32UsizeMax ∧
    pairs * 32 ≤ chunk_bytes ∧
    max_dot_lane ≤ 11730 ∧
    max_dot_lane * blocks < 2 ^ 32 ∧
    max_s1_total < 2 ^ 32 ∧
    max_s1_acc_total < 2 ^ 32 ∧
    max_s2_w_total < 2 ^ 32 ∧
    s2 + s1 * chunk_bytes + 16 * max_s1_acc_total + max_s2_w_total < 2 ^ 32 := by
  intro blocks chunk_bytes pairs max_dot_lane max_s1_total max_s1_acc_total max_s2_w_total
  have hblocks : blocks ≤ 344 := Nat.min_le_right _ _
  have hblocks_rem : blocks ≤ rem / 16 := Nat.min_le_left _ _
  have htri : blocks * (blocks - 1) / 2 ≤ 344 * 343 / 2 := by
    have h1 : blocks * (blocks - 1) ≤ 344 * 343 := Nat.mul_le_mul hblocks (by omega)
    exact Nat.div_le_div_right h1
  have hs1c : s1 * chunk_bytes ≤ 65520 * 5504 := by
    have hcb : chunk_bytes ≤ 5504 := by omega
    exact Nat.mul_le_mul (by omega) hcb
  unfold wasm32IsizeMax wasm32UsizeMax at *
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, ?_⟩
  omega

/-- `wasm32` `zlib` fastloop margins (`FASTLOOP_IN_MARGIN = 32`, `FASTLOOP_OUT_MARGIN = 354`):
    for `src_len, dst_len ≤ 2^31 - 1`, `src_len - 32` and `dst_len - 354` never wrap in `u32`,
    and whenever `O < dst_len - 354`, `M ≤ O + 8`, `3 ≤ L ≤ 258`, the 32-byte wild-copy upper
    bound `M + 32 * ((L + 31) / 32)` fits in `dst_len ≤ 2^31 - 1 < 2^32`. -/
theorem wasm32_zlib_fastloop_margins_no_overflow
    (src_len dst_len O M L : Nat)
    (hsrc : src_len ≤ wasm32IsizeMax)
    (hdst : dst_len ≤ wasm32IsizeMax)
    (hO : O + fastloopOutMargin < dst_len)
    (hM : M ≤ O + 8)
    (hL : 3 ≤ L ∧ L ≤ 258) :
    src_len - fastloopInMargin ≤ wasm32UsizeMax ∧
    dst_len - fastloopOutMargin ≤ wasm32UsizeMax ∧
    M + 32 * ((L + 31) / 32) ≤ dst_len ∧
    M + 32 * ((L + 31) / 32) ≤ wasm32UsizeMax := by
  unfold wasm32IsizeMax wasm32UsizeMax fastloopInMargin fastloopOutMargin at *
  omega

/-- `wasm32` `copy_literals_long_wasm128`: for any `1 ≤ rem` whose 32-byte-rounded capacity
    `cap = 32 * ((rem + 31) / 32)` fits in `wasm32` `isize::MAX = 2^31 - 1`, `rem ≤ cap < 2^32`
    and every 32-byte iteration `j < (rem + 31) / 32` stays within `[0, cap]` without `u32` wrap. -/
theorem wasm32_zstd_copy_literals_long_no_overflow
    (rem j : Nat)
    (_hrem : 1 ≤ rem)
    (hcap : 32 * ((rem + 31) / 32) ≤ wasm32IsizeMax)
    (hj : j < (rem + 31) / 32) :
    let cap := 32 * ((rem + 31) / 32)
    rem ≤ cap ∧ cap ≤ wasm32UsizeMax ∧ 32 * j + 32 ≤ cap ∧ 32 * j + 32 ≤ wasm32UsizeMax := by
  unfold wasm32IsizeMax wasm32UsizeMax at *
  omega

/-- `wasm32` `execute_sequences_wasm128` 32-bit `usize` non-overflow for RFC 8878 sequence
    length additions: with `lit_pos ≤ lits_len ≤ 2^31 - 1`, `out_pos ≤ dst_len ≤ 2^31 - 1`,
    RFC 8878 `lit_len ≤ 131071`, and `match_len ≤ 131074`, none of `lit_pos + lit_len`,
    `out_pos + lit_len`, `out_pos + lit_len + match_len`, `lit_pos + 16`, or
    `lit_pos + lit_len + 32` can wrap a 32-bit `usize`. -/
theorem wasm32_zstd_seq_arith_no_overflow
    (lit_pos lits_len out_pos dst_len lit_len match_len : Nat)
    (hlp : lit_pos ≤ lits_len)
    (hll_buf : lits_len ≤ wasm32IsizeMax)
    (hop : out_pos ≤ dst_len)
    (hdl : dst_len ≤ wasm32IsizeMax)
    (hll : lit_len ≤ 131071)
    (hml : match_len ≤ 131074) :
    lit_pos + lit_len ≤ wasm32UsizeMax ∧
    out_pos + lit_len ≤ wasm32UsizeMax ∧
    out_pos + lit_len + match_len ≤ wasm32UsizeMax ∧
    lit_pos + 16 ≤ wasm32UsizeMax ∧
    lit_pos + lit_len + 32 ≤ wasm32UsizeMax := by
  unfold wasm32IsizeMax wasm32UsizeMax at *
  omega

/-- `wasm32` 4-stream Huffman (`huf_decode_4streams_{x1,x2}_wasm128`) 32-bit `usize`
    non-overflow: for `dst_len ≤ 2^31 - 1`, `in_len ≤ 2^31 - 1`, `part = (dst_len + 3) / 4`
    with `3 * part ≤ dst_len`, all stream offsets (`part`, `2 * part`, `3 * part`) and inner-loop
    iteration counts (`(in_len / 8) + 1`, `(dst_len / 5) + 1`) fit in `u32`. -/
theorem wasm32_zstd_huf4_no_overflow
    (dst_len in_len : Nat)
    (hdst : dst_len ≤ wasm32IsizeMax)
    (hin : in_len ≤ wasm32IsizeMax)
    (h3p : 3 * ((dst_len + 3) / 4) ≤ dst_len) :
    let part := (dst_len + 3) / 4
    part ≤ wasm32UsizeMax ∧
    2 * part ≤ wasm32UsizeMax ∧
    3 * part ≤ dst_len ∧
    in_len / 8 + 1 ≤ wasm32UsizeMax ∧
    dst_len / 5 + 1 ≤ wasm32UsizeMax := by
  unfold wasm32IsizeMax wasm32UsizeMax at *
  omega

/-! ## 2. 128-Bit `wasm128` Tile & `u8x16_swizzle` Wild-Copy Bounds -/

/-- For any `N ∈ {2, 4, 8, 16}` with plane lengths `P : Fin N → Nat`, minimum `P_min`,
    destination length `D`, and 16-element `wasm128` tile `t < min P_min (D / N) / 16`,
    each 16-byte `v128_load` stays within `[0, P b]` and the `16 * N`-byte interleaved
    `v128_store` stays within `[0, D]`. -/
theorem wasm128_unshuffle_planes_tile_bounds
    (N : Nat) (_hN : ValidWidth N)
    (P : Fin N → Nat) (P_min D t : Nat)
    (hmin : ∀ b : Fin N, P_min ≤ P b)
    (ht : t < min P_min (D / N) / 16) :
    let o := 16 * t
    (∀ b : Fin N, o + 16 ≤ P b) ∧ N * (o + 16) ≤ D := by
  intro o
  have h1 : o + 16 ≤ min P_min (D / N) := by omega
  have hP : o + 16 ≤ P_min := Nat.le_trans h1 (Nat.min_le_left _ _)
  have hD_div : o + 16 ≤ D / N := Nat.le_trans h1 (Nat.min_le_right _ _)
  have hD : N * (o + 16) ≤ D :=
    Nat.le_trans (Nat.mul_le_mul_left N hD_div) (Nat.mul_div_le D N)
  exact ⟨fun b => Nat.le_trans hP (hmin b), hD⟩

/-- `wasm128` `u8x16_swizzle` small-distance (`2 ≤ d < 16`) `zlib` wild-copy bounds
    (`copy_match_wasm128`):
    1. Every swizzle index `i % d` (`i < 16`) satisfies `i % d < d < 16`, so `u8x16_swizzle`
       only selects initialized match bytes `[0, d)` and never zeroes a lane.
    2. `step = smallDistStep d` satisfies `9 ≤ step ≤ 16`.
    3. Every 16-byte `v128_store` stays within `dst_end` inside `FASTLOOP_OUT_MARGIN = 354`. -/
theorem wasm128_zlib_copy_match_swizzle_bounds
    (O M L d i dst_end : Nat)
    (hO : O + fastloopOutMargin < dst_end)
    (hM : M ≤ O + 8)
    (hL : 3 ≤ L ∧ L ≤ 258)
    (hd : 2 ≤ d ∧ d < 16)
    (_hi : i < 16) :
    let step := smallDistStep d
    let n_stores := (L + step - 1) / step
    i % d < d ∧
    i % d < 16 ∧
    9 ≤ step ∧ step ≤ 16 ∧
    M + 16 ≤ dst_end ∧
    M + (n_stores - 1) * step + 16 ≤ dst_end := by
  have ⟨hstep_lo, hstep_hi⟩ := smallDistStep_bounds d hd.1 hd.2
  have hmod : i % d < d := Nat.mod_lt i (by omega)
  intro step n_stores
  have hlast : (n_stores - 1) * step < L := by
    have hpos : 0 < step := by omega
    have hns : 1 ≤ n_stores :=
      (Nat.le_div_iff_mul_le hpos).mpr (by omega)
    have hdiv : n_stores * step ≤ L + step - 1 := Nat.div_mul_le_self (L + step - 1) step
    have hsub : (n_stores - 1) * step + step = n_stores * step := by
      calc
        (n_stores - 1) * step + step = (n_stores - 1 + 1) * step := by
          rw [Nat.add_mul, Nat.one_mul]
        _ = n_stores * step := by rw [Nat.sub_add_cancel hns]
    omega
  unfold fastloopOutMargin at hO
  exact ⟨hmod, by omega, hstep_lo, hstep_hi, by omega, by omega⟩

/-- `wasm128` `zstd` sequence match wild-copy bounds (`execute_sequences_wasm128`):
    for `E = M + L` with `E + 64 ≤ block_limit` (`L ≥ 3`) and `2 ≤ d < 16`:
    both the 32-byte unrolled `v128_store` branch and the 16-byte `u8x16_swizzle` branch
    stay strictly within `block_limit`. -/
theorem wasm128_zstd_match_wild_copy_bounds
    (M L block_limit d_ptr d : Nat)
    (hL : 3 ≤ L)
    (hE : M + L + 64 ≤ block_limit)
    (hd_ptr : d_ptr < M + L)
    (hd : 2 ≤ d ∧ d < 16) :
    let E := M + L
    let step := smallDistStep d
    M + 32 ≤ block_limit ∧
    d_ptr + 32 ≤ block_limit ∧
    M + 16 ≤ block_limit ∧
    M + step + 16 ≤ block_limit ∧
    d_ptr + 16 ≤ block_limit ∧
    E + 31 < block_limit := by
  have ⟨_, hstep_hi⟩ := smallDistStep_bounds d hd.1 hd.2
  omega

end BloscProofs.Wasm128
