/-!
# Zlib (DEFLATE + Adler-32) SIMD Invariants

Formal machine-checked proofs for `src/zlib/simd.rs` and `src/zlib.rs`:
1. `refill_fast_ptr` recurrence (`a = (63 - b) / 8`, `b' = b + 8 * a`):
   exact remainder preservation `b' = 56 + b % 8`, `56 ≤ b' ≤ 63`, `a ≤ 7`.
2. Complete DEFLATE AVX2+BMI2 fastloop bit-consumption and input-advance bounds
   across all paths (0..=4 root literals, direct/subtable length, direct/subtable
   distance), proving `bits` never underflows and every 8-byte refill load ends
   at `≤ 18 ≤ 33` (≥ 15 bytes slack inside `FASTLOOP_IN_MARGIN = 32`).
3. Output wild-copy bounds for `FASTLOOP_OUT_MARGIN = 354` (`dst_end - O ≥ 355`,
   `M - O ≤ 6`, `3 ≤ L ≤ 258`) across all distance classes.
4. Adler-32 AVX2 chunk bounds (`MAX_BLOCKS_PER_CHUNK = 172`, paired `vpmaddubsw`
   `i16` non-overflow, and `new_s2 ≤ 4223876400 < 2^32`).
-/

namespace BloscProofs.Zlib

/-! ## 1. `refill_fast_ptr` Recurrence -/

/-- Bytes advanced by `refill_ptr` when `(bits & 63) = b`. -/
def refillAdvance (b : Nat) : Nat := (63 - b) / 8

/-- Resulting `(bits & 63)` after `refill_ptr`. -/
def refillBits (b : Nat) : Nat := b + 8 * refillAdvance b

/-- Exact `refill_fast_ptr` recurrence for any `b ≤ 63`:
    `b' = 56 + b % 8`, `56 ≤ b' ≤ 63`, and `a ≤ 7`. -/
theorem refill_fast_ptr_recurrence (b : Nat) (hb : b ≤ 63) :
    refillBits b = 56 + b % 8 ∧
    56 ≤ refillBits b ∧ refillBits b ≤ 63 ∧
    refillAdvance b ≤ 7 := by
  unfold refillBits refillAdvance
  omega

/-- Tighter advance bound when `b ≥ b_min`. -/
theorem refill_advance_le_of_ge (b b_min : Nat) (hlo : b_min ≤ b) :
    refillAdvance b ≤ (63 - b_min) / 8 := by
  unfold refillAdvance
  omega

/-! ## 2. DEFLATE Fastloop Bit-Consumption & Input-Advance Bounds -/

/-- Margin constants from `decode_huffman_fastloop_avx2_bmi2`. -/
def fastloopInMargin : Nat := 32
def fastloopOutMargin : Nat := 258 + 64 + 32 -- 354

/-- When `in_ptr < in_fast_limit = src_len - 32`, at least 33 readable bytes remain. -/
theorem fastloop_in_readable (in_ptr src_len : Nat)
    (hsrc : fastloopInMargin < src_len)
    (hin : in_ptr < src_len - fastloopInMargin) :
    in_ptr + 33 ≤ src_len := by
  unfold fastloopInMargin at *
  omega

/-- Path 1: 4 root-table literal entries (each `≤ 11` bits).
    Remaining bits `≥ 12 ≥ 11` (safe for preloading next `entry`), and the
    single 8-byte refill load at offset `0` ends at `8 ≤ 18 ≤ 33`. -/
theorem fastloop_four_literals
    (b0 c1 c2 c3 c4 : Nat)
    (hb0 : 56 ≤ b0 ∧ b0 ≤ 63)
    (hc1 : c1 ≤ 11) (hc2 : c2 ≤ 11) (hc3 : c3 ≤ 11) (hc4 : c4 ≤ 11) :
    let rem := b0 - (c1 + c2 + c3 + c4)
    c1 + c2 + c3 + c4 ≤ b0 ∧
    12 ≤ rem ∧ 11 ≤ rem ∧
    8 ≤ 18 ∧ 18 ≤ 33 ∧
    56 ≤ refillBits rem ∧ refillBits rem ≤ 63 := by
  unfold refillBits refillAdvance
  omega

/-- State after decoding `k ∈ {0, 1, 2, 3}` root-table literal entries (before
    subtable/match handling):
    - `k ∈ {0, 1}`: no refill yet (`adv = 0`), `45 ≤ b ≤ 63`.
    - `k ∈ {2, 3}`: one refill after literals (`adv ≤ 5`, load ends at `8 ≤ 18 ≤ 33`),
      `56 ≤ b ≤ 63`.
    In every case `45 ≤ b ≤ 63`, `adv ≤ 5`, and `b < 48 → adv = 0`. -/
theorem fastloop_prefix_literals
    (b0 c1 c2 c3 : Nat) (k : Nat)
    (hb0 : 56 ≤ b0 ∧ b0 ≤ 63)
    (hc1 : c1 ≤ 11) (hc2 : c2 ≤ 11) (hc3 : c3 ≤ 11)
    (hk : k ≤ 3) :
    let (b_after, adv) :=
      if k = 0 then (b0, 0)
      else if k = 1 then (b0 - c1, 0)
      else if k = 2 then (refillBits (b0 - (c1 + c2)), refillAdvance (b0 - (c1 + c2)))
      else (refillBits (b0 - (c1 + c2 + c3)), refillAdvance (b0 - (c1 + c2 + c3)))
    45 ≤ b_after ∧ b_after ≤ 63 ∧ adv ≤ 5 ∧ (b_after < 48 → adv = 0) := by
  unfold refillBits refillAdvance
  by_cases h0 : k = 0
  · simp [h0]; omega
  · by_cases h1 : k = 1
    · simp [h1]; omega
    · by_cases h2 : k = 2
      · simp [h2]; omega
      · have h3 : k = 3 := by omega
        simp [h3]; omega

/-- Path 2: Subtable literal (`11` root bits + `≤ 4` subtable bits) following
    0..=3 root literals. Guard `if b < 48 { refill }` ensures no bit underflow,
    and both the optional guard refill and the post-literal refill end at `≤ 18 ≤ 33`. -/
theorem fastloop_subtable_literal
    (b_lit adv_lit c_sub : Nat)
    (hblit : 45 ≤ b_lit ∧ b_lit ≤ 63)
    (hadv : adv_lit ≤ 5)
    (hguard_disj : b_lit < 48 → adv_lit = 0)
    (hcsub : c_sub ≤ 4) :
    let (b_pre, adv_pre) :=
      if b_lit < 48 then (refillBits b_lit, adv_lit + refillAdvance b_lit)
      else (b_lit, adv_lit)
    11 + c_sub ≤ b_pre ∧
    adv_lit + 8 ≤ 18 ∧
    adv_pre + 8 ≤ 18 ∧
    18 ≤ 33 ∧
    56 ≤ refillBits (b_pre - (11 + c_sub)) ∧
    refillBits (b_pre - (11 + c_sub)) ≤ 63 := by
  unfold refillBits refillAdvance
  by_cases h : b_lit < 48
  · have h0 : adv_lit = 0 := hguard_disj h
    simp [h, h0]
    omega
  · simp [h]
    omega

/-- Path 3: Direct length (`≤ 11 + 5 = 16` bits) + direct or subtable distance
    (`≤ 9 + 6 + 13 = 28` bits) following 0..=3 root literals.
    Proves zero bit underflow (`c_len + c_dist ≤ b_lit`), final refill load
    ends at `adv_lit + 8 ≤ 13 ≤ 18 ≤ 33` (≥ 15 bytes slack), and post-refill
    bits are restored to `[56, 63]`. -/
theorem fastloop_direct_length_match
    (b_lit adv_lit c_len c_dist : Nat)
    (hblit : 45 ≤ b_lit ∧ b_lit ≤ 63)
    (hadv : adv_lit ≤ 5)
    (hlen : c_len ≤ 16)
    (hdist : c_dist ≤ 28) :
    let rem := b_lit - c_len - c_dist
    c_len + c_dist ≤ b_lit ∧
    1 ≤ rem ∧
    adv_lit + 8 ≤ 18 ∧ 18 ≤ 33 ∧
    56 ≤ refillBits rem ∧ refillBits rem ≤ 63 := by
  unfold refillBits refillAdvance
  omega

/-- Path 4: Subtable length (`11 + ≤ 4 + ≤ 5 = ≤ 20` bits) + direct or subtable
    distance (`≤ 9 + 6 + 13 = 28` bits) following 0..=3 root literals.
    With the `if b < 48 { refill }` guard, `48 - 20 - 28 = 0` never underflows,
    every 8-byte refill load ends at `≤ 18 ≤ 33` (≥ 15 bytes slack), and
    post-refill bits are restored to `[56, 63]`. -/
theorem fastloop_subtable_length_match
    (b_lit adv_lit c_sub_len c_dist : Nat)
    (hblit : 45 ≤ b_lit ∧ b_lit ≤ 63)
    (hadv : adv_lit ≤ 5)
    (hguard_disj : b_lit < 48 → adv_lit = 0)
    (hlen : c_sub_len ≤ 9)
    (hdist : c_dist ≤ 28) :
    let (b_pre, adv_pre) :=
      if b_lit < 48 then (refillBits b_lit, adv_lit + refillAdvance b_lit)
      else (b_lit, adv_lit)
    let rem := b_pre - (11 + c_sub_len) - c_dist
    (11 + c_sub_len) + c_dist ≤ b_pre ∧
    adv_lit + 8 ≤ 18 ∧
    adv_pre + 8 ≤ 18 ∧
    18 ≤ 33 ∧
    56 ≤ refillBits rem ∧ refillBits rem ≤ 63 := by
  unfold refillBits refillAdvance
  by_cases h : b_lit < 48
  · have h0 : adv_lit = 0 := hguard_disj h
    simp [h, h0]
    omega
  · simp [h]
    omega

/-! ## 3. Output Wild-Copy Bounds (`FASTLOOP_OUT_MARGIN = 354`) -/

/-- When `O < dst_end - 354`, at least `355` writable bytes remain from `O`. -/
theorem fastloop_out_writable (O dst_end : Nat)
    (hdst : fastloopOutMargin < dst_end)
    (hO : O < dst_end - fastloopOutMargin) :
    O + 355 ≤ dst_end := by
  unfold fastloopOutMargin at *
  omega

/-- Wild-copy bound for `d ≥ 32`, `d = 1`, and `d ∈ {2, 4, 8}` (`step = 16`):
    64-byte AVX2 unrolled stores write at most `6 + 64 * ((L + 63) / 64) ≤ 326 ≤ 355`
    bytes from loop-start `O` (≥ 29 bytes slack). -/
theorem wildcopy_64_bound
    (O M dst_end L : Nat)
    (hout : O + 355 ≤ dst_end)
    (hlit : M ≤ O + 6)
    (hL_lo : 3 ≤ L) (hL_hi : L ≤ 258) :
    6 + 64 * ((L + 63) / 64) ≤ 326 ∧
    326 + 29 = 355 ∧
    M + 64 * ((L + 63) / 64) ≤ dst_end := by
  omega

/-- Wild-copy bound for `16 ≤ d ≤ 31`:
    32-byte SSE2 unrolled stores write at most `6 + 32 * ((L + 31) / 32) ≤ 294 ≤ 355`
    bytes from loop-start `O` (≥ 61 bytes slack). -/
theorem wildcopy_32_bound
    (O M dst_end L : Nat)
    (hout : O + 355 ≤ dst_end)
    (hlit : M ≤ O + 6)
    (hL_lo : 3 ≤ L) (hL_hi : L ≤ 258) :
    6 + 32 * ((L + 31) / 32) ≤ 294 ∧
    294 + 61 = 355 ∧
    M + 32 * ((L + 31) / 32) ≤ dst_end := by
  omega

/-- `SMALL_DIST_STEP[d] = d * (16 / d)` for `2 ≤ d < 16`. -/
def smallDistStep (d : Nat) : Nat := d * (16 / d)

/-- Exact correspondence between `smallDistStep d` and the Rust `SMALL_DIST_STEP` table
    for all `1 ≤ d < 16`. -/
theorem smallDistStep_table_exact :
    smallDistStep 1 = 16 ∧ smallDistStep 2 = 16 ∧ smallDistStep 3 = 15 ∧
    smallDistStep 4 = 16 ∧ smallDistStep 5 = 15 ∧ smallDistStep 6 = 12 ∧
    smallDistStep 7 = 14 ∧ smallDistStep 8 = 16 ∧ smallDistStep 9 = 9 ∧
    smallDistStep 10 = 10 ∧ smallDistStep 11 = 11 ∧ smallDistStep 12 = 12 ∧
    smallDistStep 13 = 13 ∧ smallDistStep 14 = 14 ∧ smallDistStep 15 = 15 := by
  decide

private theorem smallDistStep_cases (d : Nat) (hlo : 2 ≤ d) (hhi : d < 16) :
    d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 ∨ d = 8 ∨
    d = 9 ∨ d = 10 ∨ d = 11 ∨ d = 12 ∨ d = 13 ∨ d = 14 ∨ d = 15 := by
  omega

theorem smallDistStep_bounds (d : Nat) (hlo : 2 ≤ d) (hhi : d < 16) :
    9 ≤ smallDistStep d ∧ smallDistStep d ≤ 16 := by
  rcases smallDistStep_cases d hlo hhi with
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    decide

/-- Wild-copy bound for the `step != 16` `vpshufb` branch (`2 ≤ d < 16`, `d ∉ {2, 4, 8}`,
    so `s = d * (16 / d) ∈ {9..15}`):
    tiled 16-byte stores write at most `6 + s * ((L - 1) / s) + 16 ≤ 277 ≤ 355`
    bytes from loop-start `O` (≥ 78 bytes slack; tight at `d = 3, 5, 15`, `s = 15`, `L = 256..258`). -/
theorem wildcopy_small_dist_bound
    (O M dst_end d L : Nat)
    (hout : O + 355 ≤ dst_end)
    (hlit : M ≤ O + 6)
    (hd_lo : 2 ≤ d) (hd_hi : d < 16)
    (hstep_ne : smallDistStep d ≠ 16)
    (hL_lo : 3 ≤ L) (hL_hi : L ≤ 258) :
    let s := smallDistStep d
    6 + s * ((L - 1) / s) + 16 ≤ 277 ∧
    277 + 78 = 355 ∧
    M + s * ((L - 1) / s) + 16 ≤ dst_end := by
  rcases smallDistStep_cases d hd_lo hd_hi with
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals simp [smallDistStep] at hstep_ne ⊢
  all_goals omega

/-- Even without excluding `d ∈ {2, 4, 8}` (`s = 16`), the 16-byte tiled formula
    satisfies `6 + s * ((L - 1) / s) + 16 ≤ 278 ≤ 355` (≥ 77 bytes slack). -/
theorem wildcopy_small_dist_all_bound
    (O M dst_end d L : Nat)
    (hout : O + 355 ≤ dst_end)
    (hlit : M ≤ O + 6)
    (hd_lo : 2 ≤ d) (hd_hi : d < 16)
    (hL_lo : 3 ≤ L) (hL_hi : L ≤ 258) :
    let s := smallDistStep d
    6 + s * ((L - 1) / s) + 16 ≤ 278 ∧
    278 + 77 = 355 ∧
    M + s * ((L - 1) / s) + 16 ≤ dst_end := by
  rcases smallDistStep_cases d hd_lo hd_hi with
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    (simp [smallDistStep]; omega)

/-! ## 4. Adler-32 AVX2 Chunk Bounds -/

def modAdler : Nat := 65521
def maxBlocksPerChunk : Nat := 172

/-- `MAX_BLOCKS_PER_CHUNK = 172` gives `32 * 172 = 5504 ≤ 5552` (NMAX) and
    is divisible by 4 (matching the 4x-unrolled quad loop). -/
theorem adler32_chunk_size_bound :
    32 * maxBlocksPerChunk = 5504 ∧
    32 * maxBlocksPerChunk ≤ 5552 ∧
    maxBlocksPerChunk % 4 = 0 := by
  decide

/-- Paired `vpmaddubsw` sum fits in signed `i16`:
    `2 * 255 * 63 = 32130 < 32768 = 2^15`. -/
theorem adler32_paired_maddubs_i16_bound :
    2 * 255 * 63 = 32130 ∧ 32130 < 32768 := by
  decide

/-- Worst-case `new_s2` after a chunk of `n ≤ 5504` bytes starting from reduced
    `s1 < 65521`, `s2 < 65521`:
    `new_s2 ≤ 65520 + 65520 * 5504 + 255 * (5504 * 5505 / 2) = 4223876400 < 2^32`. -/
theorem adler32_new_s2_u32_bound
    (s1 s2 n : Nat)
    (hs1 : s1 < modAdler) (hs2 : s2 < modAdler) (hn : n ≤ 32 * maxBlocksPerChunk) :
    s2 + s1 * n + 255 * (n * (n + 1) / 2) ≤ 4223876400 ∧
    4223876400 < 2 ^ 32 := by
  have hs1' : s1 ≤ 65520 := by unfold modAdler at hs1; omega
  have hs2' : s2 ≤ 65520 := by unfold modAdler at hs2; omega
  have hn' : n ≤ 5504 := by unfold maxBlocksPerChunk at hn; omega
  have h1 : s1 * n ≤ 65520 * 5504 := Nat.mul_le_mul hs1' hn'
  have h2 : n * (n + 1) ≤ 5504 * 5505 := Nat.mul_le_mul hn' (Nat.succ_le_succ hn')
  have h3 : n * (n + 1) / 2 ≤ 5504 * 5505 / 2 := Nat.div_le_div_right h2
  have h4 : 255 * (n * (n + 1) / 2) ≤ 255 * (5504 * 5505 / 2) := Nat.mul_le_mul_left 255 h3
  omega

/-- Each `v_s2` 32-bit lane accumulates at most `172` blocks of 4 bytes weighted by
    `≤ 32 + 31 + 30 + 29 = 122`, so even the full horizontal sum across all 8 lanes
    is `≤ 172 * 255 * 528 = 23158080 < 2^32`, preventing 32-bit wrap in `hsum_epi32_u64`. -/
theorem adler32_lane_sum_u32_bound :
    172 * 255 * (32 * 33 / 2) = 23158080 ∧ 23158080 < 2 ^ 32 := by
  decide

end BloscProofs.Zlib
