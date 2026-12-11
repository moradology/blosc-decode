/-!
# Zstandard 4-Stream Huffman (4X1 / 4X2) & Sequence Wild-Copy Invariants

Formal machine-checked proofs for `src/zstd/simd.rs` and `src/zstd.rs`:
1. Ceiling-division 4-lane partition (`P = (T + 3) / 4`): lane 3 (`R = T - 3 * P`)
   is always the shortest (`R ≤ P`), so `R ≥ 11 → P ≥ 11`.
2. Unbounded trip-count batching (`iters`) induction for BOTH 4X1 and 4X2 over
   arbitrary `j < iters`:
   - Input cursor `p_k - 7 * j ≥ 8` (never underflows `base + 8` on any iteration,
     and `p_k - 7 * (j + 1) ≥ 1` after reload),
   - 4X1 output `o + 5 * j + 5 ≤ R ≤ P`,
   - 4X2 output `o + 10 * j + 10 ≤ lane_len - 1` (≥ 1 byte slack).
3. Sentinel-bit `tzcnt` invariant: `b ≤ 7 → b + 4 * 11 ≤ 51 < 53`,
   `b + 5 * 11 ≤ 62 < 64`, `tz / 8 ≤ 7`, and `tz % 8 ≤ 7`.
4. Unbounded Zstd sequence wild-copy slack bounds for all `E + 64 ≤ block_limit`
   and `M ≥ 3` across all offset classes (`d ≥ 32`, `d = 1`, `step = 16`,
   `16 ≤ d < 32`, and other `2 ≤ d < 16`).
-/

namespace BloscProofs.ZstdHufAndSeq

/-! ## 1. Ceiling-Division 4-Lane Partition -/

/-- Ceiling-division lane size `P = (T + 3) / 4`: whenever `3 * P ≤ T`,
    the fourth lane `R = T - 3 * P` satisfies `R ≤ P` (so lane 3 is shortest)
    and `3 * P + R = T`. In particular `R ≥ 11 → P ≥ 11`. -/
theorem huf_lane_partition (T : Nat) (h3 : 3 * ((T + 3) / 4) ≤ T) :
    let P := (T + 3) / 4
    let R := T - 3 * P
    R ≤ P ∧ 3 * P + R = T ∧ (11 ≤ R → 11 ≤ P) := by
  omega

/-! ## 2. Unbounded Trip-Count Batching (`iters`) Induction (4X1 & 4X2) -/

/-- Input-cursor bound for arbitrary iteration `j < iters` where
    `iters ≤ (p - 8) / 8 + 1` and `p ≥ 8`:
    - Before iteration `j`'s reload: `p - 7 * j ≥ 8` (never underflows `base + 8`).
    - After iteration `j`'s reload (subtracting `≤ 7`): `p - 7 * (j + 1) ≥ 1 ≥ 0`
      (8-byte load at `p_next` stays `≥ base`). -/
theorem huf_batch_input_cursor_bound
    (p rem_p iters j : Nat)
    (hp8 : 8 ≤ p)
    (hrem : rem_p ≤ p - 8)
    (hiters : iters ≤ rem_p / 8 + 1)
    (hj : j < iters) :
    7 * j + 8 ≤ p ∧ 8 ≤ p - 7 * j ∧ 7 * (j + 1) + 1 ≤ p := by
  omega

/-- Inductive input-cursor trace: given arbitrary per-step byte consumptions
    `d : Nat → Nat` with `∀ i, d i ≤ 7`, after `j` steps from `p0`,
    `cursor(j) ≥ p0 - 7 * j`. -/
def cursorAfter (p0 : Nat) (d : Nat → Nat) : Nat → Nat
  | 0 => p0
  | j + 1 => cursorAfter p0 d j - d j

theorem cursorAfter_ge (p0 : Nat) (d : Nat → Nat) (hd : ∀ i, d i ≤ 7) (j : Nat) :
    p0 - 7 * j ≤ cursorAfter p0 d j := by
  induction j with
  | zero => simp [cursorAfter]
  | succ k ih =>
    simp only [cursorAfter]
    have hdk : d k ≤ 7 := hd k
    omega

/-- Full inductive input-cursor safety for both 4X1 and 4X2: for ANY `j < iters`
    and ANY per-step consumptions `d i ≤ 7`, `cursorAfter p0 d j ≥ 8` and
    `cursorAfter p0 d (j + 1) ≥ 1`. -/
theorem huf_batch_input_cursor_inductive
    (p0 rem_p iters j : Nat) (d : Nat → Nat)
    (hp8 : 8 ≤ p0)
    (hrem : rem_p ≤ p0 - 8)
    (hiters : iters ≤ rem_p / 8 + 1)
    (hd : ∀ i, d i ≤ 7)
    (hj : j < iters) :
    8 ≤ cursorAfter p0 d j ∧ 1 ≤ cursorAfter p0 d (j + 1) := by
  have h1 := cursorAfter_ge p0 d hd j
  have h2 := cursorAfter_ge p0 d hd (j + 1)
  have hb := huf_batch_input_cursor_bound p0 rem_p iters j hp8 hrem hiters hj
  omega

/-- 4X1 output bound for arbitrary `j < iters`:
    with `o ≤ R - 5`, `R ≤ P`, and `iters ≤ (R - 5 - o) / 5 + 1`,
    every iteration `j < iters` writes 5 bytes ending at `o + 5 * j + 5 ≤ R ≤ P`. -/
theorem huf_4x1_output_bound
    (o R P iters j : Nat)
    (hR5 : 5 ≤ R) (hRP : R ≤ P)
    (ho : o ≤ R - 5)
    (hiters : iters ≤ (R - 5 - o) / 5 + 1)
    (hj : j < iters) :
    o + 5 * j + 5 ≤ R ∧ o + 5 * j + 5 ≤ P := by
  omega

/-- Inductive output-cursor trace for 4X2: each iteration executes 5 `step_x2!`
    calls advancing `o` by `a i ≤ 10` bytes (`1` or `2` per call). -/
def outAfter (o0 : Nat) (a : Nat → Nat) : Nat → Nat
  | 0 => o0
  | j + 1 => outAfter o0 a j + a j

theorem outAfter_le (o0 : Nat) (a : Nat → Nat) (ha : ∀ i, a i ≤ 10) (j : Nat) :
    outAfter o0 a j ≤ o0 + 10 * j := by
  induction j with
  | zero => simp [outAfter]
  | succ k ih =>
    simp only [outAfter]
    have hak : a k ≤ 10 := ha k
    omega

/-- 4X2 output bound for arbitrary `j < iters`:
    with `lane_len ≥ 11`, `o ≤ lane_len - 11`, `rem_o ≤ lane_len - 11 - o`,
    and `iters ≤ rem_o / 16 + 1`, every iteration `j < iters` satisfies
    `o + 10 * j + 10 ≤ lane_len - 1` (at least 1 byte slack inside `lane_len`). -/
theorem huf_4x2_output_bound
    (o lane_len rem_o iters j : Nat)
    (hlen : 11 ≤ lane_len)
    (ho : o ≤ lane_len - 11)
    (hrem : rem_o ≤ lane_len - 11 - o)
    (hiters : iters ≤ rem_o / 16 + 1)
    (hj : j < iters) :
    o + 10 * j + 10 ≤ lane_len - 1 ∧ o + 10 * j + 10 < lane_len := by
  omega

/-- Full inductive 4X2 output safety: for ANY `j < iters` and ANY per-step
    advances `a i ≤ 10`, the 5 unaligned 2-byte stores in iteration `j` end at
    `≤ outAfter o0 a j + 10 ≤ lane_len - 1` (≥ 1 byte slack). -/
theorem huf_4x2_output_inductive
    (o0 lane_len rem_o iters j : Nat) (a : Nat → Nat)
    (hlen : 11 ≤ lane_len)
    (ho : o0 ≤ lane_len - 11)
    (hrem : rem_o ≤ lane_len - 11 - o0)
    (hiters : iters ≤ rem_o / 16 + 1)
    (ha : ∀ i, a i ≤ 10)
    (hj : j < iters) :
    outAfter o0 a j + 10 ≤ lane_len - 1 := by
  have hle := outAfter_le o0 a ha j
  have hb := huf_4x2_output_bound o0 lane_len rem_o iters j hlen ho hrem hiters hj
  omega

/-! ## 3. Sentinel-Bit `tzcnt` Invariant -/

/-- Starting with initial shift `b ≤ 7` and executing 5 Huffman table steps each
    consuming `c_i ≤ 11` bits:
    - After 4 steps, the sentinel bit is at position `≤ 51 < 53` (strictly below
      the top 11-bit lookup window `[53..63]` of the 5th step).
    - After 5 steps, `tz = b + c1 + c2 + c3 + c4 + c5 ≤ 62 < 64` (sentinel bit
      is never shifted out of the 64-bit register).
    - Reload byte step `tz / 8 ≤ 7` and next residual bit offset `tz % 8 ≤ 7`. -/
theorem huf_sentinel_tzcnt_invariant
    (b c1 c2 c3 c4 c5 : Nat)
    (hb : b ≤ 7)
    (hc1 : c1 ≤ 11) (hc2 : c2 ≤ 11) (hc3 : c3 ≤ 11) (hc4 : c4 ≤ 11) (hc5 : c5 ≤ 11) :
    let tz4 := b + c1 + c2 + c3 + c4
    let tz5 := tz4 + c5
    tz4 ≤ 51 ∧ tz4 < 53 ∧
    tz5 ≤ 62 ∧ tz5 < 64 ∧
    tz5 / 8 ≤ 7 ∧ tz5 % 8 ≤ 7 := by
  omega

/-! ## 4. Zstd Sequence Wild-Copy Slack Bounds -/

/-- Unbounded Zstd sequence wild-copy bound for `d ≥ 32`, `d = 1`, and `step = 16`
    (`d ∈ {2, 4, 8}`): for ANY `H`, ANY `M ≥ 3`, `E = H + M`, and `E + 64 ≤ block_limit`:
    `H + 64 * ((M + 63) / 64) ≤ E + 63 < block_limit` (≥ 1 byte slack). -/
theorem zstd_wildcopy_64_bound
    (H M block_limit : Nat)
    (_hM : 3 ≤ M)
    (hlim : H + M + 64 ≤ block_limit) :
    let E := H + M
    H + 64 * ((M + 63) / 64) ≤ E + 63 ∧
    H + 64 * ((M + 63) / 64) < block_limit := by
  omega

/-- Unbounded Zstd sequence wild-copy bound for `16 ≤ d < 32`:
    for ANY `H`, ANY `M ≥ 3`, `E = H + M`, and `E + 64 ≤ block_limit`:
    `H + max 32 (16 * ((M + 15) / 16)) ≤ E + 29 < block_limit` (≥ 35 bytes slack). -/
theorem zstd_wildcopy_16_31_bound
    (H M block_limit : Nat)
    (_hM : 3 ≤ M)
    (hlim : H + M + 64 ≤ block_limit) :
    let E := H + M
    H + max 32 (16 * ((M + 15) / 16)) ≤ E + 29 ∧
    E + 29 + 35 ≤ block_limit ∧
    H + max 32 (16 * ((M + 15) / 16)) < block_limit := by
  omega

/-- Unbounded Zstd sequence wild-copy bound for other `2 ≤ d < 16`
    (`s = d * (16 / d) > 0`): for ANY `H`, ANY `M ≥ 3`, `E = H + M`, and
    `E + 64 ≤ block_limit`:
    `H + s * ((M - 1) / s) + 16 ≤ E + 15 < block_limit` (≥ 49 bytes slack). -/
theorem zstd_wildcopy_small_dist_bound
    (H M s block_limit : Nat)
    (_hs : 0 < s)
    (_hM : 3 ≤ M)
    (hlim : H + M + 64 ≤ block_limit) :
    let E := H + M
    H + s * ((M - 1) / s) + 16 ≤ E + 15 ∧
    E + 15 + 49 ≤ block_limit ∧
    H + s * ((M - 1) / s) + 16 < block_limit := by
  have hmul : s * ((M - 1) / s) ≤ M - 1 := Nat.mul_div_le (M - 1) s
  omega

end BloscProofs.ZstdHufAndSeq
