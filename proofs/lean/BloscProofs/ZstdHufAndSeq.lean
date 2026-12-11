import BloscProofs.Zlib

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

/-- Normalization at entry can move the cursor back by at most one byte. -/
theorem huf_initial_load (p bits n : Nat) (hlen : 8 ≤ n) (hp : p ≤ n - 8)
    (hb : bits ≤ 8) :
    let back := if 8 ≤ p then bits / 8 else 0
    back ≤ p ∧ p - back + 8 ≤ n := by
  split <;> omega

/-- Every cursor from entry through exit stays below the initial load end.
    Index zero covers the initial and exit loads of an empty batch. The
    same invariant at exit supplies the upper bound for the next batch. -/
theorem huf_cursor_load_end (p n : Nat) (d : Nat → Nat) (hp : p + 8 ≤ n) (j : Nat) :
    cursorAfter p d j + 8 ≤ n := by
  induction j with
  | zero => exact hp
  | succ i ih =>
    simp only [cursorAfter]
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

/-- The actual machine-word lookup, valid before every step of either loop. -/
theorem huf_word_index (c : BitVec 64) : (c >>> 53).toNat < 2048 :=
  BitVec.toNat_ushiftRight_lt c 53 (by decide)

/-- The set low bit survives the initial shift and all subsequent shifts
    whose sum is s. Every lower bit is zero, so CTZ locates that very bit. -/
theorem huf_word_sentinel (w : BitVec 64) (b s : Nat) (h : b + s ≤ 62) :
    let c := ((w ||| 1#64) <<< b) <<< s
    c.ctz.toNat = b + s ∧ (c >>> 53).toNat < 2048 := by
  dsimp only
  rw [← BitVec.shiftLeft_add]
  let c := (w ||| 1#64) <<< (b + s)
  change c.ctz.toNat = b + s ∧ _
  have hbit : c.getLsbD (b + s) = true := by
    simp [c, show b + s < 64 by omega]
  have hnz : c ≠ 0 := by
    intro hz
    simp [hz] at hbit
  refine ⟨Nat.le_antisymm ?_ ?_, huf_word_index c⟩
  · apply Nat.le_of_not_gt
    intro hlt
    have := BitVec.getLsbD_false_of_lt_ctz hlt
    simp [hbit] at this
  · apply Nat.le_of_not_gt
    intro hlt
    have hfirst := BitVec.getLsbD_true_ctz_of_ne_zero hnz
    simp [c, BitVec.getLsbD_shiftLeft, hlt] at hfirst

/-- A packed Huffman entry contains the shift in its low byte. The x86
    wrapping shift uses the low six bits. The symbol and length fields
    above bit seven therefore do not change the shift. -/
theorem huf_packed_shift (payload shift : Nat) (hs : shift ≤ 11) :
    (payload * 256 + shift) % 64 = shift := by omega

/-- Five successive shifts place the sentinel exactly where the reload's
    trailing_zeros reads it; the resulting byte step and residual feed the
    cursor and next word, respectively. -/
theorem huf_five_word_steps (w : BitVec 64) (b s₁ s₂ s₃ s₄ s₅ : Nat)
    (hb : b ≤ 7) (h₁ : s₁ ≤ 11) (h₂ : s₂ ≤ 11) (h₃ : s₃ ≤ 11)
    (h₄ : s₄ ≤ 11) (h₅ : s₅ ≤ 11) :
    let c := ((((((w ||| 1#64) <<< b) <<< s₁) <<< s₂) <<< s₃) <<< s₄) <<< s₅
    c.ctz.toNat = b + s₁ + s₂ + s₃ + s₄ + s₅ ∧
      c.ctz.toNat / 8 ≤ 7 ∧ c.ctz.toNat % 8 ≤ 7 := by
  intro c
  have h := (huf_word_sentinel w (b + s₁ + s₂ + s₃ + s₄) s₅ (by omega)).1
  have heq : c.ctz.toNat = b + s₁ + s₂ + s₃ + s₄ + s₅ := by
    simpa only [c, BitVec.shiftLeft_add] using h
  omega

/-! ## 4. Zstd Sequence Wild-Copy Slack Bounds -/

/-- M is the match portion of E = O + L + M. Its positive lower bound
    excludes the saturated-zero case of block_limit.saturating_sub(64). -/
theorem zstd_fast_limit_slack (H M blockLimit : Nat) (hm : 3 ≤ M)
    (hg : H + M ≤ blockLimit - 64) : H + M + 64 ≤ blockLimit := by omega

/-- The padded path always transfers the first vector, even for L = 0.
    For L > 32 the helper starts one vector later and copies ceil((L-32)/32)
    more vectors. Bounds refer to the actual source and destination slices. -/
theorem zstd_padded_literals (p O L M litsLen buf blockLimit : Nat)
    (hsrc : p + L ≤ litsLen) (hpad : litsLen + 64 ≤ buf)
    (hm : 3 ≤ M) (hg : O + L + M ≤ blockLimit - 64) :
    p + 32 ≤ buf ∧ O + 32 ≤ blockLimit ∧
    (32 < L →
      let bytes := 32 * ((L - 32 + 31) / 32)
      L ≤ 32 + bytes ∧ p + 32 + bytes ≤ buf ∧ O + 32 + bytes ≤ blockLimit) := by
  have := zstd_fast_limit_slack (O + L) M blockLimit hm hg
  dsimp only
  omega

/-- Each helper iteration starts at 32*j < rem. Its load/store ends
    inside the rounded footprint, including the final partial vector. -/
theorem zstd_literal_loop_step (j rem : Nat) (h : 32 * j < rem) :
    32 * j + 32 ≤ 32 * ((rem + 31) / 32) ∧ 32 * ((rem + 31) / 32) ≤ rem + 31 := by
  omega

/-- With a raw literal slice Rust checks the 16-byte read, otherwise
    selects rounded 32-byte copies when there is source slack or copies
    exactly L bytes. A zero-length run may take the guarded 16-byte path. -/
theorem zstd_raw_literals (p O L M litsLen buf blockLimit : Nat)
    (hsrc : p + L ≤ litsLen) (hbuf : litsLen ≤ buf) (hm : 3 ≤ M)
    (hg : O + L + M ≤ blockLimit - 64) :
    let bytes := if L ≤ 16 ∧ p + 16 ≤ buf then 16
      else if 0 < L then (if p + L + 32 ≤ buf then 32 * ((L + 31) / 32) else L)
      else 0
    L ≤ bytes ∧ p + bytes ≤ buf ∧ O + bytes ≤ blockLimit := by
  have := zstd_fast_limit_slack (O + L) M blockLimit hm hg
  dsimp only
  split <;> (repeat' split) <;> omega

/-- The window specialization takes min(H, window), and the other takes H.
    A 32- or 16-byte read at offset j ends in the already written prefix
    for that substep. The short shuffle reads 16 allocated bytes and indexes
    an entire 16-byte row inside SMALL_DIST_SHUF. -/
theorem zstd_match_sources (dist : BitVec 64) (H window M blockLimit : Nat) (checkWindow : Bool)
    (hm : 3 ≤ M) (hg : H + M ≤ blockLimit - 64)
    (guard : (dist - 1).toNat < (if checkWindow then min H window else H))
    (hword : H < 2^64) :
    let d := dist.toNat
    let src := H - d
    src + d = H ∧ src < H ∧ src + 16 ≤ blockLimit ∧
    (∀ j width : Nat, j = 0 ∨ j < M → width ≤ d ∧ width ≤ 32 →
      src + j + width ≤ H + j ∧ src + j + 2*width ≤ H + j + width ∧
      src + j + width ≤ blockLimit ∧ src + j + 2*width ≤ blockLimit) ∧
    (¬ (32 ≤ d) → ¬ (16 ≤ d) → d ≠ 1 →
      2 ≤ d ∧ d < 16 ∧ 16 * d + 16 ≤ 16 * 16) := by
  let limit := if checkWindow then min H window else H
  have hlim : limit ≤ H := by dsimp [limit]; split <;> omega
  have heq : (BitVec.ofNat 64 limit).toNat = limit :=
    Nat.mod_eq_of_lt (by omega)
  have hw : dist - 1 < BitVec.ofNat 64 limit := by
    change (dist - 1).toNat < (BitVec.ofNat 64 limit).toNat
    simpa only [heq] using guard
  have hslack := zstd_fast_limit_slack H M blockLimit hm hg
  obtain ⟨hs, hp, hr, _, hrow⟩ := BloscProofs.Zlib.match_source_bounds
    dist (BitVec.ofNat 64 limit) H blockLimit hw (by omega) (by omega)
  exact ⟨hs, hp, hr, fun j width hj hw =>
    BloscProofs.Zlib.match_vector_reads H _ M j width blockLimit (by omega) hw hj hslack,
    fun h₁ h₂ h₃ => hrow h₁ h₃ h₂⟩

/-- Unbounded Zstd sequence wild-copy bound for `d ≥ 32` and `d = 1`: for ANY `H`, ANY `M ≥ 3`, `E = H + M`, and `E + 64 ≤ block_limit`:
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

/-- In the step=16 shuffle branch the first 32-byte store is unconditional,
    the second runs only for M > 32, then the loop writes 64 bytes per trip. -/
theorem zstd_shuffle_step16_stores (H M limit : Nat) (hm : 3 ≤ M)
    (hg : H + M ≤ limit - 64) :
    let bytes := if M ≤ 32 then 32 else 64 * ((M + 63) / 64)
    M ≤ bytes ∧ H + bytes ≤ limit := by
  have := zstd_fast_limit_slack H M limit hm hg
  dsimp only
  split <;> omega

end BloscProofs.ZstdHufAndSeq
