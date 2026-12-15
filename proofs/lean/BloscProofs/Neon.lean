import BloscProofs.Shuffle
import BloscProofs.Zlib

/-!
# ARM64 (`aarch64`) NEON Pointer-Bounds & Arithmetic Invariants

Formal machine-checked proofs for `src/shuffle/simd_neon.rs`, `src/zlib/simd_neon.rs`,
and `src/zstd/simd_neon.rs`:
1. 16-element NEON byte-unshuffle tile decomposition, plane bounds, scalar-tail bounds,
   and exact 0-byte slack for `elem_size ∈ {2, 4, 8, 16}`, plus 16-group NEON bitshuffle
   tile bounds and remainder bound `8 * (G % 16) ≤ 120 < 128`.
2. NEON Adler-32 chunk non-overflow bounds (at most 172 rows, 5504 ≤ 5552 bytes):
   `uint16x8_t` column sums (`≤ 43860 ≤ 65535`), `uint32x4_t` lane and horizontal
   `vaddvq_u32` sums (`< 2^32`), and chunk `new_s2 < 2^32`.
3. NEON `zlib` 16B/32B wild-copy bounds (`copy_match_neon`) across all distance classes
   (`dist ≥ 16`, `dist = 1`, `2 ≤ dist < 16` with `SMALL_DIST_STEP`) inside
   `FASTLOOP_OUT_MARGIN = 354`.
4. NEON `zstd` 16B/32B literal and match wild-copy bounds (`copy_literals_long_neon`,
   `execute_sequences_neon`) inside the 64-byte output slack margin.
-/

namespace BloscProofs.Neon

open BloscProofs.Shuffle (ValidWidth validWidth_pos)
open BloscProofs.Zlib (fastloopOutMargin smallDistStep smallDistStep_bounds)

/-! ## 1. 16-Element NEON Shuffle & Bitshuffle Tile Bounds -/

/-- For any positive element width `N`, plane minimum length `P_min`, destination length `D`,
    and 16-element NEON chunk index `t < min P_min (D / N) / 16`:
    the 16-byte plane read at `o = 16 * t` stays in `[0, P_min]` (last read `16 * t + 15 < P_min`)
    and the `16 * N`-byte interleaved destination write stays in `[0, D]`. -/
theorem neon_unshuffle_tile_bounds
    (N P_min D t : Nat) (_hN : 0 < N)
    (ht : t < min P_min (D / N) / 16) :
    let o := 16 * t
    o + 15 < P_min ∧ o + 16 ≤ P_min ∧ N * (o + 16) ≤ D := by
  intro o
  have h1 : o + 16 ≤ min P_min (D / N) := by
    have : 16 * (t + 1) ≤ min P_min (D / N) := by omega
    omega
  have hP : o + 16 ≤ P_min := Nat.le_trans h1 (Nat.min_le_left _ _)
  have hD_div : o + 16 ≤ D / N := Nat.le_trans h1 (Nat.min_le_right _ _)
  have hD : N * (o + 16) ≤ D := by
    calc
      N * (o + 16) ≤ N * (D / N) := Nat.mul_le_mul_left N hD_div
      _ ≤ D := Nat.mul_div_le D N
  exact ⟨by omega, hP, hD⟩

/-- Specialization of `neon_unshuffle_tile_bounds` to `N ∈ {2, 4, 8, 16}` with an
    explicit family of plane lengths `P : Fin N → Nat`. -/
theorem neon_unshuffle_planes_tile_bounds
    (N : Nat) (hN : ValidWidth N)
    (P : Fin N → Nat) (P_min D t : Nat)
    (hmin : ∀ b : Fin N, P_min ≤ P b)
    (ht : t < min P_min (D / N) / 16) :
    let o := 16 * t
    (∀ b : Fin N, o + 16 ≤ P b) ∧ N * (o + 16) ≤ D := by
  have ⟨_, hP, hD⟩ := neon_unshuffle_tile_bounds N P_min D t (validWidth_pos hN) ht
  exact ⟨fun b => Nat.le_trans hP (hmin b), hD⟩

/-- 16-element NEON prefix/tail decomposition: `C = 16 * (C / 16) + C % 16`,
    `F ≤ C ≤ P_min`, and `N * F ≤ N * C ≤ D`. -/
theorem neon_unshuffle_prefix_and_tail_bounds
    (N P_min D : Nat) (_hN : 0 < N) :
    let C := min P_min (D / N)
    let F := 16 * (C / 16)
    C = F + C % 16 ∧ F ≤ C ∧ C ≤ P_min ∧ N * F ≤ N * C ∧ N * C ≤ D := by
  intro C F
  have hdecomp : C = F + C % 16 := by omega
  have hFC : F ≤ C := by omega
  have hCP : C ≤ P_min := Nat.min_le_left _ _
  have hCD : C ≤ D / N := Nat.min_le_right _ _
  have hNF : N * F ≤ N * C := Nat.mul_le_mul_left N hFC
  have hND : N * C ≤ D :=
    Nat.le_trans (Nat.mul_le_mul_left N hCD) (Nat.mul_div_le D N)
  exact ⟨hdecomp, hFC, hCP, hNF, hND⟩

/-- Exact 0-byte slack for NEON unshuffle: when `D = 16 * N * k` (`k ≥ 1`) and
    `P_min ≥ 16 * k`, the last tile `t = C / 16 - 1` writes up to `D` exactly. -/
theorem neon_unshuffle_tile_exact_zero_slack
    (N k P_min : Nat) (hN : 0 < N) (hk : 0 < k) (hP : 16 * k ≤ P_min) :
    let D := 16 * N * k
    let C := min P_min (D / N)
    let t := C / 16 - 1
    N * (16 * t + 16) = D := by
  have hdiv : 16 * N * k / N = 16 * k := by
    have hre : 16 * N * k = (16 * k) * N := by
      rw [Nat.mul_assoc, Nat.mul_comm N k, ← Nat.mul_assoc]
    rw [hre, Nat.mul_div_cancel _ hN]
  have hmin : min P_min (16 * k) = 16 * k := Nat.min_eq_right hP
  simp only [hdiv, hmin]
  have hsub : 16 * (16 * k / 16 - 1) + 16 = 16 * k := by omega
  rw [hsub]
  rw [Nat.mul_comm N (16 * k), Nat.mul_assoc, Nat.mul_comm k N, ← Nat.mul_assoc]

/-- Single bit-plane NEON transpose (`transpose_bit_plane_neon`): for any plane minimum
    `P_min`, output length `D`, and tile index `t < min P_min (D / 8) / 16`,
    each 16-byte plane read and 128-byte destination write stays in bounds. -/
theorem neon_transpose_bit_plane_tile_bounds
    (P_min D t : Nat) (ht : t < min P_min (D / 8) / 16) :
    16 * t + 16 ≤ P_min ∧ 128 * t + 128 ≤ D := by
  omega

/-- Tiled NEON bit-unshuffle (`unbitshuffle_tiled_planes_neon`): for arbitrary group
    count `G`, element width `N ∈ {2, 4, 8, 16}`, destination size `D ≥ 8 * G * N`,
    tile index `j < G / 16`, and bit-plane index `b < 8`:
    1. Bit-plane read `[b * G + 16 * j, b * G + 16 * j + 16)` fits in `8 * G`.
    2. Output slice `[128 * N * j, 128 * N * (j + 1))` fits in `8 * G * N ≤ D`.
    3. Remainder bytes per plane `8 * (G % 16) ≤ 120 < 128` fit inside the 128-byte stack tile. -/
theorem neon_bitshuffle_tiled_bounds
    (G N D j b : Nat) (hN : ValidWidth N)
    (hD : 8 * G * N ≤ D) (hj : j < G / 16) (hb : b < 8) :
    b * G + 16 * j + 16 ≤ 8 * G ∧
    128 * N * (j + 1) ≤ 8 * G * N ∧
    8 * G * N ≤ D ∧
    8 * (G % 16) ≤ 120 ∧ 120 < 128 := by
  have hjG : 16 * j + 16 ≤ G := by omega
  have hplane : b * G + 16 * j + 16 ≤ 8 * G := by
    have h1 : b * G + G ≤ 8 * G := by
      have : b + 1 ≤ 8 := hb
      calc
        b * G + G = (b + 1) * G := by rw [Nat.succ_mul]
        _ ≤ 8 * G := Nat.mul_le_mul_right G this
    omega
  have hout : 128 * N * (j + 1) ≤ 8 * G * N := by
    have hjG' : 16 * (j + 1) ≤ G := by omega
    have hmul : 8 * (16 * (j + 1)) * N ≤ 8 * G * N :=
      Nat.mul_le_mul_right N (Nat.mul_le_mul_left 8 hjG')
    have hEq : 128 * N * (j + 1) = 8 * (16 * (j + 1)) * N := by
      rcases hN with rfl | rfl | rfl | rfl <;> omega
    omega
  exact ⟨hplane, hout, hD, by omega, by omega⟩

/-- Remainder group count `r = G % 16` occupies `8 * r ≤ 120 < 128` bytes per
    byte-plane for ANY `G : Nat` (including `G < 16` with zero full tiles),
    fitting inside the 128-byte NEON stack scratch tile. -/
theorem neon_bitshuffle_remainder_bound (G : Nat) :
    let r := G % 16
    8 * r ≤ 120 ∧ 8 * r < 128 := by
  omega

/-! ## 2. NEON Adler-32 Chunk Non-Overflow Bounds -/

/-- Each pair of 16-byte blocks forms one row. Padding the first partial row with
    leading zeros bounds each column by 172 * 255. Each full row adds the preceding
    byte sum to the prefix accumulator. The final column weights sum to 32 * 33 / 2.
    The column sums fit in u16, and all horizontal sums and the combined Adler
    update fit in u32 before the modular reduction. -/
theorem neon_adler32_chunk_bounds
    (s1 s2 blocks : Nat)
    (hs1 : s1 < 65521) (hs2 : s2 < 65521)
    (hblocks : blocks ≤ 344) :
    let chunk_bytes := 16 * blocks
    let rows := (blocks + 1) / 2
    let max_column := 255 * rows
    let max_s1_total := 255 * chunk_bytes
    let max_s1_acc_total := (32 * 255) * (rows * (rows - 1) / 2)
    let max_s2_w_total := (32 * 33 / 2) * max_column
    chunk_bytes ≤ 5552 ∧
    max_column ≤ 65535 ∧
    max_s1_total < 2 ^ 32 ∧
    max_s1_acc_total < 2 ^ 32 ∧
    max_s2_w_total < 2 ^ 32 ∧
    s2 + s1 * chunk_bytes + 32 * max_s1_acc_total + max_s2_w_total < 2 ^ 32 := by
  intro chunk_bytes rows max_column max_s1_total max_s1_acc_total max_s2_w_total
  have hrows : rows ≤ 172 := by omega
  have htri : rows * (rows - 1) / 2 ≤ 172 * 171 / 2 := by
    have h1 : rows * (rows - 1) ≤ 172 * 171 :=
      Nat.mul_le_mul hrows (by omega)
    exact Nat.div_le_div_right h1
  have hs1c : s1 * chunk_bytes ≤ 65520 * 5504 := by
    have hcb : chunk_bytes ≤ 5504 := by omega
    exact Nat.mul_le_mul (by omega) hcb
  have h1 : chunk_bytes ≤ 5552 := by omega
  have h2 : max_column ≤ 65535 := by omega
  have h3 : max_s1_total < 2 ^ 32 := by omega
  have h4 : max_s1_acc_total < 2 ^ 32 := by omega
  have h5 : max_s2_w_total < 2 ^ 32 := by omega
  have h6 : s2 + s1 * chunk_bytes + 32 * max_s1_acc_total + max_s2_w_total < 2 ^ 32 := by omega
  exact ⟨h1, h2, h3, h4, h5, h6⟩

/-! ## 3. NEON `zlib` 16B/32B Wild-Copy Bounds (`copy_match_neon`) -/

/-- NEON `zlib` 32-byte unrolled match copy (`dist ≥ 16`, `dist = 1`, or `step = 16`):
    starting at `M ≤ O + 8` with `dst_end - O ≥ FASTLOOP_OUT_MARGIN + 1 = 355` and
    `3 ≤ L ≤ 258`, the 32-byte unrolled `vst1q_u8` pair loop writes at most
    `M + 32 * ((L + 31) / 32) ≤ O + 296 ≤ dst_end`. -/
theorem neon_zlib_copy_match_32b_bounds
    (O M L dst_end : Nat)
    (hO : O + fastloopOutMargin < dst_end)
    (hM : M ≤ O + 8)
    (hL : 3 ≤ L ∧ L ≤ 258) :
    M + 32 * ((L + 31) / 32) ≤ dst_end := by
  unfold fastloopOutMargin at hO
  omega

/-- NEON `zlib` overlapping `vqtbl1q_u8` match copy (`2 ≤ d < 16` with `step < 16`,
    so `9 ≤ step ≤ 15`): every 16-byte `vst1q_u8` store starting at `d_ptr < M + L`
    ends at `≤ M + (L - 1) + 16 ≤ O + 281 ≤ dst_end`. -/
theorem neon_zlib_copy_match_small_dist_bounds
    (O M L d dst_end : Nat)
    (hO : O + fastloopOutMargin < dst_end)
    (hM : M ≤ O + 8)
    (hL : 3 ≤ L ∧ L ≤ 258)
    (hd : 2 ≤ d ∧ d < 16) :
    let step := smallDistStep d
    let n_stores := (L + step - 1) / step
    9 ≤ step ∧ step ≤ 16 ∧
    M + 16 ≤ dst_end ∧
    M + (n_stores - 1) * step + 16 ≤ dst_end := by
  have ⟨hstep_lo, hstep_hi⟩ := smallDistStep_bounds d hd.1 hd.2
  intro step n_stores
  have hlast : (n_stores - 1) * step < L := by
    have hpos : 0 < step := by omega
    have hLpos : 0 < L := by omega
    have hns : 1 ≤ n_stores := by
      have : step ≤ L + step - 1 := by omega
      exact (Nat.le_div_iff_mul_le hpos).mpr (by omega)
    have hmul_le : (n_stores - 1) * step ≤ (L + step - 1) - step := by
      have hdiv : n_stores * step ≤ L + step - 1 := Nat.div_mul_le_self (L + step - 1) step
      have hsub : (n_stores - 1) * step + step = n_stores * step := by
        calc
          (n_stores - 1) * step + step = (n_stores - 1 + 1) * step := by
            rw [Nat.add_mul, Nat.one_mul]
          _ = n_stores * step := by rw [Nat.sub_add_cancel hns]
      omega
    omega
  unfold fastloopOutMargin at hO
  exact ⟨hstep_lo, hstep_hi, by omega, by omega⟩

/-! ## 4. NEON `zstd` Literal & Match Wild-Copy Bounds -/

/-- `copy_literals_long_neon`: for any `rem ≥ 1`, `cap = 32 * ((rem + 31) / 32)`
    matches `rem.div_ceil(32) * 32`, and every 32-byte iteration `j < (rem + 31) / 32`
    reads/writes `[32 * j, 32 * j + 32)` strictly inside `[0, cap]`. -/
theorem neon_zstd_copy_literals_long_bounds
    (rem j : Nat) (_hrem : 1 ≤ rem) (hj : j < (rem + 31) / 32) :
    let cap := 32 * ((rem + 31) / 32)
    rem ≤ cap ∧ 32 * j + 32 ≤ cap := by
  omega

/-- NEON `zstd` sequence match wild-copy bounds (`execute_sequences_neon`):
    for any `E = M + L` with `E + 64 ≤ block_limit` (`L ≥ 3`):
    1. 32-byte unrolled branch (`offset ≥ 16`, `offset = 1`, or `step = 16`):
       initial 32-byte store ends at `M + 32 ≤ E + 29 < block_limit`, and every
       loop iteration starting at `d < E` writes 32 bytes ending at `d + 32 ≤ E + 31 < block_limit`.
    2. 16-byte `vqtbl1q_u8` branch (`2 ≤ d < 16`, `9 ≤ step ≤ 15`):
       every 16-byte store starting at `d_ptr < E` ends at `d_ptr + 16 ≤ E + 15 < block_limit`. -/
theorem neon_zstd_match_wild_copy_bounds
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

end BloscProofs.Neon
