/-!
# Shuffle & Bitshuffle SIMD Pointer-Bounds Invariants

Formal machine-checked proofs for `src/shuffle/simd.rs` and `src/shuffle.rs`:
1. Byte-unshuffle 32-element AVX2 tile bounds (`unshuffle_planes_{2,4,8,16}_avx2`)
   for arbitrary plane lengths and destination size `D`, including exact 0-byte slack
   and scalar-tail bounds.
2. Bitshuffle 32-group AVX2 tiled bounds (`transpose_bit_tile32_avx2`,
   `transpose_bit_plane_avx2`, `unbitshuffle_tiled_planes_avx2`) for arbitrary
   group count `G`, element width `N ∈ {2, 4, 8, 16}`, and destination size `D`,
   plus the remainder bound `8 * (G % 32) ≤ 248 < 256`.
-/

namespace BloscProofs.Shuffle

/-- Supported fixed SIMD element widths for byte- and bit-unshuffle. -/
def ValidWidth (N : Nat) : Prop :=
  N = 2 ∨ N = 4 ∨ N = 8 ∨ N = 16

theorem validWidth_pos {N : Nat} (hN : ValidWidth N) : 0 < N := by
  rcases hN with rfl | rfl | rfl | rfl <;> omega

/-! ## 1. Byte Unshuffle Tile Bounds -/

/-- For any positive element width `N`, plane minimum length `P_min`, destination
    length `D`, and chunk index `t < C / 32` where `C = min P_min (D / N)`,
    the 32-byte plane read at `o = 32 * t` stays in `[0, P_min]` and the
    `32 * N`-byte interleaved destination write stays in `[0, D]`. -/
theorem unshuffle_tile_bounds
    (N P_min D t : Nat) (_hN : 0 < N)
    (ht : t < min P_min (D / N) / 32) :
    let o := 32 * t
    o + 32 ≤ P_min ∧ N * (o + 32) ≤ D := by
  intro o
  have h1 : o + 32 ≤ min P_min (D / N) := by
    have : 32 * (t + 1) ≤ min P_min (D / N) := by omega
    omega
  have hP : o + 32 ≤ P_min := Nat.le_trans h1 (Nat.min_le_left _ _)
  have hD_div : o + 32 ≤ D / N := Nat.le_trans h1 (Nat.min_le_right _ _)
  have hD : N * (o + 32) ≤ D := by
    calc
      N * (o + 32) ≤ N * (D / N) := Nat.mul_le_mul_left N hD_div
      _ ≤ D := Nat.mul_div_le D N
  exact ⟨hP, hD⟩

/-- Specialization of `unshuffle_tile_bounds` to `N ∈ {2, 4, 8, 16}` with an
    explicit family of plane lengths `P : Fin N → Nat`. -/
theorem unshuffle_planes_tile_bounds
    (N : Nat) (hN : ValidWidth N)
    (P : Fin N → Nat) (P_min D t : Nat)
    (hmin : ∀ b : Fin N, P_min ≤ P b)
    (ht : t < min P_min (D / N) / 32) :
    let o := 32 * t
    (∀ b : Fin N, o + 32 ≤ P b) ∧ N * (o + 32) ≤ D := by
  have ⟨hP, hD⟩ := unshuffle_tile_bounds N P_min D t (validWidth_pos hN) ht
  exact ⟨fun b => Nat.le_trans hP (hmin b), hD⟩

/-- Processed AVX2 prefix `F = 32 * (C / 32)` satisfies `F ≤ C ≤ P_min` and
    `N * F ≤ N * C ≤ D`, so the scalar tail slice `dst[N * F .. N * C]` is valid. -/
theorem unshuffle_prefix_and_tail_bounds
    (N P_min D : Nat) (_hN : 0 < N) :
    let C := min P_min (D / N)
    let F := 32 * (C / 32)
    F ≤ C ∧ C ≤ P_min ∧ N * F ≤ N * C ∧ N * C ≤ D := by
  intro C F
  have hFC : F ≤ C := by omega
  have hCP : C ≤ P_min := Nat.min_le_left _ _
  have hCD : C ≤ D / N := Nat.min_le_right _ _
  have hNF : N * F ≤ N * C := Nat.mul_le_mul_left N hFC
  have hND : N * C ≤ D :=
    Nat.le_trans (Nat.mul_le_mul_left N hCD) (Nat.mul_div_le D N)
  exact ⟨hFC, hCP, hNF, hND⟩

/-- Exact 0-byte slack: when `D = 32 * N * k` (`k ≥ 1`) and `P_min ≥ 32 * k`,
    the last tile `t = k - 1` writes up to byte `N * (32 * t + 32) = D` exactly. -/
theorem unshuffle_tile_exact_zero_slack
    (N k P_min : Nat) (hN : 0 < N) (hk : 0 < k) (hP : 32 * k ≤ P_min) :
    let D := 32 * N * k
    let C := min P_min (D / N)
    let t := C / 32 - 1
    N * (32 * t + 32) = D := by
  have hdiv : 32 * N * k / N = 32 * k := by
    have hre : 32 * N * k = (32 * k) * N := by
      rw [Nat.mul_assoc, Nat.mul_comm N k, ← Nat.mul_assoc]
    rw [hre, Nat.mul_div_cancel _ hN]
  have hmin : min P_min (32 * k) = 32 * k := Nat.min_eq_right hP
  simp only [hdiv, hmin]
  have hsub : 32 * (32 * k / 32 - 1) + 32 = 32 * k := by omega
  rw [hsub]
  rw [Nat.mul_comm N (32 * k), Nat.mul_assoc, Nat.mul_comm k N, ← Nat.mul_assoc]

/-! ## 2. Bitshuffle Tiled Bounds -/

/-- Single bit-plane transpose (`transpose_bit_plane_avx2`): for any plane
    minimum `P_min`, output length `D`, and tile index `t < min P_min (D / 8) / 32`,
    each 32-byte plane read and 256-byte destination write stays in bounds. -/
theorem transpose_bit_plane_tile_bounds
    (P_min D t : Nat) (ht : t < min P_min (D / 8) / 32) :
    32 * t + 32 ≤ P_min ∧ 256 * t + 256 ≤ D := by
  omega

/-- Tiled bit-unshuffle (`unbitshuffle_tiled_planes_avx2`): for arbitrary group
    count `G`, element width `N ∈ {2, 4, 8, 16}`, destination size `D ≥ 8 * G * N`,
    tile index `j < G / 32`, and bit-plane index `b < 8`:
    1. Bit-plane read slice `[b * G + 32 * j, b * G + 32 * j + 32)` fits in `8 * G`.
    2. Output slice `[256 * N * j, 256 * N * (j + 1))` fits in `8 * G * N ≤ D`. -/
theorem bitshuffle_tiled_bounds
    (G N D j b : Nat) (hN : ValidWidth N)
    (hD : 8 * G * N ≤ D) (hj : j < G / 32) (hb : b < 8) :
    b * G + 32 * j + 32 ≤ 8 * G ∧ 256 * N * (j + 1) ≤ 8 * G * N ∧ 8 * G * N ≤ D := by
  have hjG : 32 * j + 32 ≤ G := by omega
  have hplane : b * G + 32 * j + 32 ≤ 8 * G := by
    have h1 : b * G + G ≤ 8 * G := by
      have : b + 1 ≤ 8 := hb
      calc
        b * G + G = (b + 1) * G := by rw [Nat.succ_mul]
        _ ≤ 8 * G := Nat.mul_le_mul_right G this
    omega
  have hout : 256 * N * (j + 1) ≤ 8 * G * N := by
    have hjG' : 32 * (j + 1) ≤ G := by omega
    have h8 : 8 * (32 * (j + 1)) ≤ 8 * G := Nat.mul_le_mul_left 8 hjG'
    have h8N : 8 * (32 * (j + 1)) * N ≤ 8 * G * N := Nat.mul_le_mul_right N h8
    have hre : 256 * N * (j + 1) = 8 * (32 * (j + 1)) * N := by
      rcases hN with rfl | rfl | rfl | rfl <;> omega
    omega
  exact ⟨hplane, hout, hD⟩

/-- Remainder group count `r = G % 32` occupies `8 * r ≤ 248 < 256` bytes per
    byte-plane, strictly fitting inside the 256-byte scratch tile `[[0u8; 256]; N]`. -/
theorem bitshuffle_remainder_bound (G : Nat) :
    let r := G % 32
    8 * r ≤ 248 ∧ 8 * r < 256 := by
  omega

/-- Remainder output slice `[256 * N * (G / 32), 256 * N * (G / 32) + 8 * (G % 32) * N)`
    ends at exactly `8 * G * N ≤ D`. -/
theorem bitshuffle_remainder_output_exact
    (G N D : Nat) (hD : 8 * G * N ≤ D) :
    256 * N * (G / 32) + 8 * (G % 32) * N = 8 * G * N ∧ 8 * G * N ≤ D := by
  have hdiv : 32 * (G / 32) + G % 32 = G := Nat.div_add_mod G 32
  have h1 : 256 * N * (G / 32) + 8 * (G % 32) * N = 8 * (32 * (G / 32) + G % 32) * N := by
    have ha : 256 * N * (G / 32) = 8 * (32 * (G / 32)) * N := by
      calc
        256 * N * (G / 32) = (8 * 32) * N * (G / 32) := by rfl
        _ = 8 * 32 * (G / 32) * N := by
          rw [Nat.mul_assoc (8 * 32) N (G / 32), Nat.mul_comm N (G / 32), ← Nat.mul_assoc]
        _ = 8 * (32 * (G / 32)) * N := by rw [Nat.mul_assoc 8 32 (G / 32)]
    rw [ha, ← Nat.add_mul, ← Nat.mul_add]
  rw [h1, hdiv]
  exact ⟨rfl, hD⟩

end BloscProofs.Shuffle
