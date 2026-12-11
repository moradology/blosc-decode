/-!
# Zstandard FSE State-Transition & Sequence Reload Invariants

Formal machine-checked proofs for `src/zstd/simd.rs` and `src/zstd.rs`:
1. Unbounded FSE table-entry invariant: for any `L : Nat` (in particular `L ≤ 9`)
   and any `t` with `1 ≤ t < 2 * 2^L`, letting `h = Nat.log2 t`, `b = L - h`,
   `A = (t <<< b) - 2^L`: `2^L ≤ t <<< b` (no underflow) and `A + 2^b - 1 < 2^L`.
2. Unbounded `k`-step inductive invariant: starting from `state_0 < 2^L` and taking
   any `k : Nat` transitions with arbitrary bit-extractions `e_i < 2^b`,
   `state_k < 2^L`, proving mask-free FSE table loads never go out of bounds.
3. Kernel-checked `decide` verification of `FSE_NEXT_LUT` equivalence across all
   `0 ≤ L ≤ 9` and `1 ≤ t < 2 * 2^L` (covering all 1,979 valid `(L, t)` pairs for
   `5 ≤ L ≤ 9` and all 2,036 pairs for `0 ≤ L ≤ 9`).
4. Sequence backward-bitstream reload bound (`br_ptr ≥ 8`, `br_bits ≤ 64`).
-/

namespace BloscProofs.ZstdFse

/-! ## 1. Unbounded FSE State-Transition Entry Invariant -/

private theorem log2_le_of_lt_two_pow_succ {L t : Nat} (ht_hi : t < 2 * 2 ^ L) :
    Nat.log2 t ≤ L := by
  by_cases ht0 : t = 0
  · subst ht0; simp
  · have hpow : 2 ^ Nat.log2 t ≤ t := Nat.log2_self_le ht0
    have hlt : 2 ^ Nat.log2 t < 2 ^ (L + 1) := by
      have : 2 * 2 ^ L = 2 ^ (L + 1) := by rw [Nat.pow_succ, Nat.mul_comm]
      omega
    have hle : Nat.log2 t < L + 1 := (Nat.pow_lt_pow_iff_right (by omega : 1 < 2)).mp hlt
    omega

/-- For ANY table log `L : Nat` and any `t` with `1 ≤ t < 2 * 2^L`,
    with `h = Nat.log2 t`, `b = L - h`, and `A = (t <<< b) - 2^L`:
    1. `h ≤ L` (so `b = L - h` does not underflow),
    2. `2^L ≤ t <<< b` (so `A` does not underflow),
    3. `A + 2^b - 1 < 2^L` (so `A + e < 2^L` for every `e < 2^b`). -/
theorem fse_entry_bounds (L t : Nat) (ht_lo : 1 ≤ t) (ht_hi : t < 2 * 2 ^ L) :
    let h := Nat.log2 t
    let b := L - h
    let A := (t <<< b) - 2 ^ L
    h ≤ L ∧ 2 ^ L ≤ t <<< b ∧ A + 2 ^ b - 1 < 2 ^ L := by
  intro h b A
  have ht0 : t ≠ 0 := by omega
  have hh_le : h ≤ L := log2_le_of_lt_two_pow_succ ht_hi
  have hhb : h + b = L := Nat.add_sub_of_le hh_le
  have hpow_lo : 2 ^ h ≤ t := Nat.log2_self_le ht0
  have hpow_hi : t < 2 ^ (h + 1) := Nat.lt_log2_self
  have hshift : t <<< b = t * 2 ^ b := Nat.shiftLeft_eq t b
  have h2L : 2 ^ L = 2 ^ h * 2 ^ b := by rw [← Nat.pow_add, hhb]
  have hno_under : 2 ^ L ≤ t <<< b := by
    rw [hshift, h2L]
    exact Nat.mul_le_mul_right (2 ^ b) hpow_lo
  have hupper : (t + 1) * 2 ^ b ≤ 2 * 2 ^ L := by
    have h1 : t + 1 ≤ 2 ^ (h + 1) := hpow_hi
    have h2 : (t + 1) * 2 ^ b ≤ 2 ^ (h + 1) * 2 ^ b := Nat.mul_le_mul_right (2 ^ b) h1
    have h3 : 2 ^ (h + 1) * 2 ^ b = 2 * 2 ^ L := by
      rw [Nat.pow_succ, Nat.mul_comm (2 ^ h) 2, Nat.mul_assoc, ← Nat.pow_add, hhb]
    omega
  have h2b_pos : 1 ≤ 2 ^ b := Nat.one_le_pow b 2 (by omega)
  have hA_bound : A + 2 ^ b - 1 < 2 ^ L := by
    have : t * 2 ^ b + 2 ^ b = (t + 1) * 2 ^ b := by rw [Nat.succ_mul]
    have : A = t * 2 ^ b - 2 ^ L := by simp only [A, hshift]
    omega
  exact ⟨hh_le, hno_under, hA_bound⟩

/-- Specialization of `fse_entry_bounds` for Zstd sequence FSE logs (`L ≤ 9`). -/
theorem fse_entry_bounds_le9 (L t : Nat) (_hL : L ≤ 9) (ht_lo : 1 ≤ t) (ht_hi : t < 2 * 2 ^ L) :
    let h := Nat.log2 t
    let b := L - h
    let A := (t <<< b) - 2 ^ L
    h ≤ L ∧ 2 ^ L ≤ t <<< b ∧ A + 2 ^ b - 1 < 2 ^ L :=
  fse_entry_bounds L t ht_lo ht_hi

/-! ## 2. Unbounded `k`-Step FSE Inductive Invariant -/

/-- A validated FSE table of log `L`: every entry `(base, nbBits)` satisfies
    `base + 2^nbBits - 1 < 2^L`. -/
structure ValidFseTable (L : Nat) where
  base : Fin (2 ^ L) → Nat
  nbBits : Fin (2 ^ L) → Nat
  valid : ∀ s : Fin (2 ^ L), base s + 2 ^ nbBits s - 1 < 2 ^ L

/-- Single FSE transition preserves `state < 2^L` for any extracted bit value
    `e < 2^(nbBits state)`. -/
theorem fse_step_in_bounds {L : Nat} (tbl : ValidFseTable L)
    (state : Nat) (hs : state < 2 ^ L)
    (e : Nat) (he : e < 2 ^ tbl.nbBits ⟨state, hs⟩) :
    tbl.base ⟨state, hs⟩ + e < 2 ^ L := by
  have hval := tbl.valid ⟨state, hs⟩
  have hpos : 1 ≤ 2 ^ tbl.nbBits ⟨state, hs⟩ := Nat.one_le_pow _ 2 (by omega)
  omega

/-- Execute `k` FSE transitions starting from `state0`, given a bit-extraction
    oracle `extract step state nbBits` (returning a value `< 2^nbBits`).
    Returns the final state together with a proof that it stays `< 2^L`. -/
def fseRun {L : Nat} (tbl : ValidFseTable L)
    (extract : Nat → Nat → Nat → Nat)
    (hextract : ∀ step state nb, extract step state nb < 2 ^ nb)
    (state0 : Nat) (hs0 : state0 < 2 ^ L) : (k : Nat) → { s : Nat // s < 2 ^ L }
  | 0 => ⟨state0, hs0⟩
  | k + 1 =>
    let ⟨s, hs⟩ := fseRun tbl extract hextract state0 hs0 k
    let e := extract k s (tbl.nbBits ⟨s, hs⟩)
    let next := tbl.base ⟨s, hs⟩ + e
    have hnext : next < 2 ^ L :=
      fse_step_in_bounds tbl s hs e (hextract k s (tbl.nbBits ⟨s, hs⟩))
    ⟨next, hnext⟩

/-- Unbounded `k`-step induction: starting from any `state0 < 2^L` and taking ANY
    `k : Nat` transitions with arbitrary valid bit-extractions, `state_k < 2^L`. -/
theorem fse_inductive_in_bounds {L : Nat} (tbl : ValidFseTable L)
    (extract : Nat → Nat → Nat → Nat)
    (hextract : ∀ step state nb, extract step state nb < 2 ^ nb)
    (state0 : Nat) (hs0 : state0 < 2 ^ L) (k : Nat) :
    (fseRun tbl extract hextract state0 hs0 k).val < 2 ^ L :=
  (fseRun tbl extract hextract state0 hs0 k).property

/-! ## 3. Kernel-Checked `FSE_NEXT_LUT` Equivalence (`decide`) -/

/-- Exact `FSE_NEXT_LUT[t]` formula from `src/zstd.rs`:
    `(high_bit << 12) | ((t << (9 - high_bit)) - 512)`. -/
def fseNextLut (t : Nat) : Nat :=
  let hb := Nat.log2 t
  let base9 := (t <<< (9 - hb)) - 512
  base9 ||| (hb <<< 12)

/-- `nb_bits` decoded from `FSE_NEXT_LUT[t]` for table log `L ≤ 9`. -/
def lutNbBits (L t : Nat) : Nat :=
  L - (fseNextLut t >>> 12)

/-- `base` decoded from `FSE_NEXT_LUT[t]` for table log `L ≤ 9`. -/
def lutBase (L t : Nat) : Nat :=
  (fseNextLut t &&& 0x01FF) >>> (9 - L)

/-- Direct reference `nb_bits = L - log2 t`. -/
def refNbBits (L t : Nat) : Nat :=
  L - Nat.log2 t

/-- Direct reference `base = (t << (L - log2 t)) - 2^L`. -/
def refBase (L t : Nat) : Nat :=
  (t <<< (L - Nat.log2 t)) - (1 <<< L)

/-- Single `(L, t)` equivalence check. -/
def checkLutEntry (L t : Nat) : Bool :=
  lutNbBits L t == refNbBits L t &&
  lutBase L t == refBase L t &&
  decide (lutBase L t + (1 <<< lutNbBits L t) - 1 < (1 <<< L))

/-- Balanced binary-tree checker over `[lo, lo + 2^d)` (recursion depth `d ≤ 10`),
    keeping kernel `decide` fast and within default recursion limits. -/
def checkPow2 (L : Nat) : Nat → Nat → Bool
  | 0, lo => if lo = 0 then true else checkLutEntry L lo
  | d + 1, lo => checkPow2 L d lo && checkPow2 L d (lo + 2 ^ d)

/-- Check all `0 ≤ L ≤ maxL` and `1 ≤ t < 2^(L + 1)`. -/
def checkLutAll : Nat → Bool
  | 0 => checkPow2 0 1 0
  | L + 1 => checkPow2 (L + 1) (L + 2) 0 && checkLutAll L

/-- Kernel-checked `decide` proof that `FSE_NEXT_LUT` matches the direct formula
    and satisfies the FSE bounds for all `0 ≤ L ≤ 9` and all `1 ≤ t < 2 * 2^L`
    (all 2,036 pairs across `0 ≤ L ≤ 9`, including all 1,979 pairs for `5 ≤ L ≤ 9`). -/
theorem fse_next_lut_all_valid : checkLutAll 9 = true := by
  decide

/-- Count of valid `(L, t)` pairs for `5 ≤ L ≤ 9` is `63 + 127 + 255 + 511 + 1023 = 1979`. -/
theorem fse_next_lut_seq_pair_count :
    (2 * 2 ^ 5 - 1) + (2 * 2 ^ 6 - 1) + (2 * 2 ^ 7 - 1) +
    (2 * 2 ^ 8 - 1) + (2 * 2 ^ 9 - 1) = 1979 := by
  decide

private theorem checkPow2_spec {L d lo t : Nat}
    (h : checkPow2 L d lo = true) (ht0 : 1 ≤ t) (hlo : lo ≤ t) (hhi : t < lo + 2 ^ d) :
    checkLutEntry L t = true := by
  induction d generalizing lo with
  | zero =>
    simp only [checkPow2] at h
    have hteq : t = lo := by omega
    subst hteq
    have hne : t ≠ 0 := by omega
    simp [hne] at h
    exact h
  | succ k ih =>
    simp only [checkPow2, Bool.and_eq_true] at h
    by_cases hlt : t < lo + 2 ^ k
    · exact ih h.1 hlo hlt
    · have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by
        rw [Nat.pow_succ, Nat.mul_two]
      exact ih h.2 (by omega) (by omega)

private theorem checkLutAll_spec {maxL L : Nat}
    (h : checkLutAll maxL = true) (hL : L ≤ maxL) :
    checkPow2 L (L + 1) 0 = true := by
  induction maxL with
  | zero =>
    have : L = 0 := by omega
    subst this; exact h
  | succ k ih =>
    simp only [checkLutAll, Bool.and_eq_true] at h
    by_cases heq : L = k + 1
    · subst heq; exact h.1
    · exact ih h.2 (by omega)

/-- Quantified theorem lifted from the kernel-checked `decide` table:
    for EVERY `L ≤ 9` and EVERY `1 ≤ t < 2 * 2^L`, `FSE_NEXT_LUT[t]` yields
    exact `nb_bits`, exact `base`, and `base + 2^nb_bits - 1 < 2^L`. -/
theorem fse_next_lut_equiv (L t : Nat) (hL : L ≤ 9) (ht1 : 1 ≤ t) (ht2 : t < 2 * 2 ^ L) :
    lutNbBits L t = refNbBits L t ∧
    lutBase L t = refBase L t ∧
    lutBase L t + (1 <<< lutNbBits L t) - 1 < (1 <<< L) := by
  have hlog : checkPow2 L (L + 1) 0 = true :=
    checkLutAll_spec fse_next_lut_all_valid hL
  have hhi : t < 0 + 2 ^ (L + 1) := by
    rw [Nat.zero_add, Nat.pow_succ, Nat.mul_comm]
    exact ht2
  have hentry : checkLutEntry L t = true := checkPow2_spec hlog ht1 (Nat.zero_le t) hhi
  simp only [checkLutEntry, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hentry
  exact ⟨hentry.1.1, hentry.1.2, hentry.2⟩

/-! ## 4. Sequence Bitstream Backward-Reload Bound -/

/-- In `execute_sequences_avx2`, at every loop iteration:
    `p ≥ 8`, `p + 8 ≤ n` (`br_ptr <= bitstream.len() - 8`), and `bits ≤ 64`.
    Then `q = bits / 8 ≤ 8`, `p - q` does not underflow (`q ≤ p`),
    `p - q + 8 ≤ n` (8-byte reload is in bounds), and `bits % 8 ≤ 7`. -/
theorem seq_bitstream_reload_bound
    (p n bits : Nat)
    (hp8 : 8 ≤ p) (hpn : p + 8 ≤ n) (hbits : bits ≤ 64) :
    let q := bits / 8
    q ≤ 8 ∧ q ≤ p ∧ p - q + 8 ≤ n ∧ bits % 8 ≤ 7 := by
  omega

end BloscProofs.ZstdFse
