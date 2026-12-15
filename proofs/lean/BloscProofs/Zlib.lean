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

/-- Exact `u32` wrapping-subtraction preservation of the low-6-bit counter:
    when `bits` holds an arbitrary `u32` whose low 6 bits are `b = (bits &&& 63#32).toNat`
    and `entry` is a packed `u32` entry whose low byte `c = (entry &&& 255#32).toNat`
    satisfies `c ≤ b`, subtracting the full `u32` entry leaves `((bits - entry) &&& 63#32).toNat = b - c`. -/
theorem u32_wrapping_sub_mod64 (bits entry : BitVec 32)
    (hc : (entry &&& 255#32).toNat ≤ (bits &&& 63#32).toNat) :
    ((bits - entry) &&& 63#32).toNat = (bits &&& 63#32).toNat - (entry &&& 255#32).toNat := by
  have hbits := bits.isLt
  have hentry := entry.isLt
  simp only [BitVec.toNat_and, BitVec.toNat_sub, BitVec.toNat_ofNat] at hc ⊢
  change (4294967296 - entry.toNat + bits.toNat) % 4294967296 &&& (2 ^ 6 - 1) =
    (bits.toNat &&& (2 ^ 6 - 1)) - (entry.toNat &&& (2 ^ 8 - 1))
  have hc' : entry.toNat &&& (2 ^ 8 - 1) ≤ bits.toNat &&& (2 ^ 6 - 1) := hc
  simp only [Nat.and_two_pow_sub_one_eq_mod] at hc' ⊢
  omega

/-- Exact 6-bit bitwise equivalence of Rust's `refill_ptr` counter update:
    `((!bits) & 63) >> 3 = refillAdvance (bits & 63)` and
    `(bits | 56) & 63 = refillBits (bits & 63)` for all 64 low-6-bit states. -/
theorem refill_bitwise_mod64_equiv :
    ∀ b : BitVec 6,
      (b ||| 56#6).toNat = refillBits b.toNat ∧
      ((~~~b) >>> 3).toNat = refillAdvance b.toNat := by
  decide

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
    56 ≤ refillBits rem ∧ refillBits rem ≤ 63 ∧ refillAdvance rem ≤ 6 ∧
    b0 + 8 * refillAdvance rem = c1 + c2 + c3 + c4 + refillBits rem := by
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
    Proves zero bit underflow (`c_len + c_dist ≤ b_lit`), first post-match load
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
    the first post-match load ends at `≤ 18 ≤ 33`, and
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

/-- Bits consumed after the root table dispatch. A subtable entry has already
    had its root width removed from the packed entry's shift count. -/
inductive CodePath where
  | direct (code : Nat)
  | subtable (suffixBits : Nat)

def CodePath.cost (p : CodePath) (root extra : Nat) : Nat :=
  (match p with | .direct n => n | .subtable n => root + n) + extra

def CodePath.valid (p : CodePath) (root : Nat) : Prop :=
  match p with | .direct n => n ≤ root | .subtable n => n ≤ 15 - root

def CodePath.guardAdvance (p : CodePath) (b : Nat) : Nat :=
  match p with
  | .direct _ => 0
  | .subtable _ => if b < 48 then refillAdvance b else 0

/-- Tighter advance bound when `b ≥ b_min`. -/
theorem refill_advance_le_of_ge (b b_min : Nat) (hlo : b_min ≤ b) :
    refillAdvance b ≤ (63 - b_min) / 8 := by
  unfold refillAdvance
  omega

/-- One complete match iteration matching Rust's single post-match refill
    (`src/zlib/simd.rs:578–590`). The fourth root literal takes the separate
    continue path in `fastloop_four_literals`. Here `used` is the sum of the
    shifts of the preceding literal entries (each at most 11). Byte offsets are
    from the loop head: the post-match 8-byte refill reads at `a₁ + a₂`, ending
    at `≤ 13 ≤ 33` (≥ 20 bytes slack). When `rem < 11`, Rust refills before
    preloading the next 11-bit root entry; when `rem ≥ 11`, it preloads first. -/
theorem fastloop_match_refills
    (b₀ lextra dextra : Nat) (literals : List Nat) (len dist : CodePath)
    (hb : 56 ≤ b₀ ∧ b₀ ≤ 63) (hk : literals.length ≤ 3)
    (hc : ∀ c ∈ literals, c ≤ 11)
    (hl : len.valid 11) (hd : dist.valid 9) (hle : lextra ≤ 5) (hde : dextra ≤ 13) :
    let used := literals.sum
    let b := b₀ - used
    let a₁ := if 2 ≤ literals.length then refillAdvance b else 0
    let b₁ := b + 8 * a₁
    let a₂ := len.guardAdvance b₁
    let b₂ := b₁ + 8 * a₂
    let cost := len.cost 11 lextra + dist.cost 9 dextra
    let rem := b₂ - cost
    let preload := if rem < 11 then refillBits rem else rem
    used ≤ b₀ ∧ cost ≤ b₂ ∧
      8 ≤ 13 ∧ a₁ + 8 ≤ 13 ∧ a₁ + a₂ + 8 ≤ 13 ∧ 13 ≤ 33 ∧
      11 ≤ preload ∧ 56 ≤ refillBits rem ∧ refillBits rem ≤ 63 ∧
      b₀ + 8 * (a₁ + a₂ + refillAdvance rem) = used + cost + refillBits rem := by
  have hu : literals.sum ≤ 11 * literals.length := by
    clear hk
    induction literals with
    | nil => decide
    | cons c cs ih =>
      have head := hc c (by simp)
      have tail := ih (fun x hx => hc x (by simp [hx]))
      simp only [List.sum_cons, List.length_cons]
      omega
  have hd' : dist.cost 9 dextra ≤ 28 := by
    cases dist <;> simp [CodePath.valid, CodePath.cost] at * <;> omega
  generalize dist.cost 9 dextra = distCost at hd' ⊢
  cases len <;> simp only [CodePath.valid, CodePath.cost, CodePath.guardAdvance] at hl ⊢
  all_goals unfold refillBits refillAdvance
  all_goals split <;> (repeat' split) <;> omega

/-- The two root masks and the low-bit extraction used by BZHI in both
    subtables. The builder reserves a full power-of-two slice at each base. -/
theorem fastloop_table_indices (w llBase llBits dBase dBits : Nat)
    (hl : llBase + 2 ^ llBits ≤ 2560) (hd : dBase + 2 ^ dBits ≤ 768) :
    (w &&& (2^11 - 1)) < 2560 ∧ (w &&& (2^9 - 1)) < 768 ∧
    llBase + (w &&& (2^llBits - 1)) < 2560 ∧
    dBase + (w &&& (2^dBits - 1)) < 768 := by
  simp only [Nat.and_two_pow_sub_one_eq_mod]
  have := Nat.mod_lt w (Nat.two_pow_pos llBits)
  have := Nat.mod_lt w (Nat.two_pow_pos dBits)
  omega

/-- Successive unaligned stores begin at the sum of the preceding decoded
    lengths, even when an entry represents just one literal. -/
theorem fastloop_four_literal_stores (O dst a b c : Nat)
    (ha : a ≤ 2) (hb : b ≤ 2) (hc : c ≤ 2) (hout : O + 355 ≤ dst) :
    2 ≤ 8 ∧ a + 2 ≤ 8 ∧ a + b + 2 ≤ 8 ∧ a + b + c + 2 ≤ 8 ∧
    8 ≤ 355 ∧ O + 8 ≤ dst := by omega

/-- Both x86-64 decoders compare unsigned machine words after wrapping
    subtraction. At distance zero the subtraction yields usize::MAX. -/
theorem wrapping_distance_guard (dist limit : BitVec 64) :
    dist - 1 < limit ↔ 1 ≤ dist.toNat ∧ dist.toNat ≤ limit.toNat := by
  change (dist - 1).toNat < limit.toNat ↔ _
  rw [BitVec.toNat_sub]
  have := dist.isLt
  have := limit.isLt
  change (18446744073709551615 + dist.toNat) % 18446744073709551616 < limit.toNat ↔ _
  omega

/-- Offsets from the allocation base. The equality proves that `sub(dist)`
    does not underflow. At each vector substep the source ends at or before
    the current write cursor when the distance spans the vector width. -/
theorem match_source_bounds (dist limit : BitVec 64) (H dst : Nat)
    (hg : dist - 1 < limit) (hh : limit.toNat ≤ H) (hH : H + 16 ≤ dst) :
    let d := dist.toNat
    let src := H - d
    src + d = H ∧ src < H ∧ src + 16 ≤ dst ∧
    (∀ j width : Nat, width ≤ d → H + j ≤ dst →
      src + j + width ≤ H + j ∧ src + j + width ≤ dst) ∧
    (¬ (32 ≤ d) → d ≠ 1 → ¬ (16 ≤ d) →
      2 ≤ d ∧ d < 16 ∧ 16 * d + 16 ≤ 16 * 16) := by
  have := (wrapping_distance_guard dist limit).mp hg
  dsimp only
  refine ⟨by omega, by omega, by omega, ?_, ?_⟩
  · intro j width hw hj
    omega
  · intro _ _ _
    omega

/-- The aligned 16-byte load uses one row of the 16-by-16 mask array. -/
theorem small_dist_mask_load (base d : Nat) (halign : base % 16 = 0) (hd : d < 16) :
    (base + 16*d) % 16 = 0 ∧ base + 16*d + 16 ≤ base + 256 := by omega

/-- Both loads of an unrolled group (the second follows the first store).
    The initial group starts at zero and every tail group starts at j < L.
    Width is 32 for AVX2 and 16 for SSE2. The SSE2 single-step tail uses
    the first inequality alone. -/
theorem match_vector_reads (H d L j width dst : Nat)
    (hd : d ≤ H) (hw : width ≤ d ∧ width ≤ 32)
    (hj : j = 0 ∨ j < L) (hslack : H + L + 64 ≤ dst) :
    let src := H - d + j
    src + width ≤ H + j ∧ src + 2*width ≤ H + j + width ∧
    src + width ≤ dst ∧ src + 2*width ≤ dst := by omega

/-- Compose the zlib history/window test with the fastloop output guard.
    The input width bound selects any executed 16- or 32-byte copy group. -/
theorem fastloop_match_sources (dist window written : BitVec 64) (O L j width dst : Nat)
    (hg : dist - 1 < min written window)
    (hout : O + 355 ≤ dst) (hp : written.toNat ≤ O + 6) (hl : L ≤ 258)
    (hj : j = 0 ∨ j < L) :
    let H := written.toNat
    let d := dist.toNat
    let src := H - d
    src + d = H ∧ src < H ∧ src + 16 ≤ dst ∧
    (width ≤ d ∧ width ≤ 32 →
      src + j + width ≤ H + j ∧ src + j + 2*width ≤ H + j + width ∧
      src + j + width ≤ dst ∧ src + j + 2*width ≤ dst) ∧
    (¬ (32 ≤ d) → d ≠ 1 → ¬ (16 ≤ d) →
      2 ≤ d ∧ d < 16 ∧ 16*d + 16 ≤ 16*16) := by
  have hlim : (min written window).toNat ≤ written.toNat := by
    change (if written.toNat ≤ window.toNat then written else window).toNat ≤ written.toNat
    split <;> omega
  obtain ⟨hs, hp', hr, _, row⟩ := match_source_bounds dist _ _ dst hg hlim (by omega)
  exact ⟨hs, hp', hr, fun hw => match_vector_reads _ _ _ _ _ _ (by omega) hw hj (by omega), row⟩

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

/-- The step=16 branch uses the 64-byte wild copy even for length three.
    The other short distances use the stepped 16-byte stores. -/
theorem wildcopy_small_dist_all_bound
    (O M dst_end d L : Nat)
    (hout : O + 355 ≤ dst_end)
    (hlit : M ≤ O + 6)
    (hd_lo : 2 ≤ d) (hd_hi : d < 16)
    (hL_lo : 3 ≤ L) (hL_hi : L ≤ 258) :
    let s := smallDistStep d
    let bytes := if s = 16 then 64 * ((L + 63) / 64) else s * ((L - 1) / s) + 16
    6 + bytes ≤ 326 ∧ M + bytes ≤ dst_end := by
  dsimp only
  split
  · have h := wildcopy_64_bound O M dst_end L hout hlit hL_lo hL_hi
    omega
  · rename_i hstep
    have h := wildcopy_small_dist_bound O M dst_end d L hout hlit hd_lo hd_hi hstep hL_lo hL_hi
    dsimp only at h
    omega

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

/-- One outer iteration preserves ptr+rem=len, makes progress, and validates
    all four loads of each quad and each remaining single-block load. -/
theorem adler_chunk_pointers (ptr rem len : Nat) (hinv : ptr + rem = len)
    (hr : 32 ≤ rem) :
    let blocks := min (rem / 32) maxBlocksPerChunk
    let bytes := blocks * 32
    1 ≤ blocks ∧ blocks ≤ 172 ∧ bytes ≤ rem ∧
    (∀ i < blocks / 4, ∀ lane < 4, ptr + i*128 + lane*32 + 32 ≤ ptr + bytes) ∧
    (∀ j, blocks / 4 * 4 ≤ j → j < blocks → ptr + j*32 + 32 ≤ ptr + bytes) ∧
    ptr + bytes ≤ len ∧ ptr + bytes + (rem - bytes) = len ∧ rem - bytes < rem := by
  dsimp [maxBlocksPerChunk]
  refine ⟨by omega, by omega, by omega, ?_, ?_, by omega, by omega, by omega⟩
  · intro i hi lane hlt
    omega
  · intro j _ hj
    omega

/-- At loop exit the nonempty scalar slice ends exactly at the allocation
    end. An empty tail skips from_raw_parts. -/
theorem adler_tail_slice (ptr rem len : Nat) (hinv : ptr + rem = len)
    (hexit : ¬ 32 ≤ rem) (hn : 0 < rem) :
    1 ≤ rem ∧ rem ≤ 31 ∧ ptr < len ∧ rem = len - ptr ∧
    (∀ j < rem, ptr + j < len) := by
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  intro j hj
  omega

/-- Running sum after n blocks. Applied twice, this accumulates the
    pre-block sums used by v_s1_acc. -/
def blockSum (sample : Nat → Nat) : Nat → Nat
  | 0 => 0
  | i + 1 => blockSum sample i + sample i

/-- Four single updates equal the quad's two pair additions and SAD update. -/
theorem adler_quad_acc (sample : Nat → Nat) (i : Nat) :
    let s := blockSum sample
    blockSum s (i+4) = blockSum s i + ((s i + s (i+1)) + (s (i+2) + s (i+3))) ∧
    s (i+4) = s (i+3) + sample (i+3) := by
  dsimp only
  simp [blockSum, Nat.add_assoc]

/-- Twice the prefix accumulator is bounded by cap*n*(n-1). Keeping
    the diagonal term on the left avoids division and truncated subtraction. -/
theorem adler_prefix_sums (sample : Nat → Nat) (cap n : Nat)
    (h : ∀ i < n, sample i ≤ cap) :
    blockSum sample n ≤ cap*n ∧
    2 * blockSum (blockSum sample) n + cap*n ≤ cap*n*n := by
  induction n with
  | zero => simp [blockSum]
  | succ n ih =>
    have hp := ih (fun i hi => h i (by omega))
    have hn := h n (by omega)
    simp only [blockSum, Nat.mul_succ, Nat.add_mul]
    omega

/-- VPSADBW produces four sums of eight bytes. Its high 32-bit halves
    (odd epi32 lanes) are zero. -/
def sadLane (byte : Nat → Nat → Nat → UInt8) (lane i : Nat) : Nat :=
  if lane % 2 = 0 then blockSum (fun j => (byte i (lane / 2) j).toNat) 8 else 0

/-- Bounds for the actual four even lanes and four odd lanes of v_s1_acc,
    including both u32 partial sums in hsum_epi32_u64. Nonnegative summands
    also bound every intermediate pair addition. -/
theorem adler_s1_acc_hsum (byte : Nat → Nat → Nat → UInt8) (n : Nat) (hn : n ≤ 172) :
    let a := fun lane => blockSum (blockSum (sadLane byte lane)) n
    (∀ lane, a lane ≤ 30000240) ∧
    a 0 + a 4 + (a 2 + a 6) < 2^32 ∧ a 1 + a 5 + (a 3 + a 7) = 0 := by
  intro a
  have bounded (lane : Nat) : a lane ≤ 30000240 := by
    have h := adler_prefix_sums (sadLane byte lane) 2040 n (by
      intro i _
      unfold sadLane
      split
      · exact (adler_prefix_sums _ 255 8 (fun j _ => by
          have := (byte i (lane / 2) j).toBitVec.isLt
          exact Nat.le_of_lt_succ this)).1
      · omega)
    -- The triangular expression increases up to n=172.
    have hprod := Nat.mul_le_mul (Nat.mul_le_mul_left 2040 hn)
      (show n - 1 ≤ 171 by omega)
    cases n with
    | zero => exact Nat.zero_le _
    | succ k =>
      simp only [Nat.succ_sub_one] at hprod
      have hh := h.2
      rw [Nat.mul_succ (2040 * (k + 1))] at hh
      dsimp [a]
      omega
  have odd (lane : Nat) (hl : lane % 2 ≠ 0) : a lane = 0 := by
    have h := adler_prefix_sums (sadLane byte lane) 0 n (by simp [sadLane, hl])
    dsimp [a]
    omega
  exact ⟨bounded, by
    have := bounded 0; have := bounded 4; have := bounded 2; have := bounded 6
    omega, by simp [odd 1 (by decide), odd 5 (by decide), odd 3 (by decide), odd 7 (by decide)]⟩

/-- The Rust reduction adds 32 times the sum of preceding block sums and
    the per-block weighted sums (weights 32 through 1). Together they
    satisfy the same triangular bound as the scalar byte recurrence. -/
theorem adler_chunk_reduction (sad weighted : Nat → Nat) (blocks s1 s2 : Nat)
    (hn : blocks ≤ 172) (hs1 : s1 < modAdler) (hs2 : s2 < modAdler)
    (hb : ∀ i < blocks, sad i ≤ 32*255)
    (hw : ∀ i < blocks, weighted i ≤ 528*255) :
    let n := blocks * 32
    let contribution := (blockSum (blockSum sad) blocks <<< 5) + blockSum weighted blocks
    contribution ≤ 255 * (n * (n+1) / 2) ∧
      s2 + s1*n + contribution ≤ 4223876400 ∧ 4223876400 < 2^32 := by
  intro n contribution
  have ha := (adler_prefix_sums _ _ _ hb).2
  have hw' := (adler_prefix_sums _ _ _ hw).1
  have hid : n * (n+1) = 1024 * (blocks * blocks) + 32 * blocks := by
    simp [n, Nat.mul_add, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  have hc : contribution ≤ 255 * (n * (n+1) / 2) := by
    dsimp [contribution]
    rw [Nat.shiftLeft_eq, hid]
    have heq : 32 * 255 * blocks * blocks = 8160 * (blocks * blocks) := Nat.mul_assoc ..
    rw [heq] at ha
    omega
  have h := adler32_new_s2_u32_bound s1 s2 n hs1 hs2 (by dsimp [n, maxBlocksPerChunk]; omega)
  exact ⟨hc, by omega, h.2⟩

end BloscProofs.Zlib
