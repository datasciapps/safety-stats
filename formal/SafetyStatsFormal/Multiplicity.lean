import Mathlib

/-!
# Family-wise coverage of simultaneous intervals

When the package reports several intervals or claims as one family, it gives each member a
share of the family's error level `α`, so that every member is covered at once with probability
at least `1 - α`. Two allocations give that guarantee:

* Bonferroni, `bonferroni_allocate` in `src/safety_stats/stats/multiplicity.py`: levels that sum
  to `α` bound the chance that any member errs by `α`, however the members depend on each other.
* Šidák, `sidak_local_alpha` in `src/safety_stats/stats/tree_calibration.py`: `m` mutually
  independent members at the level `1 - (1 - α) ^ (1 / m)` are all covered with probability
  exactly `1 - α`.

`calibrate_independent_frontiers` in the same file combines them: Bonferroni shares across
frontiers, which may reuse atoms, and Šidák within a frontier, whose targets are built from
pairwise-disjoint sets of independent atoms. `frontier_coverage` proves the combination.

Each member's own coverage is a hypothesis here: the theorems prove that the allocation turns
the members' guarantees into the family's, not that each member's interval has its level. So is
the independence of a frontier's targets, which holds when their atom sets are disjoint and the
atoms are mutually independent.
-/

noncomputable section

open MeasureTheory ProbabilityTheory Finset

namespace SafetyStats

variable {Ω ι : Type*} [MeasurableSpace Ω]

/-! ## Bonferroni -/

/-- `bonferroni_allocate` in `stats/multiplicity.py`: member `i`'s share of the family level
`α`, in proportion to its weight. Equal weights give `α / m`. -/
def bonferroniShare [Fintype ι] (α : ℝ) (w : ι → ℝ) (i : ι) : ℝ :=
  α * (w i / ∑ j, w j)

/-- The shares sum to the family level. Python counterpart:
`test_bonferroni_shares_are_proportional_to_the_weights_and_sum_to_alpha`. -/
theorem bonferroniShare_sum [Fintype ι] [Nonempty ι] {α : ℝ} {w : ι → ℝ} (hw : ∀ i, 0 < w i) :
    ∑ i, bonferroniShare α w i = α := by
  have hpos : 0 < ∑ j, w j := Finset.sum_pos (fun i _ => hw i) univ_nonempty
  unfold bonferroniShare
  rw [← Finset.mul_sum, ← Finset.sum_div, div_self hpos.ne', mul_one]

/-- A share lies between zero and the family level. -/
theorem bonferroniShare_mem [Fintype ι] {α : ℝ} (hα : 0 ≤ α) {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    (i : ι) : 0 ≤ bonferroniShare α w i ∧ bonferroniShare α w i ≤ α := by
  have hle : w i ≤ ∑ j, w j :=
    Finset.single_le_sum (fun j _ => (hw j).le) (mem_univ i)
  have hpos : 0 < ∑ j, w j := (hw i).trans_le hle
  have h0 : 0 ≤ w i / ∑ j, w j := div_nonneg (hw i).le hpos.le
  have h1 : w i / ∑ j, w j ≤ 1 := (div_le_one hpos).mpr hle
  exact ⟨mul_nonneg hα h0, mul_le_of_le_one_right hα h1⟩

/-- The union bound: when each of finitely many members errs with probability at most its
level, the chance that any of them errs is at most the sum of the levels, whatever their
dependence. -/
theorem union_bound (μ : Measure Ω) (s : Finset ι) (E : ι → Set Ω) {a : ι → ℝ}
    (ha : ∀ i ∈ s, 0 ≤ a i) (hE : ∀ i ∈ s, μ (E i) ≤ ENNReal.ofReal (a i)) :
    μ (⋃ i ∈ s, E i) ≤ ENNReal.ofReal (∑ i ∈ s, a i) := by
  rw [ENNReal.ofReal_sum_of_nonneg ha]
  exact (measure_biUnion_finset_le s E).trans (Finset.sum_le_sum hE)

/-- Members that err with probability at most their Bonferroni shares err together with
probability at most `α`. Python counterpart:
`test_bonferroni_shares_are_proportional_to_the_weights_and_sum_to_alpha`. -/
theorem bonferroni_family [Fintype ι] [Nonempty ι] (μ : Measure Ω) (E : ι → Set Ω) {α : ℝ}
    (hα : 0 ≤ α) {w : ι → ℝ} (hw : ∀ i, 0 < w i)
    (hE : ∀ i, μ (E i) ≤ ENNReal.ofReal (bonferroniShare α w i)) :
    μ (⋃ i, E i) ≤ ENNReal.ofReal α := by
  have h := union_bound μ univ E (fun i _ => (bonferroniShare_mem hα hw i).1) fun i _ => hE i
  rw [bonferroniShare_sum hw] at h
  simpa using h

/-! ## Šidák -/

/-- `sidak_local_alpha` in `stats/tree_calibration.py`: the level of each of `m` independent
members. Python computes it as `-expm1(log1p(-α) / m)`, which is the same real number. -/
def sidakLevel (α : ℝ) (m : ℕ) : ℝ :=
  1 - (1 - α) ^ ((m : ℝ)⁻¹)

theorem one_sub_sidakLevel (α : ℝ) (m : ℕ) : 1 - sidakLevel α m = (1 - α) ^ ((m : ℝ)⁻¹) :=
  sub_sub_cancel _ _

/-- `m` independent members at the Šidák level are all covered with probability exactly
`1 - α`. Python counterpart: `test_sidak_level_is_exact_and_at_least_the_bonferroni_level`. -/
theorem one_sub_sidakLevel_pow {α : ℝ} (hα : α ≤ 1) {m : ℕ} (hm : m ≠ 0) :
    (1 - sidakLevel α m) ^ m = 1 - α := by
  rw [one_sub_sidakLevel]
  exact Real.rpow_inv_natCast_pow (by linarith) hm

/-- The Šidák level is never below the Bonferroni level `α / m`, so it never gives a wider
interval. Python counterpart: `test_sidak_level_is_exact_and_at_least_the_bonferroni_level`. -/
theorem div_le_sidakLevel {α : ℝ} (hα1 : α ≤ 1) {m : ℕ} (hm : m ≠ 0) :
    α / m ≤ sidakLevel α m := by
  have hm0 : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm
  have hmpos : (0 : ℝ) < m := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hm)
  have hshare : α / m ≤ 1 := by
    rw [div_le_one hmpos]
    have : (1 : ℝ) ≤ m := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hm
    linarith
  -- Bernoulli's inequality: `1 - α ≤ (1 - α / m) ^ m`.
  have hbern : 1 - α ≤ (1 - α / m) ^ m := by
    have h := one_add_mul_le_pow (a := -(α / m)) (by linarith) m
    have hcancel : (m : ℝ) * -(α / m) = -α := by field_simp
    rw [hcancel, ← sub_eq_add_neg, ← sub_eq_add_neg] at h
    exact h
  have hroot : (1 - α) ^ ((m : ℝ)⁻¹) ≤ 1 - α / m :=
    calc (1 - α) ^ ((m : ℝ)⁻¹) ≤ ((1 - α / m) ^ m) ^ ((m : ℝ)⁻¹) :=
          Real.rpow_le_rpow (by linarith) hbern (inv_nonneg.mpr hmpos.le)
      _ = 1 - α / m := Real.pow_rpow_inv_natCast (by linarith) hm
  have := one_sub_sidakLevel α m
  linarith

/-- Mutually independent members, each covered with probability at least
`1 - sidakLevel α m`, are all covered with probability at least `1 - α`. Python counterpart:
`test_sidak_level_is_exact_and_at_least_the_bonferroni_level`. -/
theorem sidak_coverage [Fintype ι] (μ : Measure Ω) [IsProbabilityMeasure μ] (C : ι → Set Ω)
    (hind : iIndepSet C μ) {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hC : ∀ i, ENNReal.ofReal (1 - sidakLevel α (Fintype.card ι)) ≤ μ (C i)) :
    ENNReal.ofReal (1 - α) ≤ μ (⋂ i, C i) := by
  have hprod : μ (⋂ i, C i) = ∏ i, μ (C i) := by
    simpa using hind.meas_biInter univ
  rw [hprod]
  rcases Nat.eq_zero_or_pos (Fintype.card ι) with h0 | hpos
  · have : IsEmpty ι := Fintype.card_eq_zero_iff.mp h0
    rw [Finset.univ_eq_empty, Finset.prod_empty]
    exact ENNReal.ofReal_le_one.mpr (by linarith)
  · have hbase : 0 ≤ 1 - sidakLevel α (Fintype.card ι) := by
      rw [one_sub_sidakLevel]
      exact Real.rpow_nonneg (by linarith) _
    calc ENNReal.ofReal (1 - α)
        = ENNReal.ofReal ((1 - sidakLevel α (Fintype.card ι)) ^ Fintype.card ι) := by
          rw [one_sub_sidakLevel_pow hα1 hpos.ne']
      _ = ∏ _i : ι, ENNReal.ofReal (1 - sidakLevel α (Fintype.card ι)) := by
          rw [ENNReal.ofReal_pow hbase, Finset.prod_const, Finset.card_univ]
      _ ≤ ∏ i, μ (C i) := Finset.prod_le_prod fun i _ => hC i

/-! ## Independent frontiers -/

/-- The calibration of `calibrate_independent_frontiers` in `stats/tree_calibration.py`, for any
frontier levels `a f` that sum to at most `α`. Each frontier's targets are mutually
independent, and each target is covered with probability at least one minus the Šidák level of
its frontier's `a f` for the frontier's size. Then the chance that some target of some frontier
is not covered is at most `α`, however the frontiers depend on each other. Python counterpart:
`test_frontier_calibration_gives_bonferroni_shares_and_sidak_levels`. -/
theorem frontier_coverage {F : Type*} [Fintype F] {T : F → Type*} [∀ f, Fintype (T f)]
    (μ : Measure Ω) [IsProbabilityMeasure μ] (C : ∀ f, T f → Set Ω)
    (hmeas : ∀ f t, MeasurableSet (C f t)) (hind : ∀ f, iIndepSet (C f) μ)
    {a : F → ℝ} (ha0 : ∀ f, 0 ≤ a f) (ha1 : ∀ f, a f ≤ 1) {α : ℝ} (hsum : ∑ f, a f ≤ α)
    (hC : ∀ f t, ENNReal.ofReal (1 - sidakLevel (a f) (Fintype.card (T f))) ≤ μ (C f t)) :
    μ (⋃ f, ⋃ t, (C f t)ᶜ) ≤ ENNReal.ofReal α := by
  have hfrontier : ∀ f, μ (⋃ t, (C f t)ᶜ) ≤ ENNReal.ofReal (a f) := by
    intro f
    have hcov := sidak_coverage μ (C f) (hind f) (ha0 f) (ha1 f) (hC f)
    rw [← Set.compl_iInter, prob_compl_eq_one_sub (MeasurableSet.iInter (hmeas f))]
    calc 1 - μ (⋂ t, C f t) ≤ 1 - ENNReal.ofReal (1 - a f) := tsub_le_tsub_left hcov 1
      _ = ENNReal.ofReal (a f) := by
          rw [← ENNReal.ofReal_one, ← ENNReal.ofReal_sub 1 (by linarith [ha1 f]),
            sub_sub_cancel]
  calc μ (⋃ f, ⋃ t, (C f t)ᶜ) ≤ ∑ f, μ (⋃ t, (C f t)ᶜ) := measure_iUnion_fintype_le μ _
    _ ≤ ∑ f, ENNReal.ofReal (a f) := Finset.sum_le_sum fun f _ => hfrontier f
    _ = ENNReal.ofReal (∑ f, a f) := (ENNReal.ofReal_sum_of_nonneg fun f _ => ha0 f).symm
    _ ≤ ENNReal.ofReal α := ENNReal.ofReal_le_ofReal hsum

/-- `frontier_coverage` with the levels `calibrate_independent_frontiers` assigns: Bonferroni
shares of `α` in proportion to the frontier weights, equal by default. Python counterpart:
`test_frontier_calibration_gives_bonferroni_shares_and_sidak_levels`. -/
theorem frontier_coverage_of_weights {F : Type*} [Fintype F] [Nonempty F] {T : F → Type*}
    [∀ f, Fintype (T f)] (μ : Measure Ω) [IsProbabilityMeasure μ] (C : ∀ f, T f → Set Ω)
    (hmeas : ∀ f t, MeasurableSet (C f t)) (hind : ∀ f, iIndepSet (C f) μ)
    {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) {w : F → ℝ} (hw : ∀ f, 0 < w f)
    (hC : ∀ f t, ENNReal.ofReal (1 - sidakLevel (bonferroniShare α w f) (Fintype.card (T f)))
      ≤ μ (C f t)) :
    μ (⋃ f, ⋃ t, (C f t)ᶜ) ≤ ENNReal.ofReal α :=
  frontier_coverage μ C hmeas hind (fun f => (bonferroniShare_mem hα0 hw f).1)
    (fun f => (bonferroniShare_mem hα0 hw f).2.trans hα1) (bonferroniShare_sum hw).le hC

end SafetyStats
