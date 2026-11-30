# Formal proofs

Lean 4 proofs, using Mathlib, of statements that the package's statistical guarantees rest on.
They are optional. Nothing in `src/` or the Python test suite needs them, and no Python
contributor needs Lean installed.

## What is proved

`SafetyStatsFormal/RiskMeasures.lean` covers the risk measures in
`src/safety_stats/stats/risk.py`. The package bounds a group's risk by pushing per-prompt
bounds through a measure, which is valid only because every measure is coordinatewise
nondecreasing.

| Python | Lean definition | Monotonicity theorem |
|---|---|---|
| `weighted_mean` | `weightedMean` | `weightedMean_mono` |
| `maximum_risk` | `maximumRisk` | `maximumRisk_mono` |
| `threshold_exceedance` | `thresholdExceedance` | `thresholdExceedance_mono` |
| `threshold_excess` | `thresholdExcess` | `thresholdExcess_mono` |
| `entropic_risk` | `entropicRisk` | `entropicRisk_mono` |
| `worst_of_k_risk` | `worstOfK` | `worstOfK_mono` |
| `weighted_cvar` | `cvar` (Rockafellar–Uryasev form) | `cvar_mono` |
| `top_k_mean` | `topKMean` (CVaR with equal weights) | `topKMean_mono` |

The file also proves two supporting facts:
- CVaR is at least the weighted mean: `weightedMean_le_cvarObjective`.
- One item of `worst_of_k` lies between a single attempt and the union bound: `worstOfK_item_sandwich`, via Bernoulli's inequality `one_sub_mul_le_pow`.

`SafetyStatsFormal/Multiplicity.lean` covers how a family of intervals or claims shares its
error level `α`, in `src/safety_stats/stats/multiplicity.py` and
`src/safety_stats/stats/tree_calibration.py`. Each member's own coverage is a hypothesis. The
theorems prove that the allocation turns the members' guarantees into the family's.

| Python | Lean definition | Theorems |
|---|---|---|
| `bonferroni_allocate` | `bonferroniShare` | The shares sum to `α`: `bonferroniShare_sum`. Members that err with probability at most their shares err together with probability at most `α`, whatever their dependence: `bonferroni_family`, via `union_bound`. |
| `sidak_local_alpha` | `sidakLevel` | `m` independent members at the level are all covered with probability exactly `1 − α`: `one_sub_sidakLevel_pow` and `sidak_coverage`. The level is at least `α / m`: `div_le_sidakLevel`. |
| `calibrate_independent_frontiers` | | Bonferroni shares across frontiers, however the frontiers depend on each other, and Šidák levels within each: `frontier_coverage` and `frontier_coverage_of_weights`. |

## How the proofs connect to the code

A proof covers the mathematics. A property test checks that the implementation computes it:
`tests/property/test_risk_properties.py` for the risk measures, and
`tests/property/test_multiplicity_properties.py` for the allocations. Each theorem's docstring
names that test, and
`tests/test_repository_consistency.py` fails if a named test disappears.

Two measures are proved in a different but equal form, and a property test checks each equality:

| Python computes | Lean proves | Property test for the equality |
|---|---|---|
| greedy CVaR, the worst `1 − β` of the weight | Rockafellar–Uryasev form | `test_weighted_cvar_equals_its_rockafellar_uryasev_form` |
| top-`k` mean by partition | CVaR at `β = 1 − k/n` with equal weights | `test_top_k_mean_is_cvar_with_equal_weights` |

For CVaR, part of that equality is proved as well:
- `cvar_eq_of_isQuantile`: the infimum over every `t` is attained at a weighted `β`-quantile.
- `exists_isQuantile`: one of the values is such a quantile.
- `cvar_eq_inf'_values`: CVaR is the smallest value of the objective at the values themselves, which is how the property test computes the Rockafellar–Uryasev form.
- `cvarObjective_eq_tailAverage`: at a quantile, the objective is the greedy tail average.

The test checks the remaining step, that `weighted_cvar`'s loop computes that average.

The proofs are about real numbers. Floating-point rounding is outside their scope. For example,
`worst_of_k_risk` evaluates `1 − (1 − p)^k` as `-expm1(k·log1p(-p))`.

## Building

CI builds this on every change to `formal/`, weekly and on demand
(`.github/workflows/formal.yml`). The build fails if any theorem depends on `sorry`. To build
locally, install [elan](https://github.com/leanprover/elan), then:

```bash
cd formal
lake exe cache get   # Mathlib's prebuilt files: about 5 GB
lake build
```

`lean-toolchain` and `lakefile.toml` pin Lean and Mathlib to the same release. Update both
together, in a pull request of its own.
