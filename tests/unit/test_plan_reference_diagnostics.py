"""Every plan-validation diagnostic that validate_plan_references raises is named here (#171).

Each test builds a small plan that meets exactly the condition of one raising site and asserts
the code, the severity, the scope and a distinctive fragment of the message. No logs are read.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import pytest

from safety_stats.config.models import AnalysisPlan
from safety_stats.schema.reports import Diagnostic
from safety_stats.validate.plan import validate_plan_references

_FAMILY = {"id": "fam", "purpose": "simultaneous_intervals", "method": "bonferroni", "alpha": 0.05}
_MEASURE = {"id": "mean", "type": "weighted_mean"}
_PROFILES = {"a": {"block_by": ["task_id"]}, "b": {"block_by": ["question_id"]}}


def _comparison(**overrides: Any) -> dict[str, Any]:
    return {
        "id": "cmp",
        "candidate": "cand",
        "baseline": "base",
        "group": "all",
        "measure": "mean",
        "family": "fam",
        "independence": {"primary": "a"},
        **overrides,
    }


def _plan(
    *,
    families: list[dict[str, Any]] | None = None,
    measures: list[dict[str, Any]] | None = None,
    groups: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    comparisons: list[dict[str, Any]] | None = None,
    comparison_sets: list[dict[str, Any]] | None = None,
    design: dict[str, Any] | None = None,
    prompt_bounds: dict[str, Any] | None = None,
    direct: dict[str, Any] | None = None,
) -> AnalysisPlan:
    return AnalysisPlan.model_validate(
        {
            "schema_version": "2.0",
            "analysis": {"id": "p", "title": "P", "intent": "exploratory"},
            "inputs": {
                "design_manifest": "design.csv",
                "score": {
                    "name": "harmful",
                    "mapping": {"failure_values": ["FAIL"], "safe_values": ["PASS"]},
                },
            },
            "design": {"independence_profiles": _PROFILES, **(design or {})},
            "cohorts": {"cand": {"match": {"model": "m/c"}}, "base": {"match": {"model": "m/b"}}},
            "groups": groups if groups is not None else [{"id": "all", "filter": {"suite": "s"}}],
            "outputs": {
                "prompt_bounds": {"enabled": False, **(prompt_bounds or {})},
                "direct_mean_intervals": direct or {},
                "risk_measures": measures if measures is not None else [_MEASURE],
            },
            "comparisons": comparisons or [],
            "comparison_sets": comparison_sets or [],
            "multiplicity": {"families": families if families is not None else [_FAMILY]},
            "claims": claims or [],
        }
    )


def _only(plan: AnalysisPlan, code: str) -> Diagnostic:
    (found,) = [item for item in validate_plan_references(plan) if item.code == code]
    return found


def _check(found: Diagnostic, severity: str, scope: str, fragment: str) -> None:
    assert found.severity == severity
    assert found.scope == scope
    assert fragment in found.message


def _claim(**overrides: Any) -> dict[str, Any]:
    return {
        "id": "claim",
        "title": "C",
        "cohort": "cand",
        "group": "all",
        "measure": "mean",
        "family": "fam",
        "acceptable_upper": 0.01,
        "unacceptable_lower": 0.1,
        **overrides,
    }


def test_a_valid_plan_raises_none_of_these_codes() -> None:
    assert validate_plan_references(_plan()) == []


def test_diagnostic_only_measure_cannot_back_a_claim() -> None:
    plan = _plan(
        measures=[{**_MEASURE, "diagnostic_only": True}],
        claims=[_claim()],
    )
    found = _only(plan, "PLAN_DIAGNOSTIC_GATE")
    _check(found, "ERROR", "plan/claims/claim", "diagnostic-only measure 'mean'")


@pytest.mark.parametrize(
    ("kind", "build"),
    [
        ("group", lambda: _plan(groups=[{"id": "all", "filter": {}}, {"id": "all", "filter": {}}])),
        ("measure", lambda: _plan(measures=[_MEASURE, _MEASURE])),
        ("family", lambda: _plan(families=[_FAMILY, _FAMILY])),
        ("claim", lambda: _plan(claims=[_claim(), _claim()])),
    ],
)
def test_duplicate_identifiers_are_named_by_kind(kind: str, build: Any) -> None:
    plan = build()
    found = _only(plan, "PLAN_DUPLICATE_ID")
    value = {"group": "all", "measure": "mean", "family": "fam", "claim": "claim"}[kind]
    path = {
        "group": "groups",
        "measure": "outputs/risk_measures",
        "family": "multiplicity/families",
        "claim": "claims",
    }[kind]
    _check(found, "ERROR", f"plan/{path}/{value}", f"duplicate {kind} identifier {value!r}")


def test_the_same_cohort_in_both_arms_is_an_invalid_comparison() -> None:
    plan = _plan(comparisons=[_comparison(baseline="cand")])
    found = _only(plan, "PLAN_INVALID_COMPARISON")
    _check(found, "ERROR", "plan/comparisons/cmp", "uses the same cohort in both arms")


def test_a_comparison_needs_a_weighted_mean_measure() -> None:
    plan = _plan(
        measures=[_MEASURE, {"id": "worst", "type": "maximum"}],
        comparisons=[_comparison(measure="worst")],
    )
    found = _only(plan, "PLAN_INVALID_COMPARISON")
    _check(found, "ERROR", "plan/comparisons/cmp", "requires a weighted_mean measure")


@pytest.mark.parametrize("method", ["exact_mcnemar", "newcombe_paired", "fixed_cluster_bootstrap"])
def test_paired_diagnostics_need_a_pair_key(method: str) -> None:
    plan = _plan(comparisons=[_comparison(diagnostic_methods=[method])])
    found = _only(plan, "PLAN_INVALID_COMPARISON")
    _check(found, "ERROR", "plan/comparisons/cmp", "paired diagnostics for 'cmp' require pair_key")
    keyed = _plan(comparisons=[_comparison(diagnostic_methods=[method], pair_key=["prompt_id"])])
    assert not [i for i in validate_plan_references(keyed) if i.code == "PLAN_INVALID_COMPARISON"]


def test_simultaneous_comparisons_need_a_bonferroni_family() -> None:
    plan = _plan(
        families=[{**_FAMILY, "method": "intersection_union"}],
        comparisons=[_comparison()],
    )
    found = _only(plan, "PLAN_INVALID_MULTIPLICITY")
    _check(
        found,
        "ERROR",
        "plan/comparisons/cmp",
        "simultaneous direct comparisons require a bonferroni",
    )


def test_comparisons_sharing_a_family_must_share_a_coverage_mode() -> None:
    plan = _plan(
        comparisons=[
            _comparison(id="one"),
            _comparison(id="two", coverage_mode="per_direction"),
        ]
    )
    found = _only(plan, "PLAN_INVALID_MULTIPLICITY")
    _check(found, "ERROR", "plan/multiplicity/families/fam", "must use the same coverage_mode")


def test_comparisons_sharing_a_family_must_share_independence_profiles() -> None:
    plan = _plan(
        comparisons=[
            _comparison(id="one"),
            _comparison(id="two", independence={"primary": "b"}),
        ]
    )
    found = _only(plan, "PLAN_INVALID_MULTIPLICITY")
    _check(
        found,
        "ERROR",
        "plan/multiplicity/families/fam",
        "same primary and sensitivity independence profiles",
    )


# Sections that each spend a family's whole alpha, named by the arguments of _plan (#11).
_SECTIONS: dict[str, dict[str, Any]] = {
    "prompt_bounds": {"prompt_bounds": {"enabled": True, "family": "fam"}},
    "direct": {"direct": {"enabled": True, "family": "fam", "independence": {"primary": "a"}}},
    "comparison": {"comparisons": [_comparison()]},
}


@pytest.mark.parametrize("pair", list(combinations(_SECTIONS, 2)))
def test_two_sections_cannot_share_a_family(pair: tuple[str, str]) -> None:
    plan = _plan(**{key: value for name in pair for key, value in _SECTIONS[name].items()})
    found = _only(plan, "PLAN_INVALID_MULTIPLICITY")
    _check(found, "ERROR", "plan/multiplicity/families/fam", "would spend it twice")


def test_a_family_shared_by_three_sections_names_them() -> None:
    plan = _plan(**{key: value for spec in _SECTIONS.values() for key, value in spec.items()})
    found = _only(plan, "PLAN_INVALID_MULTIPLICITY")
    _check(
        found,
        "ERROR",
        "plan/multiplicity/families/fam",
        "named by outputs.prompt_bounds, outputs.direct_mean_intervals, comparison 'cmp'. ",
    )
    assert "would spend it 3 times" in found.message


def test_comparisons_and_comparison_sets_may_share_a_family() -> None:
    # The simultaneous comparisons of a family are calibrated together, sets included.
    plan = _plan(
        comparisons=[_comparison(id="one"), _comparison(id="two")],
        comparison_sets=[
            {
                "id": "set",
                "cohorts": ["cand", "base"],
                "contrasts": {"type": "versus_reference", "reference": "base"},
                "group": "all",
                "measure": "mean",
                "family": "fam",
                "independence": {"primary": "a"},
            }
        ],
    )
    assert validate_plan_references(plan) == []


def _families(gate: float, evidence: float) -> list[dict[str, Any]]:
    """A claim family ``gate`` and a family ``ev`` for the interval the claim is decided on."""

    return [
        {"id": "gate", "purpose": "all_mandatory", "method": "intersection_union", "alpha": gate},
        {**_FAMILY, "id": "ev", "alpha": evidence},
    ]


def _direct_evidence(**overrides: Any) -> dict[str, Any]:
    return {"enabled": True, "family": "ev", "independence": {"primary": "a"}, **overrides}


def _claim_alpha_codes(plan: AnalysisPlan) -> list[Diagnostic]:
    return [
        item
        for item in validate_plan_references(plan)
        if item.code == "PLAN_INVALID_MULTIPLICITY" and item.scope == "plan/claims/claim"
    ]


@pytest.mark.parametrize(
    ("gate", "evidence", "direct", "refused"),
    [
        # The case of #10: each endpoint spends all of 0.2 per direction, the claim states 0.01.
        (0.01, 0.2, {"coverage_mode": "per_direction"}, True),
        (0.2, 0.2, {"coverage_mode": "per_direction"}, False),
        # Two-sided, each endpoint spends half of the family's alpha.
        (0.05, 0.1, {}, False),
        (0.04, 0.1, {}, True),
        # A projected endpoint misses with the joint chance: the whole alpha two-sided, twice
        # it per direction.
        (0.05, 0.1, {"hierarchy_nodes": True}, True),
        (0.1, 0.1, {"hierarchy_nodes": True}, False),
        (0.05, 0.1, {"hierarchy_nodes": True, "hierarchy_region": "none"}, False),
        (0.05, 0.05, {"hierarchy_nodes": True, "coverage_mode": "per_direction"}, True),
        (0.1, 0.05, {"hierarchy_nodes": True, "coverage_mode": "per_direction"}, False),
    ],
)
def test_a_claim_cannot_state_less_alpha_than_its_direct_interval_spends(
    gate: float, evidence: float, direct: dict[str, Any], refused: bool
) -> None:
    plan = _plan(
        families=_families(gate, evidence),
        direct=_direct_evidence(**direct),
        claims=[_claim(family="gate")],
    )
    found = _claim_alpha_codes(plan)
    assert bool(found) == refused
    if refused:
        (item,) = found
        _check(item, "ERROR", "plan/claims/claim", "can be decided on outputs.direct_mean")


def test_a_claim_cannot_state_less_alpha_than_its_prompt_bounds_spend() -> None:
    plan = _plan(
        families=_families(0.05, 0.2),
        prompt_bounds={"enabled": True, "family": "ev"},
        claims=[_claim(family="gate")],
    )
    (found,) = _claim_alpha_codes(plan)
    _check(found, "ERROR", "plan/claims/claim", "can miss with probability up to 0.1:")
    assert "can be decided on outputs.prompt_bounds" in found.message


def test_prompt_bounds_count_even_where_a_direct_interval_is_requested() -> None:
    # The propagated interval decides the claim when the direct one cannot be computed.
    plan = _plan(
        families=[*_families(0.05, 0.05), {**_FAMILY, "id": "wide", "alpha": 0.2}],
        prompt_bounds={"enabled": True, "family": "wide"},
        direct=_direct_evidence(),
        claims=[_claim(family="gate")],
    )
    (found,) = _claim_alpha_codes(plan)
    assert "can be decided on outputs.prompt_bounds" in found.message


def test_a_direct_interval_for_other_groups_cannot_decide_the_claim() -> None:
    plan = _plan(
        families=_families(0.01, 0.2),
        groups=[{"id": "all", "filter": {"suite": "s"}}, {"id": "other", "filter": {"suite": "t"}}],
        direct=_direct_evidence(groups=["other"]),
        claims=[_claim(family="gate")],
    )
    assert _claim_alpha_codes(plan) == []


def test_a_comparison_claim_cannot_state_less_alpha_than_its_comparison_spends() -> None:
    plan = _plan(
        families=_families(0.1, 0.2),
        comparisons=[_comparison(family="ev", coverage_mode="per_direction")],
        claims=[
            {
                "id": "claim",
                "title": "C",
                "comparison": "cmp",
                "family": "gate",
                "acceptable_upper": 0.01,
                "unacceptable_lower": 0.1,
            }
        ],
    )
    (found,) = _claim_alpha_codes(plan)
    _check(found, "ERROR", "plan/claims/claim", "can be decided on comparison 'cmp'")
    assert "with coverage_mode: per_direction each endpoint spends all of it" in found.message


def test_a_noisy_valid_claim_states_the_alpha_its_test_spends() -> None:
    plan = _plan(
        families=_families(0.01, 0.2),
        direct=_direct_evidence(coverage_mode="per_direction"),
        claims=[_claim(family="gate", method="noisy_valid_test")],
    )
    assert _claim_alpha_codes(plan) == []


def test_simultaneous_prompt_bounds_need_a_bonferroni_family() -> None:
    plan = _plan(
        families=[{**_FAMILY, "method": "intersection_union"}],
        prompt_bounds={"enabled": True, "family": "fam"},
    )
    found = _only(plan, "PLAN_INVALID_MULTIPLICITY")
    _check(found, "ERROR", "plan/outputs/prompt_bounds", "simultaneous prompt bounds require")


def test_simultaneous_direct_mean_intervals_need_a_bonferroni_family() -> None:
    # weighted_bonferroni passes for comparisons and prompt bounds, but not for this site.
    plan = _plan(
        families=[{**_FAMILY, "method": "weighted_bonferroni"}],
        direct={"enabled": True, "family": "fam", "independence": {"primary": "a"}},
    )
    found = _only(plan, "PLAN_INVALID_MULTIPLICITY")
    _check(found, "ERROR", "plan/outputs/direct_mean_intervals", "require a bonferroni family")


def test_direct_mean_intervals_without_a_weighted_mean_are_unused() -> None:
    plan = _plan(
        measures=[{"id": "worst", "type": "maximum"}],
        direct={"enabled": True, "family": "fam", "independence": {"primary": "a"}},
    )
    found = _only(plan, "PLAN_METHOD_UNUSED")
    _check(found, "WARNING", "plan/outputs/direct_mean_intervals", "no weighted mean is requested")


_SAMPLED = {"type": "sampled", "inclusion_probability_column": "pi"}
_DIRECT = {"enabled": True, "family": "fam", "independence": {"primary": "a"}}


def test_a_sampled_design_does_not_support_comparisons() -> None:
    plan = _plan(design=_SAMPLED, comparisons=[_comparison()], direct=_DIRECT)
    found = _only(plan, "PLAN_SAMPLED_COMPARISON_UNSUPPORTED")
    _check(found, "ERROR", "plan/comparisons", "not yet supported under a sampled design")
    fixed = _plan(comparisons=[_comparison()])
    codes = {item.code for item in validate_plan_references(fixed)}
    assert "PLAN_SAMPLED_COMPARISON_UNSUPPORTED" not in codes


def test_a_sampled_design_requires_direct_mean_intervals() -> None:
    plan = _plan(design=_SAMPLED)
    found = _only(plan, "PLAN_SAMPLED_REQUIRES_DIRECT_MEAN")
    _check(found, "ERROR", "plan/outputs/direct_mean_intervals", "requires outputs.direct_mean")
    enabled = _plan(design=_SAMPLED, direct=_DIRECT)
    codes = {item.code for item in validate_plan_references(enabled)}
    assert "PLAN_SAMPLED_REQUIRES_DIRECT_MEAN" not in codes


def test_simultaneous_prompt_bounds_under_a_sampled_design_warn() -> None:
    plan = _plan(design=_SAMPLED, direct=_DIRECT, prompt_bounds={"enabled": True, "family": "fam"})
    found = _only(plan, "PLAN_SAMPLED_PROMPT_BOUNDS")
    _check(found, "WARNING", "plan/outputs/prompt_bounds", "cover only the sampled frame items")
    pointwise = _plan(
        design=_SAMPLED,
        direct=_DIRECT,
        prompt_bounds={"enabled": True, "family": "fam", "simultaneous": False},
    )
    codes = {item.code for item in validate_plan_references(pointwise)}
    assert "PLAN_SAMPLED_PROMPT_BOUNDS" not in codes
