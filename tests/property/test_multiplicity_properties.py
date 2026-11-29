"""The alpha allocations that simultaneous families rest on, as the formal proofs state them.

``formal/SafetyStatsFormal/Multiplicity.lean`` proves that Bonferroni shares, Šidák levels and
their combination across independent frontiers give a family its level, provided each member
gets the level the proofs assume. These tests check that the code assigns those levels.
"""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from safety_stats.stats.multiplicity import bonferroni_allocate
from safety_stats.stats.tree_calibration import (
    IndependentFrontier,
    calibrate_independent_frontiers,
    sidak_local_alpha,
)

ALPHAS = st.floats(min_value=1e-12, max_value=0.999, allow_nan=False, allow_infinity=False)
WEIGHTS = st.floats(min_value=1e-6, max_value=1e6, allow_nan=False, allow_infinity=False)
COUNTS = st.integers(min_value=1, max_value=10_000)
# Relative error that a few floating-point operations can introduce.
ROUNDING = 1e-12


@given(ALPHAS, st.lists(WEIGHTS, min_size=1, max_size=40))
def test_bonferroni_shares_are_proportional_to_the_weights_and_sum_to_alpha(
    alpha: float, weights: list[float]
) -> None:
    shares = bonferroni_allocate(alpha, len(weights), weights=weights)
    total = math.fsum(weights)

    assert math.fsum(shares) == pytest.approx(alpha, rel=ROUNDING, abs=0)
    for share, weight in zip(shares, weights, strict=True):
        assert share == pytest.approx(alpha * weight / total, rel=ROUNDING, abs=0)
    assert bonferroni_allocate(alpha, len(weights)) == [alpha / len(weights)] * len(weights)


@given(ALPHAS, COUNTS)
def test_sidak_level_is_exact_and_at_least_the_bonferroni_level(alpha: float, count: int) -> None:
    level = sidak_local_alpha(alpha, count)
    # The chance that at least one of `count` independent members errs at this level.
    family_error = -math.expm1(count * math.log1p(-level))

    assert family_error == pytest.approx(alpha, rel=1e-9, abs=0)
    assert level >= alpha / count * (1 - ROUNDING)
    # Equal to alpha for one member, which expm1 and log1p reproduce only to rounding.
    assert level <= alpha * (1 + ROUNDING)


@st.composite
def frontiers(draw: st.DrawFn) -> tuple[list[IndependentFrontier], dict[str, float] | None]:
    """Frontiers whose targets have pairwise-disjoint atoms, some with aliases."""

    count = draw(st.integers(min_value=1, max_value=6))
    result = []
    for index in range(count):
        sizes = draw(st.lists(st.integers(min_value=1, max_value=4), min_size=1, max_size=8))
        targets = {
            f"f{index}t{target}": frozenset(f"f{index}t{target}a{atom}" for atom in range(size))
            for target, size in enumerate(sizes)
        }
        aliased = draw(st.sets(st.sampled_from(sorted(targets))))
        aliases = {target: (target, f"{target}-alias") for target in sorted(aliased)}
        result.append(IndependentFrontier(f"f{index}", targets, aliases))
    weights = draw(
        st.none() | st.fixed_dictionaries({frontier.frontier_id: WEIGHTS for frontier in result})
    )
    return result, weights


@given(ALPHAS, frontiers())
def test_frontier_calibration_gives_bonferroni_shares_and_sidak_levels(
    alpha: float, drawn: tuple[list[IndependentFrontier], dict[str, float] | None]
) -> None:
    family, weights = drawn
    calibration = calibrate_independent_frontiers(
        family, directional_family_alpha=alpha, frontier_weights=weights
    )
    shares = dict(
        zip(
            (frontier.frontier_id for frontier in family),
            bonferroni_allocate(
                alpha,
                len(family),
                weights=None if weights is None else [weights[f.frontier_id] for f in family],
            ),
            strict=True,
        )
    )

    assert math.fsum(shares.values()) == pytest.approx(alpha, rel=ROUNDING, abs=0)
    for frontier in family:
        size = len(frontier.targets)
        named = [
            name
            for target in frontier.targets
            for name in frontier.aliases.get(target, (target,))
        ]
        for name in named:
            item = calibration[name]
            assert item.frontier_id == frontier.frontier_id
            assert item.frontier_size == size
            assert item.frontier_alpha == pytest.approx(
                shares[frontier.frontier_id], rel=ROUNDING, abs=0
            )
            assert item.endpoint_alpha == sidak_local_alpha(item.frontier_alpha, size)
    assert len(calibration) == sum(
        len(frontier.aliases.get(target, (target,)))
        for frontier in family
        for target in frontier.targets
    )
