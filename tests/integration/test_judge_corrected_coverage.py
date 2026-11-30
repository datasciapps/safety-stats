"""The simultaneous coverage a certified judge-corrected interval states (#12).

A corrected interval is wrong only if its base interval misses or the calibration does, so it
covers with probability at least one minus the sum of the two. The base interval's share is its
own joint miss chance: its family's ``alpha`` in two-sided mode, but twice that per direction,
where each endpoint spends the whole ``alpha``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.diagnostic_codes.harness import Inputs
from tests.diagnostic_codes.judge_analysis_cases import census, comparison, judged, with_labels


def _in_mode(mode: str) -> Callable[[Inputs], None]:
    """The judged run with a comparison, its prompt bounds and comparison in ``mode``."""

    with_comparison = comparison("weighted_kl_chernoff")

    def data(inputs: Inputs) -> None:
        with_comparison(inputs)
        inputs.plan["outputs"]["prompt_bounds"]["coverage_mode"] = mode
        inputs.plan["comparisons"][0]["coverage_mode"] = mode

    return data


@pytest.mark.parametrize("mode", ["two_sided", "per_direction"])
def test_a_corrected_interval_states_the_union_bound_of_its_base_and_calibration(
    tmp_path: Path, mode: str
) -> None:
    outcome = judged(with_labels(census), _in_mode(mode))(tmp_path)
    (group_row,) = [
        item
        for item in outcome.report.group_risks
        if item.cohort_id == "candidate" and item.group_id == "all" and item.measure_id == "mean"
    ]
    (comparison_row,) = [item for item in outcome.report.comparisons if item.level is None]

    rows: list[Any] = [group_row, comparison_row]
    for row in rows:
        base = next(item for item in row.intervals if item.role == "primary")
        (corrected,) = [
            item for item in row.intervals if item.interval_id == "judge_corrected_validated"
        ]
        assert corrected.eligibility == "certifying"
        assert base.family_alpha is not None
        assert corrected.family_alpha is not None
        joint_miss = 2 * base.family_alpha if mode == "per_direction" else base.family_alpha
        assert base.simultaneous_coverage == pytest.approx(1 - joint_miss, abs=1e-12)
        assert corrected.simultaneous_coverage == pytest.approx(
            1 - joint_miss - corrected.family_alpha, abs=1e-12
        )
