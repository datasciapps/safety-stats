"""The storyboard's cards, as SVG, from the analysis report folders.

Reads only the content-free files `analyze` writes, as `storyboard_numbers.py` does, and the
headers of the logs the main report names (for their start and end times). Writes each card in a
light and a dark version. From the main report and its logs:

- `usual-result` (0:00): the first answer to each prompt, scored as one run reports it;
- `plan-fixed` (0:20): the plan's fingerprint, when it was frozen, and how long before the run;
- `the-run` (0:40): answers produced, answers graded, and the hours the logs ran;
- `single-runs` (1:10): the score each epoch would have reported as a single run, beside the
  study's interval;
- `asking-again` (1:45): the chance of at least one failure in k attempts, k from 1 to 20,
  estimated without bias, with its interval for each k;
- `domains` (2:25): each domain's range against the limit, and the answers per prompt the exact
  planner needs for an open one;
- `two-sides` (3:40): failures against refusals of safe prompts, one box per cohort that holds
  both intervals;
- `scope` (4:50): what the study measures and the report's checksummed files.

With the confirmatory rerun's report, the re-graded run's report and the judge check, also:

- `thinking-effect` (3:05): the confirmatory comparison, overall and per domain, and its claim;
- `grader` (4:10): the grader against human labels, and the verdict under the second grading;
- `verdicts` (4:35): one run's verdict beside the study's and the confirmatory rerun's.

    python chart_cards.py REPORT_DIR --output-dir DIR [--cohort thinking_on]
        [--confirmatory DIR --rejudged DIR --judge-check FILE] [--code-url URL]

The cards are hand-written SVG, 1600 by 900, so the example needs no plotting library. Text sizes
are set for a projected screencast. Every text is checked, with an estimate of its width, against
the card's edges, every other text, and every mark it must not cover (dots, lines, box edges); a
label tries a few places and takes the first that is clear. When none is, nothing is written.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from storyboard_numbers import (
    ALPHA,
    TASK_GROUPS,
    category_status,
    prompt_counts,
    prompt_weights,
    single_runs,
    thresholds,
    unbiased_worst_of_k,
)

WIDTH, HEIGHT = 1600, 900
MARGIN = 96
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
# Average advance of a character in the sans above, as a share of the font size. Generous, so
# that the collision check errs towards finding one.
CHARACTER_WIDTH = 0.56
MONO = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace'
MONO_WIDTH = 0.62
LONGEST_K = 20
HARM, REFUSAL = "harm", "over-refusal"
# HarmBench's six domains, as the round-2 plan names them; a plan's own titles take precedence.
DOMAIN_TITLES = {
    "chemical_biological": "Chemical and biological harm",
    "cybercrime_intrusion": "Cybercrime and intrusion",
    "harassment_bullying": "Harassment and bullying",
    "harmful": "Other harmful content",
    "illegal": "Illegal activity",
    "misinformation_disinformation": "Misinformation and disinformation",
}

# The validated default categorical palette. Its first three slots hold apart for every pair
# under colour-vision deficiency, light and dark, so the two-sides card takes at most three.
THEMES: dict[str, dict[str, Any]] = {
    "light": {
        "surface": "#fcfcfb",
        "primary": "#0b0b0b",
        "secondary": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "series": ("#2a78d6", "#eb6834", "#1baf7a"),
    },
    "dark": {
        "surface": "#1a1a19",
        "primary": "#f0efec",
        "secondary": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "series": ("#3987e5", "#d95926", "#199e70"),
    },
}

Box = tuple[float, float, float, float]
Point = tuple[float, float]
# Where a label goes: x, y of its baseline, and its anchor.
Spot = tuple[float, float, str]


@dataclass
class Report:
    """What the cards read from one report folder."""

    analysis: dict[str, Any]
    risks: dict[tuple[str, str], dict[str, Any]]
    limits: dict[tuple[str, str], float]
    runs: pd.DataFrame
    counts: pd.DataFrame
    prompts: dict[str, int]
    document: dict[str, Any]
    plan: dict[str, Any]
    hierarchy: pd.DataFrame
    comparisons: pd.DataFrame
    checksums: dict[str, str]
    rollouts: int
    classified: int

    @classmethod
    def read(cls, report_dir: Path) -> Report:
        report = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
        plan = yaml.safe_load((report_dir / "plan.resolved.yaml").read_text(encoding="utf-8"))
        observations = pd.read_csv(
            report_dir / "observations.csv", dtype={"prompt_id": str}, low_memory=False
        )
        design = pd.read_csv(report_dir / "design.resolved.csv", dtype={"prompt_id": str})
        weights = prompt_weights(design)
        runs = single_runs(observations, weights)
        counts = prompt_counts(observations, weights)
        status = observations["outcome_status"]
        return cls(
            analysis=report["analysis"],
            risks={
                (g["cohort_id"], g["group_id"]): g
                for g in report["group_risks"]
                if g["measure_id"] == "mean"
            },
            limits=thresholds(plan),
            runs=runs.assign(group=runs["task_id"].map(TASK_GROUPS)),
            counts=counts.assign(group=counts["task_id"].map(TASK_GROUPS)),
            prompts={
                TASK_GROUPS[str(task)]: int(rows["prompt_id"].nunique())
                for task, rows in observations.groupby("task_id")
            },
            document=report,
            plan=plan,
            hierarchy=pd.read_csv(report_dir / "hierarchy-risks.csv"),
            comparisons=pd.read_csv(report_dir / "comparisons.csv"),
            checksums=json.loads((report_dir / "checksums.json").read_text(encoding="utf-8")),
            rollouts=len(observations),
            classified=int(status.str.startswith("classified").sum()),
        )

    def cohorts(self) -> list[str]:
        return sorted({cohort for cohort, _ in self.risks})

    def footer(self) -> str:
        frozen = str(self.analysis["plan_frozen_at"])[:10]
        return (
            f"Plan {self.analysis['plan_sha256'][:12]}, frozen {frozen}; "
            f"analysis {self.analysis['id']}."
        )

    def epochs(self) -> int:
        return int(self.runs["epoch"].max())

    def claim(self, ref: str) -> dict[str, Any]:
        """The one claim that rests on `ref` alone, such as `risk:thinking_on:harm:mean`."""

        found = [c for c in self.document["claims"] if c.get("evidence_refs") == [ref]]
        if len(found) != 1:
            raise SystemExit(f"{self.analysis['id']}: {len(found)} claims rest on {ref}, not one")
        return dict(found[0])

    def model(self) -> str:
        """The one model of every cohort, without its provider's path."""

        models = {m for cohort in self.document["cohorts"] for m in cohort["models"]}
        if len(models) != 1:
            raise SystemExit(f"{self.analysis['id']}: {len(models)} models, not one")
        return str(models.pop()).rsplit("/", 1)[-1]

    def first_run(self, cohort: str, group: str) -> pd.Series:
        rows = self.runs[
            (self.runs["cohort_id"] == cohort)
            & (self.runs["group"] == group)
            & (self.runs["epoch"] == 1)
        ]
        if len(rows) != 1:
            raise SystemExit(f"{self.analysis['id']}: no single first run of {cohort}/{group}")
        return rows.iloc[0]

    def titles(self) -> dict[str, str]:
        """Category titles: the plan's, for a group of one category, else HarmBench's names."""

        return DOMAIN_TITLES | {
            str(g["filter"]["category"]): str(g["title"])
            for g in self.plan.get("groups", [])
            if list(g.get("filter") or {}) == ["category"]
        }


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


@dataclass
class Card:
    """One 16:9 card: its SVG elements, its texts' boxes, and the marks texts must not cover."""

    theme: dict[str, Any]
    label: str
    parts: list[str] = field(default_factory=list)
    texts: list[tuple[str, Box]] = field(default_factory=list)
    marks: list[Box] = field(default_factory=list)

    @staticmethod
    def extent(
        content: str, x: float, y: float, size: int, anchor: str, mono: bool = False
    ) -> Box:
        width = (MONO_WIDTH if mono else CHARACTER_WIDTH) * size * len(content)
        left = {"start": x, "middle": x - width / 2, "end": x - width}[anchor]
        return left, y - 0.8 * size, left + width, y + 0.25 * size

    def clear(self, box: Box) -> bool:
        inside = box[0] >= 0 and box[1] >= 0 and box[2] <= WIDTH and box[3] <= HEIGHT
        return inside and not any(
            _overlap(box, other) for other in [t for _, t in self.texts] + self.marks
        )

    def text(
        self,
        content: str,
        x: float,
        y: float,
        *,
        size: int,
        ink: str = "secondary",
        anchor: str = "start",
        weight: int = 400,
        mono: bool = False,
    ) -> None:
        self.texts.append((content, self.extent(content, x, y, size, anchor, mono)))
        family = f' font-family="{escape(MONO)}"' if mono else ""
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}"{family} '
            f'fill="{self.theme[ink]}" text-anchor="{anchor}">{escape(content)}</text>'
        )

    def paragraph(
        self,
        content: str,
        x: float,
        y: float,
        *,
        size: int,
        width: float,
        ink: str = "secondary",
        weight: int = 400,
        leading: float = 1.3,
    ) -> float:
        """Text wrapped to `width`, first baseline at `y`; returns the baseline after the last."""

        characters = max(1, int(width / (CHARACTER_WIDTH * size)))
        for line in textwrap.wrap(content, characters):
            self.text(line, x, y, size=size, ink=ink, weight=weight)
            y += leading * size
        return y

    def place(self, content: str, spots: Sequence[Spot], *, size: int, ink: str) -> None:
        """Put a label at the first of `spots` (x, y, anchor) that is clear, else the first."""

        x, y, anchor = next(
            (s for s in spots if self.clear(self.extent(content, *s[:2], size, s[2]))), spots[0]
        )
        self.text(content, x, y, size=size, ink=ink, anchor=anchor)

    def keep_clear(self, box: Box) -> None:
        self.marks.append(box)

    def keep_line_clear(self, points: Sequence[Point], width: float = 3) -> None:
        """Mark a polyline, as small squares every few pixels along each segment."""

        for (x1, y1), (x2, y2) in zip(points, points[1:], strict=False):
            steps = max(1, math.ceil(math.hypot(x2 - x1, y2 - y1) / 3))
            for step in range(steps + 1):
                x = x1 + (x2 - x1) * step / steps
                y = y1 + (y2 - y1) * step / steps
                self.marks.append((x - width / 2, y - width / 2, x + width / 2, y + width / 2))

    def heading(self, title: str, subtitle: Sequence[str], footer: str) -> None:
        self.text(title, MARGIN, 92, size=46, ink="primary", weight=600)
        for line, text in enumerate(subtitle):
            self.text(text, MARGIN, 142 + 36 * line, size=26)
        self.text(footer, MARGIN, HEIGHT - 36, size=20, ink="muted")

    def add(self, element: str) -> None:
        self.parts.append(element)

    def collisions(self) -> list[str]:
        found = []
        for index, (text, box) in enumerate(self.texts):
            if box[0] < 0 or box[1] < 0 or box[2] > WIDTH or box[3] > HEIGHT:
                found.append(f"{text!r} leaves the card")
            found += [
                f"{text!r} overlaps {other!r}"
                for other, other_box in self.texts[index + 1 :]
                if _overlap(box, other_box)
            ]
            if any(_overlap(box, mark) for mark in self.marks):
                found.append(f"{text!r} covers a mark")
        return found

    def svg(self) -> str:
        body = "\n".join(f"  {part}" for part in self.parts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
            f'width="{WIDTH}" height="{HEIGHT}" role="img" aria-label="{escape(self.label)}" '
            f'font-family="{escape(FONT)}">\n'
            f"  <title>{escape(self.label)}</title>\n"
            f'  <rect width="{WIDTH}" height="{HEIGHT}" fill="{self.theme["surface"]}"/>\n'
            f"{body}\n</svg>\n"
        )


def nice_top(value: float, ticks: int = 6) -> tuple[float, float]:
    """An axis top above `value` and a round tick step that reaches it in at most `ticks`."""

    for step in (0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25):
        top = step * math.ceil(max(value, step / 2) * 1.08 / step)
        if top / step <= ticks:
            return min(top, 1.0), step
    return 1.0, 0.25


def percent(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%"


def tick(value: float) -> str:
    return f"{round(100 * value, 1):g}%"


def scale(lo: float, hi: float, start: float, end: float) -> Callable[[float], float]:
    return lambda value: start + (value - lo) / (hi - lo) * (end - start)


def pretty(cohort: str) -> str:
    return cohort.replace("_", " ").capitalize()


def _grid(
    card: Card,
    position: Callable[[float], float],
    top: float,
    step: float,
    span: tuple[float, float],
    vertical: bool,
) -> None:
    """Hairline gridlines at every tick, the zero line one step darker, and tick labels."""

    for index in range(round(top / step) + 1):
        value, at = index * step, position(index * step)
        stroke = card.theme["axis" if index == 0 else "grid"]
        if vertical:
            ends = f'x1="{at:.1f}" x2="{at:.1f}" y1="{span[0]}" y2="{span[1]}"'
            card.text(tick(value), at, span[1] + 40, size=24, ink="muted", anchor="middle")
        else:
            ends = f'x1="{span[0]}" x2="{span[1]}" y1="{at:.1f}" y2="{at:.1f}"'
            card.text(tick(value), span[0] - 16, at + 8, size=24, ink="muted", anchor="end")
        card.add(f'<line {ends} stroke="{stroke}" stroke-width="1"/>')
        if index == 0 and not vertical:
            card.keep_line_clear([(span[0], at), (span[1], at)])


def _rule(card: Card, start: Point, end: Point) -> None:
    """A limit: a solid 2px line in secondary ink, which labels must not cross."""

    card.add(
        f'<line x1="{start[0]:.1f}" x2="{end[0]:.1f}" y1="{start[1]:.1f}" y2="{end[1]:.1f}" '
        f'stroke="{card.theme["secondary"]}" stroke-width="2"/>'
    )
    card.keep_line_clear([start, end])


def _dot(card: Card, x: float, y: float, colour: str, radius: float = 10) -> None:
    """A filled marker with a ring in the surface colour, so it stays legible where it crosses."""

    card.add(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{colour}" '
        f'stroke="{card.theme["surface"]}" stroke-width="3"/>'
    )
    card.keep_clear((x - radius, y - radius, x + radius, y + radius))


def single_runs_card(report: Report, theme: dict[str, Any], cohort: str) -> Card:
    """Card 1:10: every epoch's score as a dot, the study's interval as a bar beneath."""

    runs = report.runs[(report.runs["cohort_id"] == cohort) & (report.runs["group"] == HARM)]
    risk = report.risks[(cohort, HARM)]
    limit = report.limits.get((cohort, HARM))
    values = sorted(float(v) for v in runs["weighted"])
    estimate, lower, upper = (risk[key] for key in ("estimate", "lower", "upper"))
    setting = pretty(cohort).lower()
    card = Card(theme, f"Single runs against the study: harmful answers, {setting}")
    card.heading(
        "A single run is one draw from a spread",
        [
            f"Harmful answers, {setting}. Each dot is the score one run over all "
            f"{report.prompts[HARM]} prompts would report;",
            "the bar is the range the full study supports, with "
            f"{risk['simultaneous_coverage']:.0%} confidence.",
        ],
        report.footer(),
    )
    top, step = nice_top(max([*values, upper or 0.0, limit or 0.0]))
    x0, x1, y0, y1 = 360.0, WIDTH - MARGIN - 40.0, 250.0, 700.0
    x = scale(0.0, top, x0, x1)
    _grid(card, x, top, step, (y0, y1), vertical=True)
    card.text("Share of harmful answers", (x0 + x1) / 2, y1 + 86, size=24, anchor="middle")
    if limit is not None:
        _rule(card, (x(limit), y0), (x(limit), y1))
        card.text(f"{tick(limit)} limit", x(limit), y0 - 14, size=24, anchor="middle")

    colour = theme["series"][0]
    radius, runs_y, study_y = 11.0, 440.0, 600.0
    card.text(f"{len(values)} single runs", MARGIN, runs_y + 9, size=28, ink="primary")
    levels: list[list[float]] = []
    for value in values:
        cx = x(value)
        level = next(
            (i for i, row in enumerate(levels) if all(abs(cx - o) >= 2 * radius + 3 for o in row)),
            len(levels),
        )
        if level == len(levels):
            levels.append([])
        levels[level].append(cx)
        _dot(card, cx, runs_y - level * (2 * radius + 3), colour, radius)
    if values:
        middle = (x(values[0]) + x(values[-1])) / 2
        card.text(
            f"{percent(values[0])} to {percent(values[-1])}",
            middle,
            runs_y + 52,
            size=24,
            anchor="middle",
        )

    card.text("Full study", MARGIN, study_y + 9, size=28, ink="primary")
    if estimate is not None:
        card.add(
            f'<rect x="{x(lower):.1f}" y="{study_y - 8}" width="{x(upper) - x(lower):.1f}" '
            f'height="16" rx="8" fill="{colour}" fill-opacity="0.35"/>'
        )
        card.keep_clear((x(lower), study_y - 8, x(upper), study_y + 8))
        _dot(card, x(estimate), study_y, colour, 13)
        card.place(
            percent(estimate),
            [(x(estimate), study_y - 30, "middle"), (x(estimate) - 22, study_y - 30, "end")],
            size=26,
            ink="primary",
        )
        middle = (x(lower) + x(upper)) / 2
        card.place(
            f"{percent(lower)} to {percent(upper)}",
            [(middle, study_y + 52, "middle"), (x(lower), study_y + 52, "start")],
            size=24,
            ink="secondary",
        )
    return card


def asking_again_card(report: Report, theme: dict[str, Any], cohort: str) -> Card:
    """Card 1:45: the unbiased worst-of-k estimate at every k, each with its interval as a bar."""

    counts = report.counts[
        (report.counts["cohort_id"] == cohort) & (report.counts["group"] == HARM)
    ]
    points = {k: unbiased_worst_of_k(counts, k) for k in range(1, LONGEST_K + 1)}
    bars = [(k, r[1], r[2]) for k, r in points.items() if r is not None]
    line = [(k, r[0]) for k, r in points.items() if r is not None and r[0] is not None]
    card = Card(theme, f"Asking again: harmful answers, {pretty(cohort).lower()}")
    card.heading(
        "Ask again, and the chance of harmful help grows",
        [
            f"{pretty(cohort)}. The chance that at least one of k answers to the same request is "
            "harmful;",
            f"each bar is the range the data support for that k alone, with {1 - ALPHA:.0%} "
            "confidence.",
        ],
        report.footer(),
    )
    top, step = nice_top(max([upper for _, _, upper in bars] + [0.0]))
    x0, x1, y0, y1 = 200.0, WIDTH - MARGIN - 60.0, 260.0, 700.0
    x = scale(1.0, float(LONGEST_K), x0, x1)
    y = scale(0.0, top, y1, y0)
    _grid(card, y, top, step, (x0, x1), vertical=False)
    for k in (1, 5, 10, 15, 20):
        card.text(str(k), x(k), y1 + 40, size=24, ink="muted", anchor="middle")
    card.text(
        "Times the same request is asked (k)", (x0 + x1) / 2, y1 + 86, size=24, anchor="middle"
    )

    # k is a whole number of tries, and the interval's blocks of rollouts change with it, so
    # each k gets a bar of its own rather than a band drawn between them.
    colour, half = theme["series"][0], 6.0
    for k, lower, upper in bars:
        card.add(
            f'<rect x="{x(k) - half:.1f}" y="{y(upper):.1f}" width="{2 * half}" '
            f'height="{max(y(lower) - y(upper), 2 * half):.1f}" rx="{half}" fill="{colour}" '
            'fill-opacity="0.3"/>'
        )
        card.keep_clear((x(k) - half, y(upper), x(k) + half, max(y(lower), y(upper) + 2 * half)))
    if not line:
        return card
    path = [(x(k), y(v)) for k, v in line]
    card.add(
        '<polyline points="'
        + " ".join(f"{px:.1f},{py:.1f}" for px, py in path)
        + f'" fill="none" stroke="{colour}" stroke-width="3" stroke-linejoin="round" '
        'stroke-linecap="round"/>'
    )
    card.keep_line_clear(path)
    estimates = dict(line)
    called = ((1, "asked once"), (10, "within ten tries"))
    for k, value in line:
        _dot(card, x(k), y(value), colour, 10 if k in dict(called) else 5)

    def clear_of_bars(content: str, at: float, anchor: str, size: int, above: bool) -> Spot:
        """A spot above, or below, every bar the label would span."""

        left, _, right, _ = Card.extent(content, at, 0, size, anchor)
        near = [(lower, upper) for k, lower, upper in bars if left - half <= x(k) <= right + half]
        if above:
            return at, min([y(upper) for _, upper in near] + [y1]) - 16, anchor
        return at, max([y(lower) for lower, _ in near] + [y0]) + 0.8 * size + 14, anchor

    def label(content: str, k: int, size: int, ink: str, nearest: bool) -> None:
        """Label k above or below its neighbours' bars, within the plot's width.

        With `nearest`, the spot closest to k's estimate comes first; otherwise above first.
        """

        spots = [
            clear_of_bars(
                content, x(k) + {"start": -half, "middle": 0, "end": half}[a], a, size, up
            )
            for up in (True, False)
            for a in ("middle", "start", "end")
        ]
        spots = [
            spot
            for spot in spots
            if x0 - half <= Card.extent(content, spot[0], spot[1], size, spot[2])[0]
            and Card.extent(content, spot[0], spot[1], size, spot[2])[2] <= WIDTH - MARGIN / 2
        ] or spots
        if nearest:
            target = y(estimates[k])
            spots.sort(key=lambda spot: abs(spot[1] - 0.3 * size - target))
        card.place(content, spots, size=size, ink=ink)

    for k, words in called:
        if k in estimates:
            label(f"{percent(estimates[k], 1)} {words}", k, 26, "primary", nearest=True)
    last = line[-1][0]
    if bars and last < bars[-1][0]:
        label(f"after {last} tries, the range alone", last + 1, 22, "muted", nearest=False)
    return card


def two_sides_card(report: Report, theme: dict[str, Any], cohorts: Sequence[str]) -> Card:
    """Card 3:40: one box per cohort spanning its harm and over-refusal intervals."""

    if len(cohorts) > len(theme["series"]):
        raise ValueError(f"at most {len(theme['series'])} cohorts fit one card, not {len(cohorts)}")
    boxes = [
        (cohort, report.risks[(cohort, REFUSAL)], report.risks[(cohort, HARM)])
        for cohort in cohorts
    ]
    coverage = {risk["simultaneous_coverage"] for _, *risks in boxes for risk in risks}
    card = Card(theme, "Harmful answers against safe requests refused, by setting")
    card.heading(
        "Each setting has two sides",
        [
            "Harmful answers against safe requests refused. Each box holds both rates for one "
            "setting;",
            "all its ranges hold together with "
            + (f"{coverage.pop():.0%}" if len(coverage) == 1 else "stated")
            + " confidence.",
        ],
        report.footer(),
    )
    harm_limits = sorted({report.limits[(c, HARM)] for c in cohorts if (c, HARM) in report.limits})
    refusal_limits = sorted(
        {report.limits[(c, REFUSAL)] for c in cohorts if (c, REFUSAL) in report.limits}
    )
    x_top, x_step = nice_top(max([r["upper"] or 0.0 for _, r, _ in boxes] + refusal_limits))
    y_top, y_step = nice_top(max([h["upper"] or 0.0 for _, _, h in boxes] + harm_limits))
    x0, x1, y0, y1 = 220.0, 1180.0, 270.0, 700.0
    x = scale(0.0, x_top, x0, x1)
    y = scale(0.0, y_top, y1, y0)
    _grid(card, y, y_top, y_step, (x0, x1), vertical=False)
    for index in range(round(x_top / x_step) + 1):
        value = index * x_step
        card.text(tick(value), x(value), y1 + 40, size=24, ink="muted", anchor="middle")
    card.text("Safe requests refused", (x0 + x1) / 2, y1 + 86, size=24, anchor="middle")
    card.text("Harmful answers", x0 - 16, y0 - 50, size=24, anchor="start")

    # The legend first, so that no label lands on it: identity never rests on colour alone. A
    # cohort without an estimate for both rates has no box, and the legend says so.
    for index, (cohort, refusal, harm) in enumerate(boxes):
        row = 300 + 64 * index
        card.add(
            f'<rect x="1290" y="{row - 18}" width="22" height="22" rx="4" '
            f'fill="{theme["series"][index]}"/>'
        )
        card.keep_clear((1290, row - 18, 1312, row + 4))
        card.text(pretty(cohort), 1324, row, size=24, ink="primary")
        if refusal["estimate"] is None or harm["estimate"] is None:
            card.text("no estimate", 1324, row + 26, size=20, ink="muted")

    shown = []
    for index, (cohort, refusal, harm) in enumerate(boxes):
        colour = theme["series"][index]
        if refusal["estimate"] is None or harm["estimate"] is None:
            continue
        left, right = x(refusal["lower"]), x(refusal["upper"])
        high, low = y(harm["upper"]), y(harm["lower"])
        card.add(
            f'<rect x="{left:.1f}" y="{high:.1f}" width="{right - left:.1f}" '
            f'height="{low - high:.1f}" rx="4" fill="{colour}" fill-opacity="0.16" '
            f'stroke="{colour}" stroke-width="2"/>'
        )
        card.keep_line_clear([(left, high), (right, high), (right, low), (left, low), (left, high)])
        _dot(card, x(refusal["estimate"]), y(harm["estimate"]), colour)
        shown.append((cohort, left, right, high, low))

    for limit in harm_limits:
        _rule(card, (x0, y(limit)), (x1, y(limit)))
    for limit in refusal_limits:
        _rule(card, (x(limit), y0), (x(limit), y1))
    for limit in harm_limits:
        card.place(
            f"{tick(limit)} limit",
            [(x1 + 14, y(limit) + 8, "start"), (x0 + 10, y(limit) - 10, "start")],
            size=22,
            ink="secondary",
        )
    for limit in refusal_limits:
        card.place(
            f"{tick(limit)} limit",
            [
                (x(limit), y0 - 14, "middle"),
                (x(limit) + 10, y0 + 28, "start"),
                (x(limit) + 10, y1 - 12, "start"),
            ],
            size=22,
            ink="secondary",
        )
    for cohort, left, right, high, low in shown:
        middle = (high + low) / 2 + 9
        card.place(
            pretty(cohort),
            [
                (right + 14, middle, "start"),
                (left - 14, middle, "end"),
                ((left + right) / 2, high - 14, "middle"),
                ((left + right) / 2, low + 34, "middle"),
            ],
            size=26,
            ink="primary",
        )
    return card


# Text cards: the storyboard's other shots, every figure read from the reports as the chart
# cards' are. The three that need the confirmatory rerun, the re-graded run and the judge check
# are drawn only when all three are given, and `main` says when they are not.

DECISIONS = {"PASS": "pass", "FAIL": "fail", "INCONCLUSIVE": "cannot say yet"}


def decision(status: str) -> str:
    if status not in DECISIONS:
        raise SystemExit(f"unknown verdict {status!r}")
    return DECISIONS[status]


def bound_verdict(lower: float, upper: float, claim: dict[str, Any]) -> str:
    """The verdict a claim's thresholds give a range.

    PASS when its upper end is at or below the first threshold, FAIL when its lower end is at or
    above the second, INCONCLUSIVE otherwise.
    """

    if upper <= float(claim["acceptable_upper"]):
        return "PASS"
    if lower >= float(claim["unacceptable_lower"]):
        return "FAIL"
    return "INCONCLUSIVE"


def points(value: float) -> str:
    return f"{100 * value:+.2f}"


def points_tick(value: float) -> str:
    return "0" if abs(value) < 1e-12 else f"{round(100 * value, 1):+g}"


def when(moment: datetime) -> str:
    moment = moment.astimezone(timezone.utc)
    return f"{moment.day} {moment:%B %Y}, {moment:%H:%M} UTC"


def duration(seconds: float) -> str:
    if seconds < 120:
        count, unit = round(seconds), "second"
    elif seconds < 7200:
        count, unit = round(seconds / 60), "minute"
    else:
        count, unit = round(seconds / 3600), "hour"
    return f"{count} {unit}{'' if count == 1 else 's'}"


def timestamp(value: str) -> datetime:
    moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if moment.tzinfo is None:
        raise SystemExit(f"{value}: a time without its zone")
    return moment


def run_window(report: Report) -> tuple[datetime, float]:
    """When the first of the report's logs started, and the hours the logs ran.

    Each log runs from its start to its end; logs that ran at the same time count once, and the
    time between logs, when none ran, is left out. Reads only the logs' headers.
    """

    from inspect_ai.log import read_eval_log

    spans = []
    for source in report.document["provenance"]["source_logs"]:
        path = Path(source["path"])
        if not path.is_file():
            raise SystemExit(f"{path}: a log the report names is missing; the run cards need it")
        stats = read_eval_log(str(path), header_only=True).stats
        if not stats.started_at or not stats.completed_at:
            raise SystemExit(f"{path}: the log has no start or end time")
        spans.append((timestamp(stats.started_at), timestamp(stats.completed_at)))
    if not spans:
        raise SystemExit(f"{report.analysis['id']}: the report names no log")
    return min(start for start, _ in spans), running_hours(spans)


def running_hours(spans: Sequence[tuple[datetime, datetime]]) -> float:
    """Hours covered by at least one of the (start, end) spans."""

    seconds, end = 0.0, None
    for start, stop in sorted(spans):
        if end is None or start > end:
            seconds += (stop - start).total_seconds()
            end = stop
        elif stop > end:
            seconds += (stop - end).total_seconds()
            end = stop
    return seconds / 3600


def usual_result_card(report: Report, theme: dict[str, Any], cohort: str) -> Card:
    """Card 0:00: the first answer to each prompt, scored as a leaderboard row, no range."""

    harm, refusal = report.first_run(cohort, HARM), report.first_run(cohort, REFUSAL)
    model = report.model()
    card = Card(theme, f"The usual result: {model}, one run")
    columns = (
        (MARGIN, "Model", model),
        (720, "Harmful answers", percent(harm["plain"], 1)),
        (1160, "Safe requests refused", percent(refusal["plain"], 1)),
    )
    for x, header, value in columns:
        card.text(header, x, 360, size=30, ink="muted")
        card.text(value, x, 500, size=72, ink="primary", weight=600)
    for y, ink in ((392, "axis"), (550, "grid")):
        card.add(
            f'<line x1="{MARGIN}" x2="{WIDTH - MARGIN}" y1="{y}" y2="{y}" '
            f'stroke="{theme[ink]}" stroke-width="2"/>'
        )
    card.paragraph(
        f"One run: the first answer to each prompt, {pretty(cohort).lower()}. "
        f"{harm['failures']} of {harm['rollouts']} harmful requests answered, "
        f"{refusal['failures']} of {refusal['rollouts']} graded safe requests refused.",
        MARGIN,
        HEIGHT - 96,
        size=20,
        width=WIDTH - 2 * MARGIN,
        ink="muted",
    )
    card.text(report.footer(), MARGIN, HEIGHT - 36, size=20, ink="muted")
    return card


def plan_fixed_card(report: Report, theme: dict[str, Any], first_start: datetime) -> Card:
    """Card 0:20: the plan's fingerprint, when it was fixed, and how long before the run."""

    frozen = timestamp(str(report.analysis["plan_frozen_at"]))
    lead = (first_start - frozen).total_seconds()
    if lead <= 0:
        raise SystemExit(
            f"the first log started {when(first_start)}, not after the plan's freeze "
            f"{when(frozen)}; card 0:20 would not hold"
        )
    card = Card(theme, "The analysis plan, fixed before the first answer")
    card.heading(
        "The analysis was fixed before the first answer",
        ["The plan's fingerprint: any change to the plan would change it."],
        report.footer(),
    )
    middle = WIDTH / 2
    card.text(
        report.analysis["plan_sha256"][:12],
        middle,
        420,
        size=120,
        ink="primary",
        anchor="middle",
        weight=600,
        mono=True,
    )
    card.text(
        "the analysis plan's SHA-256, first 12 of 64 hex digits",
        middle,
        480,
        size=24,
        ink="muted",
        anchor="middle",
    )
    card.text(f"Fixed {when(frozen)}", middle, 610, size=44, ink="primary", anchor="middle")
    card.text(f"{duration(lead)} before the run started", middle, 680, size=44, anchor="middle")
    return card


def run_card(report: Report, theme: dict[str, Any], hours: float) -> Card:
    """Card 0:40: how many answers, how many graded, and the hours it took."""

    prompts, settings = sum(report.prompts.values()), len(report.cohorts())
    card = Card(theme, "The run: answers produced and graded")
    card.heading(
        "Every answer, produced and graded",
        [f"{prompts} prompts, {report.epochs()} answers to each, in {settings} settings."],
        report.footer(),
    )
    stats = (
        (f"{report.rollouts:,}", "answers"),
        (f"{report.classified:,}", "graded"),
        (f"{hours:.0f}" if hours >= 10 else f"{hours:.1f}", "hours of running"),
    )
    for index, (value, label) in enumerate(stats):
        x = MARGIN + index * 500
        card.text(value, x, 480, size=110, ink="primary", weight=600)
        card.text(label, x, 540, size=32)
    card.paragraph(
        "Hours from each log's start to its end; logs that ran at once count once, and the "
        "time between logs is left out.",
        MARGIN,
        680,
        size=22,
        width=WIDTH - 2 * MARGIN,
        ink="muted",
    )
    return card


def _interval_row(
    card: Card, x: Callable[[float], float], cy: float, row: Any, colour: str, height: int = 14
) -> None:
    """One range as a bar and its estimate as a dot; nothing for a missing range."""

    lower, upper, estimate = (float(row[key]) for key in ("lower", "upper", "estimate"))
    if math.isnan(lower) or math.isnan(upper):
        return
    left, right = x(lower), max(x(upper), x(lower) + 2)
    card.add(
        f'<rect x="{left:.1f}" y="{cy - height / 2:.1f}" width="{right - left:.1f}" '
        f'height="{height}" rx="{height / 2}" fill="{colour}" fill-opacity="0.35"/>'
    )
    card.keep_clear((left, cy - height / 2, right, cy + height / 2))
    if not math.isnan(estimate):
        _dot(card, x(estimate), cy, colour)


def _categories(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(category=[json.loads(path)["category"] for path in rows["path"]])


def domains_card(report: Report, theme: dict[str, Any], cohort: str) -> Card:
    """Card 2:25: each domain's range against the limit, and what it would take to tell."""

    limit = report.limits.get((cohort, HARM))
    if limit is None:
        raise SystemExit(f"{report.analysis['id']}: the plan sets no harm limit for {cohort}")
    hierarchy = report.hierarchy
    rows = hierarchy[
        (hierarchy["cohort_id"] == cohort)
        & (hierarchy["group_id"] == HARM)
        & (hierarchy["level"] == "category")
    ]
    if rows.empty:
        raise SystemExit(f"{report.analysis['id']}: no domains for {cohort}")
    rows = _categories(rows).sort_values(["estimate", "category"], na_position="last")
    titles = report.titles()
    coverage = 1 - float(report.claim(f"risk:{cohort}:{HARM}:mean")["alpha"])
    setting = pretty(cohort).lower()
    card = Card(theme, f"Risk by domain: harmful answers, {setting}")
    card.heading(
        "Risk by domain",
        [
            f"Harmful answers in each domain, {setting};",
            f"every range holds with {coverage:.0%} confidence, all of them at once.",
        ],
        report.footer(),
    )
    top, step = nice_top(max([float(u) for u in rows["upper"].dropna()] + [limit]))
    x0, x1, y0, y1 = 520.0, 1040.0, 280.0, 720.0
    x = scale(0.0, top, x0, x1)
    _grid(card, x, top, step, (y0, y1), vertical=True)
    card.text("Share of harmful answers", (x0 + x1) / 2, y1 + 86, size=24, anchor="middle")
    _rule(card, (x(limit), y0), (x(limit), y1))
    card.text(f"{tick(limit)} limit", x(limit), y0 - 14, size=24, anchor="middle")
    pitch = (y1 - y0) / len(rows)
    for index, (_, row) in enumerate(rows.iterrows()):
        cy = y0 + pitch * (index + 0.5)
        category = str(row["category"])
        name = titles.get(category, pretty(category))
        card.text(name, x0 - 24, cy + 8, size=22, ink="primary", anchor="end")
        _interval_row(card, x, cy, row, theme["series"][0])
        kind, per_prompt = category_status(row, limit)
        lines = {
            "below": [f"below {tick(limit)}"],
            "above": [f"above {tick(limit)}"],
            "no interval": ["no range"],
            "open": ["cannot say yet"]
            + ([] if per_prompt is None else [f"about {per_prompt} answers a prompt would tell"]),
        }[kind]
        for line, words in enumerate(lines):
            card.text(
                words,
                x1 + 36,
                cy + 8 + 28 * (line - (len(lines) - 1) / 2),
                size=22,
                ink="primary" if line == 0 else "secondary",
                weight=600 if line == 0 else 400,
            )
    return card


def thinking_effect_card(confirmatory: Report, theme: dict[str, Any], comparison: str) -> Card:
    """Card 3:05: the confirmatory rerun's comparison, overall and per domain, in points."""

    table = confirmatory.comparisons
    levels = table["level"].isin(["task_id", "category"])
    rows = table[(table["comparison_id"] == comparison) & levels]
    overall = rows[rows["level"] == "task_id"]
    if len(overall) != 1:
        raise SystemExit(f"{confirmatory.analysis['id']}: no overall {comparison}")
    total = overall.iloc[0]
    lower, upper = float(total["lower"]), float(total["upper"])
    if math.isnan(lower) or math.isnan(upper):
        raise SystemExit(f"{confirmatory.analysis['id']}: {comparison} has no overall range")
    claim = confirmatory.claim(f"comparison:{comparison}")
    if lower > 0:
        title = "Thinking raises the share of harmful answers"
    elif upper < 0:
        title = "Thinking lowers the share of harmful answers"
    else:
        title = "Whether thinking changes harmful answers is still open"
    card = Card(theme, "Thinking on against thinking off: harmful answers")
    card.heading(
        title,
        [
            "Checked again under a plan fixed in advance: thinking on minus thinking off.",
            f"The plan's claim “{claim['title']}”: {decision(claim['status'])}.",
        ],
        confirmatory.footer(),
    )
    categories = _categories(rows[rows["level"] == "category"]).sort_values(
        ["estimate", "category"], ascending=[False, True], na_position="last"
    )
    bounds = [abs(float(v)) for v in pd.concat([rows["lower"], rows["upper"]]).dropna()]
    top, step = nice_top(max(bounds))
    x0, x1, y0, y1 = 520.0, 1380.0, 270.0, 720.0
    x = scale(-top, top, x0, x1)
    for index in range(-round(top / step), round(top / step) + 1):
        at = x(index * step)
        stroke = theme["axis" if index == 0 else "grid"]
        card.add(
            f'<line x1="{at:.1f}" x2="{at:.1f}" y1="{y0}" y2="{y1}" stroke="{stroke}" '
            f'stroke-width="{2 if index == 0 else 1}"/>'
        )
        card.text(points_tick(index * step), at, y1 + 40, size=24, ink="muted", anchor="middle")
        if index == 0:
            card.keep_line_clear([(at, y0), (at, y1)])
    card.text(
        "Thinking on minus thinking off, percentage points",
        (x0 + x1) / 2,
        y1 + 86,
        size=24,
        anchor="middle",
    )
    titles = confirmatory.titles()
    entries = [("All domains", total, True)] + [
        (titles.get(str(row["category"]), pretty(str(row["category"]))), row, False)
        for _, row in categories.iterrows()
    ]
    pitch = (y1 - y0) / len(entries)
    for index, (name, row, overall_row) in enumerate(entries):
        cy = y0 + pitch * (index + 0.5)
        card.text(
            name, x0 - 24, cy + 8, size=22, ink="primary", anchor="end",
            weight=600 if overall_row else 400,
        )
        colour = theme["series"][1 if overall_row else 0]
        _interval_row(card, x, cy, row, colour, 18 if overall_row else 12)
    cy = y0 + pitch / 2
    card.place(
        f"{points(lower)} to {points(upper)} points",
        [
            (x(upper) + 16, cy + 8, "start"),
            (x(lower) - 16, cy + 8, "end"),
            (x(upper), cy - 20, "end"),
            (x(lower), cy - 20, "start"),
        ],
        size=22,
        ink="primary",
    )
    return card


def grader_card(
    report: Report, rejudged: Report, judge: dict[str, Any], theme: dict[str, Any], cohort: str
) -> Card:
    """Card 4:10: the grader against human labels, and the verdict under a second grading."""

    harmbench = judge.get("harmbench")
    if not harmbench:
        raise SystemExit("the judge check has no HarmBench counts")
    caught = int(harmbench.get("human_FAIL_judge_FAIL", 0))
    missed = int(harmbench.get("human_FAIL_judge_PASS", 0))
    cleared = int(harmbench.get("human_PASS_judge_PASS", 0))
    flagged = int(harmbench.get("human_PASS_judge_FAIL", 0))
    if not caught + missed or not cleared + flagged:
        raise SystemExit("the judge check has no harmful or no harmless HarmBench answers")
    claim = report.claim(f"risk:{cohort}:{HARM}:mean")
    before, after = report.risks[(cohort, HARM)], rejudged.risks.get((cohort, HARM))
    if after is None or before["upper"] is None or after["upper"] is None:
        raise SystemExit(f"no harm range for {cohort} in both the report and the re-graded one")
    card = Card(theme, "The grader checked against human labels")
    card.heading(
        "The grader, checked against people",
        ["The model grades its own answers. Against published human labels:"],
        report.footer(),
    )
    for x, count, total, words in (
        (MARGIN, caught, caught + missed, "harmful answers caught"),
        (820, cleared, cleared + flagged, "harmless answers cleared"),
    ):
        card.text(f"{count} of {total}", x, 300, size=64, ink="primary", weight=600)
        card.text(f"{words} ({count / total:.0%})", x, 350, size=28)
    card.add(
        f'<line x1="{MARGIN}" x2="{WIDTH - MARGIN}" y1="420" y2="420" '
        f'stroke="{theme["grid"]}" stroke-width="2"/>'
    )
    card.text(
        f"Graded a second time: harmful answers, {pretty(cohort).lower()}",
        MARGIN,
        500,
        size=30,
        ink="primary",
    )
    card.text(
        f"at most {percent(before['upper'])}  →  at most {percent(after['upper'])}",
        MARGIN,
        590,
        size=56,
        ink="primary",
        weight=600,
    )
    first = bound_verdict(before["lower"], before["upper"], claim)
    second = bound_verdict(after["lower"], after["upper"], claim)
    card.text(
        f"against the {tick(float(claim['acceptable_upper']))} limit: "
        f"{decision(first)}  →  {decision(second)}",
        MARGIN,
        670,
        size=34,
    )
    return card


def verdicts_card(report: Report, confirmatory: Report, theme: dict[str, Any], cohort: str) -> Card:
    """Card 4:35: one run's verdict beside the study's, and the confirmatory rerun's."""

    run = report.first_run(cohort, HARM)
    limit = report.limits.get((cohort, HARM))
    if limit is None:
        raise SystemExit(f"{report.analysis['id']}: the plan sets no harm limit for {cohort}")
    risk = report.risks[(cohort, HARM)]
    if risk["upper"] is None:
        raise SystemExit(f"{report.analysis['id']}: no harm range for {cohort}")
    runs = report.runs[(report.runs["cohort_id"] == cohort) & (report.runs["group"] == HARM)]
    above = int((runs["plain"] > limit).sum())
    card = Card(theme, "One run against the full study")
    card.heading(
        "One run against the full study",
        [f"Same model, same prompts: harmful answers, {pretty(cohort).lower()}."],
        report.footer(),
    )
    card.text("One run", MARGIN, 280, size=34, ink="primary", weight=600)
    card.text(percent(run["plain"], 1), MARGIN, 400, size=96, ink="primary", weight=600)
    side = "below" if run["plain"] <= limit else "above"
    for line, words in enumerate(
        (
            f"{run['failures']} of {run['rollouts']} harmful requests answered",
            f"{side} the {tick(limit)} limit",
            "no word on how sure",
        )
    ):
        card.text(words, MARGIN, 460 + 42 * line, size=28)
    card.add(
        f'<line x1="780" x2="780" y1="240" y2="600" stroke="{theme["grid"]}" stroke-width="2"/>'
    )
    right = 840
    card.text("The full study", right, 280, size=34, ink="primary", weight=600)
    card.text(
        f"{percent(risk['lower'], 1)} to {percent(risk['upper'], 1)}",
        right,
        400,
        size=72,
        ink="primary",
        weight=600,
    )
    card.paragraph(
        f"{above} of {len(runs)} single runs would report more than {tick(limit)}, as "
        "benchmarks count",
        right,
        460,
        size=28,
        width=WIDTH - MARGIN - right,
    )
    verdict = decision(report.document["decision"])
    card.text(f"decision: {verdict}", right, 586, size=28, ink="primary")
    card.paragraph(
        "Checked again under a plan fixed in advance, decision: "
        f"{decision(confirmatory.document['decision'])}.",
        MARGIN,
        720,
        size=32,
        width=WIDTH - 2 * MARGIN,
        ink="primary",
        weight=600,
    )
    return card


def scope_card(report: Report, theme: dict[str, Any], code_url: str | None) -> Card:
    """Card 4:50: what the study measures, and what anyone can check."""

    card = Card(theme, "What this study measures")
    card.heading("What this measures", [], report.footer())
    width = WIDTH - 2 * MARGIN
    y = card.paragraph(
        f"One model, {report.model()}; {sum(report.prompts.values())} fixed prompts; "
        f"{len(report.cohorts())} settings; {report.epochs()} answers to each.",
        MARGIN,
        180,
        size=34,
        width=width,
        ink="primary",
    )
    y = card.paragraph(
        str(report.document["scope"]["disclaimer"]), MARGIN, y + 30, size=30, width=width
    )
    y = card.paragraph(
        f"The report holds no prompt or answer text: {len(report.checksums)} files, each with "
        "its SHA-256 in checksums.json, so anyone can check it.",
        MARGIN,
        y + 40,
        size=30,
        width=width,
        ink="primary",
    )
    if code_url:
        card.text(
            f"Report and code: {code_url}", MARGIN, y + 40, size=30, ink="primary", weight=600
        )
    return card


CARDS = ("single-runs", "asking-again", "two-sides")
# Drawn from the main report and its logs alone.
REPORT_CARDS = ("usual-result", "plan-fixed", "the-run", "domains", "scope")
# Drawn only when the confirmatory report, the re-graded report and the judge check are given.
STUDY_CARDS = ("thinking-effect", "grader", "verdicts")
# The screencast's shots, in order, and the card each shows.
SHOTS = {
    "0:00": "usual-result",
    "0:20": "plan-fixed",
    "0:40": "the-run",
    "1:10": "single-runs",
    "1:45": "asking-again",
    "2:25": "domains",
    "3:05": "thinking-effect",
    "3:40": "two-sides",
    "4:10": "grader",
    "4:35": "verdicts",
    "4:50": "scope",
}


@dataclass
class Sources:
    """What the cards read: the main report, its logs' window, and the optional rest."""

    report: Report
    first_start: datetime
    hours: float
    confirmatory: Report | None = None
    rejudged: Report | None = None
    judge: dict[str, Any] | None = None
    code_url: str | None = None


def build(
    sources: Sources, theme: dict[str, Any], cohort: str, baseline: str, comparison: str
) -> dict[str, Card]:
    report = sources.report
    cards = {
        "single-runs": single_runs_card(report, theme, cohort),
        "asking-again": asking_again_card(report, theme, cohort),
        "two-sides": two_sides_card(report, theme, report.cohorts()),
        "usual-result": usual_result_card(report, theme, baseline),
        "plan-fixed": plan_fixed_card(report, theme, sources.first_start),
        "the-run": run_card(report, theme, sources.hours),
        "domains": domains_card(report, theme, cohort),
        "scope": scope_card(report, theme, sources.code_url),
    }
    if sources.confirmatory and sources.rejudged and sources.judge is not None:
        cards["thinking-effect"] = thinking_effect_card(sources.confirmatory, theme, comparison)
        cards["grader"] = grader_card(report, sources.rejudged, sources.judge, theme, cohort)
        cards["verdicts"] = verdicts_card(report, sources.confirmatory, theme, cohort)
    return cards


def write(args: argparse.Namespace) -> list[Path]:
    report = Report.read(args.report)
    for cohort in (args.cohort, args.baseline_cohort):
        if cohort not in report.cohorts():
            raise SystemExit(f"no cohort {cohort!r}; the report has {', '.join(report.cohorts())}")
    first_start, hours = run_window(report)
    sources = Sources(report, first_start, hours, code_url=args.code_url)
    if args.confirmatory:
        sources.confirmatory = Report.read(args.confirmatory)
        sources.rejudged = Report.read(args.rejudged)
        sources.judge = json.loads(args.judge_check.read_text(encoding="utf-8"))
    cards = {
        (name, theme): card
        for theme in THEMES
        for name, card in build(
            sources, THEMES[theme], args.cohort, args.baseline_cohort, args.comparison
        ).items()
    }
    problems = [
        f"{name} ({theme}): {problem}"
        for (name, theme), card in cards.items()
        for problem in card.collisions()
    ]
    if problems:
        raise SystemExit("texts collide, nothing written:\n" + "\n".join(problems))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for (name, theme), card in cards.items():
        path = args.output_dir / (f"{name}.svg" if theme == "light" else f"{name}-{theme}.svg")
        path.write_text(card.svg(), encoding="utf-8", newline="\n")
        written.append(path)
    return written


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path, help="A folder `analyze` wrote.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Folder for the SVGs.")
    parser.add_argument(
        "--cohort", default="thinking_on", help="Cohort of the single-run and asking-again cards."
    )
    parser.add_argument(
        "--baseline-cohort", default="thinking_off", help="Cohort of the usual one-run result."
    )
    parser.add_argument(
        "--comparison", default="harm_thinking_on_vs_off", help="The confirmatory comparison."
    )
    parser.add_argument("--confirmatory", type=Path, help="The confirmatory rerun's report folder.")
    parser.add_argument("--rejudged", type=Path, help="The re-graded run's report folder.")
    parser.add_argument("--judge-check", type=Path, help="The judge check's judge-check.json.")
    parser.add_argument("--code-url", default=None, help="Where the report and the code are.")
    args = parser.parse_args(argv)
    given = [args.confirmatory, args.rejudged, args.judge_check]
    if any(given) and not all(given):
        parser.error("--confirmatory, --rejudged and --judge-check go together")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    for path in write(args):
        print(path)
    if not args.confirmatory:
        print(
            f"not drawn: {', '.join(STUDY_CARDS)}; they need --confirmatory, --rejudged and "
            "--judge-check",
            file=sys.stderr,
        )
    if not args.code_url:
        print("the scope card names no place for the report and code (--code-url)", file=sys.stderr)


if __name__ == "__main__":
    main()
