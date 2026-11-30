"""Record the demo's screencasts, in light and dark, from one fresh run of its commands.

    uv run --extra dev --with pillow python scripts/record_demo.py

This writes ``docs/media/demo/{light,dark}/{1-plan,2-eval,3-analyze,4-results}.gif``, the
recordings that the README, Getting started, the quickstart and the demo README embed. Run it
again whenever the demo's output changes, so that the recordings show what the commands print.

The commands are the ones the documentation gives. They run once, in a fresh copy of
``examples/demo`` inside a temporary directory, with the ``safety-stats``, ``inspect`` and Python
of the environment that runs this script, at a terminal width of 100 columns and without colour.
Each output is then drawn twice, once per theme, so both sets show the same run. ``analyze``
prints absolute paths: the temporary directory in them is shown as ``/path/to/safety-stats``, as
if the commands had run in a checkout there, so no recording shows the machine that made it.

The frames are drawn with Pillow, which the package does not depend on, hence ``--with pillow``;
``python scripts/record_demo.py`` works as well in a development environment that has it.
The font is DejaVu Sans Mono, looked up among the system's fonts; ``--font`` names another
monospaced font file. ``--transcript`` also saves the cleaned output of the run as JSON, and
``--replay`` draws such a file again without running anything.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo"
MEDIA = ROOT / "docs" / "media" / "demo"

# What the recordings show for the directory the commands ran in.
PLACEHOLDER = "/path/to/safety-stats"
COLUMNS = 100
ROWS = 32
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

# Pacing, in milliseconds.
_TYPE_MS = 40  # per frame while a command is typed
_CHARS_PER_FRAME = 2
_LINE_MS = 30  # per line of output
_COMMENT_MS = 700
_HOLD_MS = 6000  # on the last frame, before the recording starts again

Segment = tuple[str, str]
"""A run of text in one style: ``text``, ``dim``, ``prompt`` or ``command``."""


@dataclass(frozen=True)
class Step:
    """A command as the documentation shows it, with the comment typed above it.

    ``command`` holds its lines; all but the last end in a backslash. ``wait`` is the pause, in
    milliseconds, between typing the command and its output.
    """

    comment: str
    command: tuple[str, ...]
    wait: int = 400

    def argv(self) -> list[str]:
        """The command's arguments, its lines joined as a shell joins them."""

        return shlex.split(" ".join(line.removesuffix("\\").strip() for line in self.command))


@dataclass(frozen=True)
class Recording:
    """One recording: its file name, the title in its window bar, and its commands."""

    name: str
    title: str
    steps: tuple[Step, ...]


RECORDINGS = (
    Recording(
        "1-plan",
        "1 · Plan a study before running it",
        (
            Step(
                "How many clean rollouts show that a failure rate is below 1%, at 95% confidence?",
                ("safety-stats plan zero-failure --threshold 0.01 --alpha 0.05",),
            ),
            Step(
                "With 500 rollouts, which failure rates can a 5% threshold test tell apart?",
                (
                    "safety-stats plan detectable-rate \\",
                    "  --trials 500 --threshold 0.05 --alpha 0.05 --power 0.90",
                ),
            ),
        ),
    ),
    Recording(
        "2-eval",
        "2 · Run an Inspect eval (two simulated configurations, offline)",
        (
            Step(
                "12 prompts, 20 rollouts each, for a simulated baseline and candidate.",
                (
                    "inspect eval examples/demo/demo_eval.py \\",
                    "  --model mockllm/baseline,mockllm/candidate --log-dir logs/demo",
                ),
                wait=1500,
            ),
        ),
    ),
    Recording(
        "3-analyze",
        "3 · Validate the logs, then analyze them under the frozen plan",
        (
            Step(
                "First check the logs against the plan and the design manifest.",
                ("safety-stats validate --plan examples/demo/plan.yaml --logs logs/demo",),
                wait=800,
            ),
            Step(
                "Then analyze: bounds per prompt and group, the comparison, and an audit trail.",
                (
                    "safety-stats analyze --plan examples/demo/plan.yaml \\",
                    "  --logs logs/demo --output reports/demo",
                ),
                wait=1200,
            ),
        ),
    ),
    Recording(
        "4-results",
        "4 · Read the result",
        (
            Step(
                "The headline numbers, read from report.json through the Python API.",
                ("python examples/demo/show_results.py reports/demo",),
                wait=600,
            ),
        ),
    ),
)

Transcript = dict[str, list[list[str]]]
"""Each recording's name, with the cleaned output of each of its steps."""


def clean(output: str, workdir: Path) -> list[str]:
    """The lines of a command's output as the recording shows them.

    Colour codes and trailing spaces go, and the directory the command ran in becomes
    ``PLACEHOLDER``, with forward slashes in the rest of such a path.
    """

    text = _ANSI.sub("", output).replace("\r\n", "\n").expandtabs()
    for form in sorted(
        {str(workdir), str(workdir.resolve()), workdir.as_posix(), workdir.resolve().as_posix()},
        key=len,
        reverse=True,
    ):
        text = text.replace(form, PLACEHOLDER)
    text = re.sub(
        re.escape(PLACEHOLDER) + r"[^\s\"']*", lambda match: match[0].replace("\\", "/"), text
    )
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _program(name: str) -> str:
    """The program a command names, from the environment that runs this script."""

    if name == "python":
        return sys.executable
    found = shutil.which(name, path=str(Path(sys.executable).parent))
    if found is None:
        raise SystemExit(
            f"{name} is not installed beside {sys.executable}. Run this script with the "
            "repository's environment, which has the dev extra installed."
        )
    return found


def run(workdir: Path) -> Transcript:
    """Run every recording's commands once in ``workdir``, in order, and clean their output."""

    shutil.copytree(
        DEMO, workdir / "examples" / "demo", ignore=shutil.ignore_patterns("__pycache__")
    )
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("INSPECT_") and key not in {"FORCE_COLOR", "CLICOLOR_FORCE"}
    }
    environment.update(
        COLUMNS=str(COLUMNS),
        LINES=str(ROWS),
        NO_COLOR="1",
        PYTHONIOENCODING="utf-8",
        PYTHONUTF8="1",
    )
    transcript: Transcript = {}
    for recording in RECORDINGS:
        outputs = []
        for step in recording.steps:
            argv = step.argv()
            argv[0] = _program(argv[0])
            done = subprocess.run(
                argv,
                cwd=workdir,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if done.returncode != 0:
                raise SystemExit(
                    f"{' '.join(step.command)} exited with status {done.returncode}:\n"
                    f"{done.stdout}"
                )
            outputs.append(clean(done.stdout, workdir))
        transcript[recording.name] = outputs
    return transcript


def wrap(segments: Sequence[Segment], columns: int = COLUMNS) -> list[list[Segment]]:
    """Break a line into rows of at most ``columns`` characters, as a terminal does."""

    rows: list[list[Segment]] = [[]]
    used = 0
    for style, text in segments:
        while text:
            if used == columns:
                rows.append([])
                used = 0
            piece, text = text[: columns - used], text[columns - used :]
            rows[-1].append((style, piece))
            used += len(piece)
    return rows


@dataclass(frozen=True)
class Screen:
    """What one frame shows: the visible rows, whether a cursor ends the last one, and for how
    long, in milliseconds."""

    rows: tuple[tuple[Segment, ...], ...]
    cursor: bool
    duration: int


def screens(recording: Recording, outputs: Sequence[Sequence[str]]) -> Iterator[Screen]:
    """The frames of one recording: each comment, each command typed, then its output."""

    lines: list[list[Segment]] = []

    def screen(duration: int, cursor: bool = False) -> Screen:
        rows = [tuple(row) for line in lines for row in wrap(line)]
        return Screen(tuple(rows[-ROWS:]), cursor, duration)

    for index, (step, output) in enumerate(zip(recording.steps, outputs, strict=True)):
        if index:
            lines.append([])
        lines.append([("dim", f"# {step.comment}")])
        yield screen(_COMMENT_MS)
        for number, text in enumerate(step.command):
            prompt: Segment = ("prompt", "$ ") if number == 0 else ("text", "  ")
            lines.append([prompt])
            for end in range(_CHARS_PER_FRAME, len(text) + _CHARS_PER_FRAME, _CHARS_PER_FRAME):
                lines[-1] = [prompt, ("command", text[:end])]
                yield screen(_TYPE_MS, cursor=True)
        yield screen(step.wait, cursor=True)
        for line in output:
            lines.append([("text", line)] if line else [])
            yield screen(_LINE_MS)
    yield screen(_HOLD_MS)


@dataclass(frozen=True)
class Theme:
    """The colours of one theme, as ``#rrggbb``."""

    name: str
    background: str
    bar: str
    border: str
    text: str
    dim: str
    prompt: str
    title: str
    dots: tuple[str, str, str]


THEMES = (
    Theme(
        "light",
        background="#fbfbfc",
        bar="#f2f3f5",
        border="#d0d7de",
        text="#1f2328",
        dim="#6e7781",
        prompt="#1a7f37",
        title="#57606a",
        dots=("#e0605a", "#e9b949", "#5cb85c"),
    ),
    Theme(
        "dark",
        background="#1f2029",
        bar="#191a21",
        border="#30323e",
        text="#d7dae0",
        dim="#8b929e",
        prompt="#4cc46a",
        title="#a3a9b5",
        dots=("#e0605a", "#e9b949", "#5cb85c"),
    ),
)

# Geometry, in pixels.
_FONT_SIZE = 15
_LINE_HEIGHT = 20
_PAD_X = 18
_BAR = 34
_PAD_Y = 14


class Painter:
    """Draws screens in one theme, on a window with a title bar.

    Each character sits in its own cell of a fixed grid, as in a terminal, so box-drawing
    characters join up; drawn as one string, their glyphs would overlap where positions round.
    """

    def __init__(self, theme: Theme, title: str, font: Path | None) -> None:
        from PIL import Image, ImageDraw, ImageFont

        self.image_module: Any = Image
        self.draw_module: Any = ImageDraw
        self.theme = theme
        regular = str(font) if font else "DejaVuSansMono.ttf"
        bold = str(font) if font else "DejaVuSansMono-Bold.ttf"
        try:
            self.font: Any = ImageFont.truetype(regular, _FONT_SIZE)
        except OSError:
            raise SystemExit(
                f"Font {regular} was not found. Install DejaVu Sans Mono, or name a monospaced "
                "font file with --font."
            ) from None
        try:
            self.bold: Any = ImageFont.truetype(bold, _FONT_SIZE)
        except OSError:
            self.bold = self.font
        self.cell = round(self.font.getlength("M"))
        self.width = 2 * _PAD_X + COLUMNS * self.cell
        self.height = _BAR + 2 * _PAD_Y + ROWS * _LINE_HEIGHT
        self.colours = {
            "text": theme.text,
            "command": theme.text,
            "dim": theme.dim,
            "prompt": theme.prompt,
        }
        self.window = self._window(title)
        self.rows: dict[tuple[Segment, ...], Any] = {}
        self.palette = self._palette()

    def _window(self, title: str) -> Any:
        theme = self.theme
        image = self.image_module.new("RGB", (self.width, self.height), theme.background)
        draw = self.draw_module.Draw(image)
        draw.rectangle((0, 0, self.width - 1, _BAR - 1), fill=theme.bar)
        draw.line((0, _BAR - 1, self.width - 1, _BAR - 1), fill=theme.border)
        draw.rectangle((0, 0, self.width - 1, self.height - 1), outline=theme.border)
        for index, colour in enumerate(theme.dots):
            x, y = _PAD_X + 6 + 22 * index, _BAR // 2
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=colour)
        draw.text(
            (self.width / 2, _BAR / 2), title, font=self.font, fill=theme.title, anchor="mm"
        )
        return image

    def _palette(self) -> Any:
        """Every colour a frame holds: each ink on its ground, and eight blends between them
        for the anti-aliased edges."""

        theme = self.theme

        def rgb(colour: str) -> tuple[int, int, int]:
            return (int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16))

        grounds = {
            theme.background: (theme.text, theme.dim, theme.prompt, theme.border),
            theme.bar: (theme.title, theme.border, *theme.dots),
        }
        colours: dict[tuple[int, int, int], None] = {}
        for ground, inks in grounds.items():
            base = rgb(ground)
            colours[base] = None
            for ink in inks:
                for step in range(1, 9):
                    blend = tuple(
                        round(b + (i - b) * step / 8) for b, i in zip(base, rgb(ink), strict=True)
                    )
                    colours[(blend[0], blend[1], blend[2])] = None
        flat = [value for colour in colours for value in colour]
        flat += flat[:3] * (256 - len(colours))
        palette = self.image_module.new("P", (1, 1))
        palette.putpalette(flat)
        return palette

    def _row(self, row: tuple[Segment, ...]) -> Any:
        image = self.rows.get(row)
        if image is None:
            image = self.image_module.new(
                "RGB", (COLUMNS * self.cell, _LINE_HEIGHT), self.theme.background
            )
            draw = self.draw_module.Draw(image)
            column = 0
            for style, text in row:
                font = self.bold if style == "prompt" else self.font
                for character in text:
                    if not character.isspace():
                        draw.text(
                            (column * self.cell, 1), character, font=font,
                            fill=self.colours[style],
                        )
                    column += 1
            self.rows[row] = image
        return image

    def paint(self, screen: Screen) -> Any:
        """One frame, in the palette of this theme."""

        image = self.window.copy()
        for number, row in enumerate(screen.rows):
            image.paste(self._row(row), (_PAD_X, _BAR + _PAD_Y + number * _LINE_HEIGHT))
        if screen.cursor and screen.rows:
            column = sum(len(text) for _, text in screen.rows[-1])
            x = _PAD_X + column * self.cell
            y = _BAR + _PAD_Y + (len(screen.rows) - 1) * _LINE_HEIGHT
            self.draw_module.Draw(image).rectangle(
                (x, y + 2, x + self.cell - 1, y + _LINE_HEIGHT - 2), fill=self.theme.dim
            )
        return image.quantize(palette=self.palette, dither=self.image_module.Dither.NONE)


def render(
    recording: Recording,
    outputs: Sequence[Sequence[str]],
    theme: Theme,
    target: Path,
    font: Path | None,
) -> None:
    """Draw one recording in one theme and write it as an animated GIF."""

    painter = Painter(theme, recording.title, font)
    frames = list(screens(recording, outputs))
    images = [painter.paint(screen) for screen in frames]
    target.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        target,
        save_all=True,
        append_images=images[1:],
        duration=[screen.duration for screen in frames],
        loop=0,
        optimize=False,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=MEDIA, help="default: docs/media/demo")
    parser.add_argument("--font", type=Path, help="a monospaced font file")
    parser.add_argument("--transcript", type=Path, help="also save the run's output as JSON")
    parser.add_argument("--replay", type=Path, help="draw a saved transcript; run nothing")
    arguments = parser.parse_args(argv)

    if arguments.replay:
        transcript: Transcript = json.loads(arguments.replay.read_text(encoding="utf-8"))
    else:
        with tempfile.TemporaryDirectory(prefix="safety-stats-demo-") as directory:
            transcript = run(Path(directory))
    if arguments.transcript:
        arguments.transcript.write_text(
            json.dumps(transcript, indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    for recording in RECORDINGS:
        for theme in THEMES:
            target = arguments.output / theme.name / f"{recording.name}.gif"
            render(recording, transcript[recording.name], theme, target, arguments.font)
            print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
