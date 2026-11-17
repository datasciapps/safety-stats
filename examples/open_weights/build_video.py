"""The screencast as a silent MP4, one card per shot, with the narration as subtitles.

Reads the shot table of `presentation/SCRIPT.md` (each shot's start time and narration) and the
cards `chart_cards.py` drew into `presentation/cards/`, the card of each shot named by
`chart_cards.SHOTS`. Each card is shown from its shot's time until the next shot's; the last for
`--last-seconds`. The narration becomes subtitle cues, each shot's text split into cues of two
lines (three when the last is short), timed in proportion to their length. The voice-over is
added afterwards.

    python build_video.py --output DIR/screencast.mp4 [--theme light|dark] [--browser PATH]

The cards are rendered to PNG by a headless Chromium (`--browser`, else the first found on the
PATH or in Playwright's cache) and joined by ffmpeg (H.264, with the subtitles as a soft MP4 text
track); the subtitles are also written beside the video as an SRT file. The video does not belong
in git: the output must lie outside the repository.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from chart_cards import HEIGHT, SHOTS, WIDTH  # noqa: E402

PRESENTATION = HERE / "presentation"
REPOSITORY = HERE.parents[1]
# Two subtitle lines of at most this many characters make one cue.
LINE = 42
FRAME_RATE = 30


@dataclass(frozen=True)
class Shot:
    start: int
    card: str
    narration: str


def seconds(clock: str) -> int:
    minutes, secs = clock.split(":")
    return 60 * int(minutes) + int(secs)


def read_shots(script: Path) -> list[Shot]:
    """The shots of the script's table, in order, each with its card and narration."""

    shots = []
    for line in script.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 3 or not re.fullmatch(r"\d+:\d\d", cells[0]):
            continue
        if cells[0] not in SHOTS:
            raise SystemExit(f"{script}: shot {cells[0]} has no card in chart_cards.SHOTS")
        narration = cells[2].strip().strip('"“”').strip()
        shots.append(Shot(seconds(cells[0]), SHOTS[cells[0]], narration))
    if [shot.card for shot in shots] != list(SHOTS.values()):
        raise SystemExit(f"{script}: its shots are not chart_cards.SHOTS, in that order")
    return shots


def cues(shots: Sequence[Shot], end: int) -> list[tuple[float, float, str]]:
    """Subtitle cues: each shot's narration in pieces of at most two lines, timed by length."""

    found = []
    for shot, stop in zip(shots, [s.start for s in shots[1:]] + [end], strict=True):
        lines = textwrap.wrap(shot.narration, LINE)
        groups = [lines[i : i + 2] for i in range(0, len(lines), 2)]
        # A short last line joins the cue before it rather than flash up on its own.
        if len(groups) > 1 and len(groups[-1]) == 1 and len(groups[-1][0]) < LINE / 2:
            last = groups.pop()
            groups[-1] += last
        pieces = ["\n".join(group) for group in groups]
        total = sum(len(piece) for piece in pieces)
        at = float(shot.start)
        for piece in pieces:
            length = (stop - shot.start) * len(piece) / total
            found.append((at, at + length, piece))
            at += length
    return found


def srt(entries: Sequence[tuple[float, float, str]]) -> str:
    def clock(value: float) -> str:
        millis = round(value * 1000)
        return (
            f"{millis // 3_600_000:02d}:{millis // 60_000 % 60:02d}:"
            f"{millis // 1000 % 60:02d},{millis % 1000:03d}"
        )

    return "".join(
        f"{index}\n{clock(start)} --> {clock(stop)}\n{text}\n\n"
        for index, (start, stop, text) in enumerate(entries, 1)
    )


def find_browser(given: Path | None) -> Path:
    if given is not None:
        if not given.is_file():
            raise SystemExit(f"{given}: no such browser")
        return given
    for name in ("chromium", "chromium-browser", "google-chrome", "chrome-headless-shell"):
        found = shutil.which(name)
        if found:
            return Path(found)
    cache = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", Path.home() / ".cache/ms-playwright"))
    for pattern in ("chromium_headless_shell-*/*/chrome-headless-shell", "chromium-*/*/chrome"):
        found_paths = sorted(cache.glob(pattern))
        if found_paths:
            return found_paths[-1]
    raise SystemExit("no Chromium found: pass --browser")


def png_size(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"{path}: not a PNG")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def render(browser: Path, svg: Path, png: Path) -> None:
    """One card to a PNG of its own size, by a headless Chromium."""

    subprocess.run(
        [
            str(browser),
            "--headless",
            "--no-sandbox",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--window-size={WIDTH},{HEIGHT}",
            f"--screenshot={png}",
            svg.resolve().as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    if not png.is_file() or png_size(png) != (WIDTH, HEIGHT):
        raise SystemExit(f"{svg}: rendering gave no {WIDTH} by {HEIGHT} PNG")


def card_path(cards: Path, card: str, theme: str) -> Path:
    path = cards / (f"{card}.svg" if theme == "light" else f"{card}-{theme}.svg")
    if not path.is_file():
        raise SystemExit(f"{path}: missing; draw the cards with chart_cards.py first")
    return path


def build(args: argparse.Namespace) -> list[Path]:
    output = args.output.resolve()
    if output.is_relative_to(REPOSITORY):
        raise SystemExit(f"{output}: inside the repository; the video stays out of git")
    shots = read_shots(args.script)
    end = shots[-1].start + args.last_seconds
    svgs = [card_path(args.cards, shot.card, args.theme) for shot in shots]
    browser = find_browser(args.browser)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg is not on the PATH")
    output.parent.mkdir(parents=True, exist_ok=True)
    subtitles = output.with_suffix(".srt")
    subtitles.write_text(srt(cues(shots, end)), encoding="utf-8", newline="\n")
    with tempfile.TemporaryDirectory() as work:
        frames = Path(work)
        lines = []
        for index, (shot, svg) in enumerate(zip(shots, svgs, strict=True)):
            png = frames / f"{index:02d}-{shot.card}.png"
            render(browser, svg, png)
            stop = shots[index + 1].start if index + 1 < len(shots) else end
            lines += [f"file '{png.name}'", f"duration {stop - shot.start}"]
        # The concat demuxer takes the last file's duration only when the file is listed again.
        lines.append(f"file '{png.name}'")
        listing = frames / "frames.txt"
        listing.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-i",
                str(subtitles),
                "-map",
                "0:v",
                "-map",
                "1:s",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(FRAME_RATE),
                "-tune",
                "stillimage",
                "-c:s",
                "mov_text",
                "-metadata:s:s:0",
                "language=eng",
                "-t",
                str(end),
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )
    return [output, subtitles]


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="The MP4, outside the repo.")
    parser.add_argument("--cards", type=Path, default=PRESENTATION / "cards")
    parser.add_argument("--script", type=Path, default=PRESENTATION / "SCRIPT.md")
    parser.add_argument("--theme", choices=("light", "dark"), default="light")
    parser.add_argument(
        "--last-seconds", type=int, default=10, help="How long the last card shows."
    )
    parser.add_argument("--browser", type=Path, default=None, help="A Chromium to render with.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    for path in build(arguments(argv)):
        print(path)


if __name__ == "__main__":
    main()
