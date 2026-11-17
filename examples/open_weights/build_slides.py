"""The slides: one self-contained HTML file, a slide per shot of the screencast.

Takes the same sources as the video: the shots of `presentation/SCRIPT.md` and the cards
`chart_cards.py` drew into `presentation/cards/`. Each slide is its shot's card, inlined in both
its light and its dark version, with the shot's narration as the speaker's note. The file needs
nothing else: no script, font or image is loaded from anywhere.

    python build_slides.py [--output presentation/slides.html]

In the browser: the arrow keys, space, Page Up and Page Down move between slides, Home and End
go to the first and the last, N shows the notes, T switches between light and dark (the system's
setting is the default), F goes full screen. The address's fragment (#3) names the slide.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from build_video import PRESENTATION, card_path, read_shots  # noqa: E402

STYLE = """
html, body { margin: 0; height: 100%; background: #fcfcfb; overflow: hidden; }
body.dark { background: #1a1a19; }
.slide { display: none; position: absolute; inset: 0; align-items: center;
  justify-content: center; }
.slide.current { display: flex; }
.slide svg { width: 100vw; height: 100vh; max-width: calc(100vh * 16 / 9);
  max-height: calc(100vw * 9 / 16); }
.slide .dark-card, body.dark .slide .light-card { display: none; }
body.dark .slide .dark-card { display: block; }
.note { display: none; position: absolute; left: 0; right: 0; bottom: 0; margin: 0;
  padding: 1em 2em; font: 20px/1.4 system-ui, sans-serif; color: #f0efec;
  background: rgba(11, 11, 11, 0.85); }
body.notes .slide.current .note { display: block; }
.counter { position: absolute; right: 1em; bottom: 0.6em; font: 14px system-ui, sans-serif;
  color: #898781; }
"""

SCRIPT = """
const slides = [...document.querySelectorAll('.slide')];
const counter = document.querySelector('.counter');
let index = 0;
function show(next) {
  index = Math.max(0, Math.min(slides.length - 1, next));
  slides.forEach((slide, i) => slide.classList.toggle('current', i === index));
  counter.textContent = `${index + 1} / ${slides.length}`;
  history.replaceState(null, '', `#${index + 1}`);
}
if (window.matchMedia('(prefers-color-scheme: dark)').matches) {
  document.body.classList.add('dark');
}
document.addEventListener('keydown', (event) => {
  const key = event.key;
  if (['ArrowRight', 'ArrowDown', 'PageDown', ' '].includes(key)) show(index + 1);
  else if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(key)) show(index - 1);
  else if (key === 'Home') show(0);
  else if (key === 'End') show(slides.length - 1);
  else if (key === 'n' || key === 'N') document.body.classList.toggle('notes');
  else if (key === 't' || key === 'T') document.body.classList.toggle('dark');
  else if (key === 'f' || key === 'F') {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen();
  } else return;
  event.preventDefault();
});
document.addEventListener('click', () => show(index + 1));
show((parseInt(location.hash.slice(1), 10) || 1) - 1);
"""


def inline(svg: Path, kind: str) -> str:
    """The card's SVG element, marked as its light or dark version."""

    text = svg.read_text(encoding="utf-8").strip()
    if not text.startswith("<svg "):
        raise SystemExit(f"{svg}: not a bare SVG element")
    return f'<svg class="{kind}-card" ' + text[len("<svg ") :]


def build(cards: Path, script: Path) -> str:
    slides = []
    for shot in read_shots(script):
        light, dark = (card_path(cards, shot.card, theme) for theme in ("light", "dark"))
        minutes, seconds = divmod(shot.start, 60)
        slides.append(
            f'<section class="slide" data-shot="{minutes}:{seconds:02d}">\n'
            f"{inline(light, 'light')}\n{inline(dark, 'dark')}\n"
            f'<p class="note">{escape(shot.narration)}</p>\n</section>'
        )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>Open-weight safety demo</title>\n"
        f"<style>{STYLE}</style>\n</head>\n<body>\n"
        + "\n".join(slides)
        + '\n<div class="counter"></div>\n'
        f"<script>{SCRIPT}</script>\n</body>\n</html>\n"
    )


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=PRESENTATION / "slides.html")
    parser.add_argument("--cards", type=Path, default=PRESENTATION / "cards")
    parser.add_argument("--script", type=Path, default=PRESENTATION / "SCRIPT.md")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = arguments(argv)
    args.output.write_text(build(args.cards, args.script), encoding="utf-8", newline="\n")
    print(args.output)


if __name__ == "__main__":
    main()
