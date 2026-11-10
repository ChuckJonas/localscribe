"""Makes a short sample video: two voices of the macOS "say" command talk over three slides.

    uv run python scripts/make_sample.py [samples/demo.mp4]

The video has two speakers and two slide changes, so it tests the words, the speakers, and the
screen captures. The repo does not hold the video file, because the voices belong to macOS.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile
from PIL import Image, ImageDraw, ImageFont

from localscribe.media import SAMPLE_RATE, ffmpeg

VOICES = {"A": "Samantha", "B": "Daniel"}
LINES = [
    ("A", 0, "Welcome to the quarterly review. I'm Samantha, and I lead the analytics team at Acme."),
    ("B", 0, "And I'm Daniel. I run the sales team in Europe, and I joined the company last spring."),
    ("A", 1, "So if you look at this chart, revenue doubled in the third quarter compared with last year."),
    ("B", 1, "That is a big jump. Which region drove that growth, and do you expect it to continue?"),
    ("A", 2, "Mostly Europe. Here you can see the breakdown by country, with Germany at the top."),
    ("B", 2, "Great. Germany and France are clearly ahead, so let's plan the next quarter around them."),
    ("A", 2, "Agreed. Thank you, everyone. We will share the slides after the meeting."),
]
# Title, body, and bars. The slides share one white template, as most real decks do, so a
# slide change is a small change of text and chart only.
SLIDES = [
    ("Quarterly review", "Analytics and sales", []),
    ("Revenue by quarter", "Q3 revenue doubled", [("Q1", 2), ("Q2", 3), ("Q3", 6)]),
    ("Revenue by country", "Europe drove the growth", [("Germany", 41), ("France", 27), ("Spain", 12)]),
]
GAP_S = 0.5


def font(size: int):
    for name in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size=size)


def slide(title: str, body: str, bars: list[tuple[str, float]], index: int, path: Path) -> None:
    img = Image.new("RGB", (1280, 720), "white")
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 1280, 24), fill=(30, 60, 120))
    d.text((80, 70), title, font=font(64), fill=(20, 20, 20))
    d.text((80, 160), body, font=font(36), fill=(90, 90, 90))
    top = max((v for _, v in bars), default=1)
    for i, (name, value) in enumerate(bars):
        y = 280 + i * 120
        d.text((80, y + 20), name, font=font(32), fill=(40, 40, 40))
        d.rectangle((300, y, 300 + int(800 * value / top), y + 80), fill=(30, 60, 120))
    d.text((1150, 670), f"{index + 1}", font=font(24), fill=(120, 120, 120))
    img.save(path)


def speak(voice: str, text: str, path: Path) -> np.ndarray:
    subprocess.run(["say", "-v", voice, "-o", str(path), "--file-format=WAVE", f"--data-format=LEI16@{SAMPLE_RATE}", text], check=True)
    data, rate = soundfile.read(str(path), dtype="float32")
    assert rate == SAMPLE_RATE
    return data


def main(out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        silence = np.zeros(int(GAP_S * SAMPLE_RATE), dtype=np.float32)
        parts, slide_start = [silence], {}
        t = GAP_S
        for i, (who, s, text) in enumerate(LINES):
            slide_start.setdefault(s, t if s else 0.0)
            audio = speak(VOICES[who], text, tmp / f"line{i}.wav")
            parts += [audio, silence]
            t += len(audio) / SAMPLE_RATE + GAP_S
        total = t
        soundfile.write(str(tmp / "audio.wav"), np.concatenate(parts), SAMPLE_RATE)

        lines = []
        for s, (title, body, bars) in enumerate(SLIDES):
            slide(title, body, bars, s, tmp / f"slide{s}.png")
            end = slide_start.get(s + 1, total)
            lines += [f"file '{tmp / f'slide{s}.png'}'", f"duration {end - slide_start[s]:.3f}"]
        lines.append(f"file '{tmp / f'slide{len(SLIDES) - 1}.png'}'")
        (tmp / "slides.txt").write_text("\n".join(lines) + "\n")

        subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "concat", "-safe", "0", "-i", str(tmp / "slides.txt"), "-i", str(tmp / "audio.wav"),
                        "-r", "25", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(out)],
                       check=True)
    print(f"Wrote {out} ({total:.1f} s). Slide changes at: "
          + ", ".join(f"{slide_start[s]:.1f} s" for s in sorted(slide_start) if s))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("samples/demo.mp4"))
