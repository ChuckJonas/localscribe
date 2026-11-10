"""Screen captures: pick the frame times, write the images, and drop near-duplicates.

Modes:
    interval     every N seconds
    scene        when the picture changes more than a threshold
    transcript   at each segment start, at each speaker change, and at cue words such as "look at"
    auto         scene changes, speaker changes, and cue words, with a minimum and a maximum gap
    times        at given times
    none         no frames
"""

from __future__ import annotations

import re
from pathlib import Path

from .work import Frame, Segment, Word

MODES = ("auto", "scene", "transcript", "interval", "times", "none")
# When two candidates are closer than the minimum gap, the higher one stays.
PRIORITY = {"times": 4, "scene": 3, "cue": 2, "speaker": 1, "segment": 0, "interval": 0, "gap": 0}


def parse_time(text: str) -> float:
    """Parses 90, 90.5, 01:30, or 00:01:30.5 to seconds."""
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"'{text}' is not a time.")
    seconds = 0.0
    for p in parts:
        seconds = seconds * 60 + float(p)
    return seconds


def stamp(t: float, sep: str = ":") -> str:
    t = max(0.0, t)
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}{sep}{m:02d}{sep}{s:02d}"


def interval_times(duration: float, every: float) -> list[Frame]:
    out, t = [], 0.0
    while t < duration:
        out.append(Frame(round(t, 2), "interval"))
        t += every
    return out


def cue_pattern(cue_words: list[str]) -> re.Pattern | None:
    if not cue_words:
        return None
    alternatives = "|".join(re.escape(c.lower()) for c in sorted(cue_words, key=len, reverse=True))
    return re.compile(rf"\b({alternatives})\b")


def transcript_times(words: list[Word], segments: list[Segment], cue_words: list[str],
                     segment_starts: bool) -> list[Frame]:
    out: list[Frame] = []
    if segment_starts:
        out += [Frame(round(s.start, 2), "segment") for s in segments]
    prev = None
    for s in segments:
        if prev is not None and s.speaker != prev:
            out.append(Frame(round(s.start, 2), "speaker"))
        prev = s.speaker
    pattern = cue_pattern(cue_words)
    if pattern is not None and words:
        # Search the lower-case text, and map each match back to its word.
        text, offsets = "", []
        for w in words:
            offsets.append(len(text))
            text += w.text.lower() + " "
        import bisect

        for m in pattern.finditer(text):
            i = bisect.bisect_right(offsets, m.start()) - 1
            # The thing that the speaker points at is on screen a moment after the cue word.
            out.append(Frame(round(words[i].end + 0.5, 2), "cue"))
    return out


def thin(candidates: list[Frame], min_gap: float) -> list[Frame]:
    """Keeps at most one frame in each min_gap window. A frame of higher priority replaces a lower one."""
    kept: list[Frame] = []
    for f in sorted(candidates, key=lambda f: f.time):
        if kept and f.time - kept[-1].time < min_gap:
            if PRIORITY.get(f.reason, 0) > PRIORITY.get(kept[-1].reason, 0):
                kept[-1] = f
            continue
        kept.append(f)
    return kept


def fill_gaps(frames: list[Frame], duration: float, max_gap: float) -> list[Frame]:
    """Adds frames so that no gap, also at the start and the end, is longer than max_gap."""
    if max_gap <= 0:
        return frames
    out = list(frames)
    bounds = [0.0] + [f.time for f in frames] + [duration]
    for a, b in zip(bounds, bounds[1:]):
        if b - a > max_gap:
            n = int((b - a) // max_gap)
            step = (b - a) / (n + 1)
            out += [Frame(round(a + step * (k + 1), 2), "gap") for k in range(n)]
    return sorted(out, key=lambda f: f.time)


def pick(mode: str, duration: float, opts: dict, words: list[Word], segments: list[Segment],
         scene_times: list[float] | None = None, at: list[float] | None = None) -> list[Frame]:
    """The frame times for the mode. Scene times come from media.scene_changes."""
    if mode == "none":
        return []
    if mode == "interval":
        return interval_times(duration, opts["every"])
    if mode == "times":
        return [Frame(round(t, 2), "times") for t in sorted(at or []) if 0 <= t <= duration]
    scenes = [Frame(round(t, 2), "scene") for t in (scene_times or [])]
    if mode == "scene":
        return thin(scenes, opts["min_gap"])
    if mode == "transcript":
        return thin(transcript_times(words, segments, opts["cue_words"], segment_starts=True), opts["min_gap"])
    if mode == "auto":
        talk = transcript_times(words, segments, opts["cue_words"], segment_starts=False)
        chosen = thin(scenes + talk + [Frame(0.0, "gap")], opts["min_gap"])
        return fill_gaps(chosen, duration, opts["max_gap"])
    raise SystemExit(f"Unknown frame mode '{mode}'. Use one of: {', '.join(MODES)}.")


def file_name(frame: Frame, taken: set[str]) -> str:
    base = f"{stamp(frame.time, '-')}_{frame.reason}"
    name, n = f"{base}.jpg", 2
    while name in taken:
        name, n = f"{base}-{n}.jpg", n + 1
    taken.add(name)
    return name


def dedupe(frames: list[Frame], folder: Path, min_change: float) -> list[Frame]:
    """Drops each frame where less than min_change of the picture changed since the last kept frame.

    The comparison uses the same small picture and pixel rule as the scene detector. A frame from an
    explicit time ("times") always stays. min_change 0 turns deduplication off.
    """
    if min_change <= 0:
        return frames
    import numpy as np
    from PIL import Image

    from .media import changed_fraction

    kept: list[Frame] = []
    last = None
    for f in frames:
        path = folder / f.file
        with Image.open(path) as img:
            small = np.asarray(img.convert("RGB").resize((160, 90), Image.Resampling.BILINEAR))
        if last is not None and changed_fraction(last, small) < min_change and f.reason != "times":
            path.unlink(missing_ok=True)
            continue
        kept.append(f)
        last = small
    return kept
